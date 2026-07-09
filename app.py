from __future__ import annotations

import os
import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from flask import send_from_directory
from flask import send_file
from flask import Flask, render_template, request, redirect

import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CONFIGS_DIR = BASE_DIR / "configs"
DATASET_DIR = BASE_DIR / "AcneDataset5"
METRICS_DIR = BASE_DIR / "metrics"

UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

MODEL_CANDIDATES = [
    MODELS_DIR / "efficientnet_acne_final.keras",
    MODELS_DIR / "efficientnet_acne_final.h5",
    MODELS_DIR / "best_efficientnet_acne.keras",
]
CLASS_MAPPING_PATH = CONFIGS_DIR / "class_mapping.json"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp", "jfif", "tif", "tiff"}
MAX_UPLOAD_SIZE_MB = 10

RECOMMENDATIONS = {
    "Blackheads": {
        "focus": "Fokus pada pembersihan pori dan kontrol minyak berlebih.",
        "steps": [
            "Cuci wajah dengan pembersih lembut 2 kali sehari.",
            "Gunakan BHA atau salicylic acid 2 sampai 4 kali per minggu.",
            "Gunakan pelembap non-comedogenic agar skin barrier tetap stabil.",
        ],
        "ingredients": ["Salicylic Acid", "Niacinamide", "Clay Mask"],
        "doctor_note": "Jika tidak membaik dalam 8 minggu, konsultasi ke dokter kulit.",
    },
    "Whiteheads": {
        "focus": "Buka pori yang tersumbat tanpa memicu iritasi berlebih.",
        "steps": [
            "Gunakan cleanser lembut secara rutin pagi dan malam.",
            "Aplikasikan retinoid ringan bertahap di malam hari.",
            "Hindari skincare dan makeup yang terlalu oklusif.",
        ],
        "ingredients": ["Retinoid", "Salicylic Acid", "Ceramide Moisturizer"],
        "doctor_note": "Hentikan sementara bahan aktif jika iritasi berat dan evaluasi dengan dokter.",
    },
    "Papules": {
        "focus": "Redakan inflamasi dan cegah lesi berkembang lebih luas.",
        "steps": [
            "Gunakan benzoyl peroxide konsentrasi rendah secara teratur.",
            "Jangan memencet jerawat untuk mencegah bekas luka.",
            "Gunakan sunscreen setiap pagi untuk mencegah noda pascainflamasi.",
        ],
        "ingredients": ["Benzoyl Peroxide", "Niacinamide", "Sunscreen SPF 30+"],
        "doctor_note": "Jika papul menyebar cepat atau nyeri, pertimbangkan terapi medis.",
    },
    "Pustules": {
        "focus": "Kurangi bakteri dan peradangan pada lesi bernanah.",
        "steps": [
            "Gunakan pembersih antimikroba yang tidak membuat kulit kering.",
            "Gunakan spot treatment pada area pustul.",
            "Hindari menyentuh wajah berulang sepanjang hari.",
        ],
        "ingredients": ["Benzoyl Peroxide", "Azelaic Acid", "Zinc PCA"],
        "doctor_note": "Jika pustul sering kambuh, konsultasi untuk terapi kombinasi.",
    },
    "Cyst": {
        "focus": "Tangani inflamasi dalam secara hati-hati dan cepat.",
        "steps": [
            "Jangan memencet jerawat kistik karena risiko scar tinggi.",
            "Gunakan kompres hangat untuk membantu kenyamanan.",
            "Segera konsultasi dokter kulit untuk terapi yang tepat.",
        ],
        "ingredients": ["Produk non-comedogenic", "Anti-inflamasi topikal", "Terapi resep dokter"],
        "doctor_note": "Jerawat kistik berisiko meninggalkan bekas permanen, evaluasi profesional sangat disarankan.",
    },
}

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "web" / "templates"),
    static_folder=str(BASE_DIR / "web" / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_MB * 1024 * 1024

_model = None
_loaded_model_path = None
_class_names = None
_tf = None


def get_tensorflow():
    global _tf
    if _tf is None:
        import tensorflow as tensorflow_module

        logging.getLogger("tensorflow").setLevel(logging.ERROR)
        tensorflow_module.get_logger().setLevel("ERROR")
        _tf = tensorflow_module

    return _tf


def patch_legacy_keras_deserialization(tf) -> None:
    """Allow older saved models to load on newer Keras versions."""

    def patch_from_config(layer_cls, ignored_keys: tuple[str, ...]) -> None:
        marker = "_acne_insight_legacy_config_patch"
        if getattr(layer_cls, marker, False):
            return

        original_from_config = layer_cls.from_config

        @classmethod
        def from_config(cls, config):
            cleaned_config = dict(config)
            for key in ignored_keys:
                cleaned_config.pop(key, None)
            return original_from_config(cleaned_config)

        layer_cls.from_config = from_config
        setattr(layer_cls, marker, True)

    patch_from_config(
        tf.keras.layers.BatchNormalization,
        ("renorm", "renorm_clipping", "renorm_momentum"),
    )
    patch_from_config(tf.keras.layers.Dense, ("quantization_config",))


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_class_names() -> list[str]:
    global _class_names
    if _class_names is not None:
        return _class_names

    if CLASS_MAPPING_PATH.exists():
        try:
            with CLASS_MAPPING_PATH.open("r", encoding="utf-8") as file:
                payload = json.load(file)

            if isinstance(payload, dict) and isinstance(payload.get("class_names"), list):
                _class_names = [str(name) for name in payload["class_names"]]
            elif isinstance(payload, dict) and isinstance(payload.get("class_indices"), dict):
                indices = payload["class_indices"]
                _class_names = [
                    name
                    for name, _ in sorted(indices.items(), key=lambda item: int(item[1]))
                ]
            else:
                _class_names = list(RECOMMENDATIONS.keys())
        except Exception:
            _class_names = list(RECOMMENDATIONS.keys())
    else:
        _class_names = list(RECOMMENDATIONS.keys())

    return _class_names


def load_model():
    global _model, _loaded_model_path
    if _model is not None:
        return _model

    tf = get_tensorflow()
    patch_legacy_keras_deserialization(tf)
    for model_path in MODEL_CANDIDATES:
        if model_path.exists():
            _model = tf.keras.models.load_model(
                model_path,
                compile=False,
                safe_mode=False,
            )
            _loaded_model_path = model_path
            return _model

    searched = ", ".join(str(path) for path in MODEL_CANDIDATES)
    raise FileNotFoundError(f"Model tidak ditemukan. Sudah cek: {searched}")


def preprocess_image(file_storage) -> np.ndarray:
    tf = get_tensorflow()
    image = Image.open(file_storage.stream)
    if image.mode != "RGB":
        image = image.convert("RGB")

    image = image.resize((224, 224), Image.BILINEAR)
    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = tf.keras.applications.efficientnet.preprocess_input(image_array)
    return image_array


def get_recommendation(class_name: str) -> dict:
    if class_name in RECOMMENDATIONS:
        return RECOMMENDATIONS[class_name]

    return {
        "focus": "Lakukan evaluasi lebih lanjut.",
        "steps": ["Konsultasi ke dokter kulit untuk diagnosis dan terapi yang sesuai."],
        "ingredients": ["Disesuaikan dengan kondisi kulit"],
        "doctor_note": "Kasus ini memerlukan evaluasi klinis secara langsung.",
    }


@app.get("/")
def index():
    return render_template("index.html")

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        DATABASE_PATH = BASE_DIR / "acne_insight.db"

        conn = sqlite3.connect(DATABASE_PATH)

        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM admins WHERE username=? AND password=?",
            (username, password)
        )

        admin = cursor.fetchone()

        print(username)
        print(password)
        print(admin)

        conn.close()

        if admin:
            return redirect("/admin")
        else:
            return "Login gagal"

    return render_template("login.html")

@app.get("/admin")
def admin():

    DATABASE_PATH = BASE_DIR / "acne_insight.db"

    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM prediction_history
        ORDER BY prediction_date DESC
    """)

    histories = cursor.fetchall()

    conn.close()


    audit_file = METRICS_DIR / "dataset_audit_report.json"

    with open(audit_file, "r", encoding="utf-8") as f:
        audit_data = json.load(f)

    total_samples = (
        audit_data["splits"]["train"]["disk_files"]
        + audit_data["splits"]["valid"]["disk_files"]
        + audit_data["splits"]["test"]["disk_files"]
    )

    class_distribution = {}

    for split in ["train", "valid", "test"]:

        split_counts = audit_data["splits"][split]["disk_class_counts"]

        for class_name, count in split_counts.items():

            class_distribution[class_name] = (
                class_distribution.get(class_name, 0)
                + count
            )

    class_percentages = {}

    for class_name, count in class_distribution.items():

        class_percentages[class_name] = round(
            (count / total_samples) * 100,
            1
        )

    history_file = METRICS_DIR / "training_history.json"

    with open(history_file, "r", encoding="utf-8") as f:
        training_history = json.load(f)

    train_acc = round(
        training_history["history"]["accuracy"][-1] * 100,
        2
    )

    val_acc = round(
        training_history["history"]["val_accuracy"][-1] * 100,
        2
    )

    epoch = training_history["epochs_ran"]
    
    loss = round(
        training_history["history"]["loss"][-1],
        4
    )

    learning_rate = round(
        training_history["history"]["learning_rate"][-1],
        6
    )

    return render_template(
        "admin.html",
        histories=histories,
        train_acc=train_acc,
        val_acc=val_acc,
        epoch=epoch,
        total_samples=total_samples,
        class_percentages=class_percentages,
        loss=loss,
        learning_rate=learning_rate,
    )

@app.get("/favicon.ico")
def favicon():
    return ("", 204)


@app.get("/health")
def health():
    try:
        model = load_model()
        class_names = load_class_names()
        model_path = (
            str(_loaded_model_path.relative_to(BASE_DIR))
            if _loaded_model_path is not None
            else None
        )

        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "model_path": model_path,
                "output_units": int(model.output_shape[-1]),
                "class_names": class_names,
            }
        )
    except Exception as error:
        return jsonify({"status": "error", "message": str(error)}), 500


@app.get("/sample-image/<class_name>")
def sample_image(class_name: str):
    sanitized = secure_filename(class_name)
    candidates = [
        DATASET_DIR / "test" / sanitized,
        DATASET_DIR / "valid" / sanitized,
        DATASET_DIR / "train" / sanitized,
    ]

    for directory in candidates:
        if directory.exists() and directory.is_dir():
            files = sorted(
                [
                    *directory.glob("*.jpg"),
                    *directory.glob("*.jpeg"),
                    *directory.glob("*.png"),
                    *directory.glob("*.webp"),
                ]
            )
            if files:
                return send_file(files[0])

    return jsonify({"error": f"Contoh gambar untuk {sanitized} tidak ditemukan."}), 404


@app.post("/predict")
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "File tidak ditemukan. Gunakan key image."}), 400

        image_file = request.files["image"]
        if image_file is None or image_file.filename == "":
            return jsonify({"error": "Silakan pilih file gambar."}), 400

        safe_name = secure_filename(image_file.filename)
        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}"
        image_path = UPLOADS_DIR / filename
        image_file.save(image_path)
        image_file.stream.seek(0)

        if not allowed_file(safe_name):
            return jsonify({"error": "Format file tidak didukung."}), 400

        model = load_model()
        class_names = load_class_names()

        image_tensor = preprocess_image(image_file)
        probabilities = model.predict(image_tensor, verbose=0)[0]

        if len(class_names) != len(probabilities):
            class_names = [f"Class_{idx}" for idx in range(len(probabilities))]

        sorted_indices = np.argsort(probabilities)[::-1]
        top_indices = sorted_indices[:3]

        top_predictions = []
        for idx in top_indices:
            top_predictions.append(
                {
                    "class_name": class_names[int(idx)],
                    "confidence": round(float(probabilities[int(idx)]) * 100.0, 2),
                }
            )

        best_idx = int(top_indices[0])
        best_class = class_names[best_idx]
        best_confidence = round(float(probabilities[best_idx]) * 100.0, 2)

        DATABASE_PATH = BASE_DIR / "acne_insight.db"

        conn = sqlite3.connect(DATABASE_PATH)

        cursor = conn.cursor()

        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        cursor.execute(
            """
            INSERT INTO prediction_history
            (image, prediction_result, confidence_score, prediction_date)
            VALUES (?, ?, ?, ?)
            """,
            (
                filename,
                best_class,
                best_confidence,
                current_time
            )
        )

        conn.commit()
        conn.close()

        return jsonify(
            {
                "filename": safe_name,
                "predicted_class": best_class,
                "confidence": best_confidence,
                "top_predictions": top_predictions,
                "recommendation": get_recommendation(best_class),
            }
        )

    except UnidentifiedImageError:
        return jsonify({"error": "File yang diunggah bukan gambar valid."}), 400
    except Exception as error:
        return jsonify({"error": f"Gagal memproses prediksi: {error}"}), 500


@app.errorhandler(413)
def file_too_large(_error):
    return (
        jsonify({"error": f"Ukuran file melebihi {MAX_UPLOAD_SIZE_MB}MB."}),
        413,
    )

@app.get("/history")
def history():

    DATABASE_PATH = BASE_DIR / "acne_insight.db"

    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM prediction_history
        ORDER BY prediction_date DESC
    """)

    histories = cursor.fetchall()

    conn.close()

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(
        UPLOADS_DIR,
        filename
    )

# @app.route("/download-model")
# def download_model():
#     return send_file(
#         MODELS_DIR / "efficientnet_acne_final.keras",
#         as_attachment=True
#     )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
