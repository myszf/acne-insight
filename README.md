# 🩺 Acne Insight

Acne Insight is a web-based application that classifies acne types from facial images using **EfficientNetB1** and provides treatment recommendations based on the prediction results.

This project was developed as part of an academic project to explore the implementation of **Deep Learning**, **Transfer Learning**, and **Flask** in a real-world image classification application.

---

## 📖 About

Acne Insight is a web application that helps classify facial acne into five different categories using a Convolutional Neural Network (CNN) based on the EfficientNetB1 architecture.

Users can upload an image through the web interface, receive the predicted acne type along with its confidence score, and view treatment recommendations. The application also includes an admin dashboard for managing prediction history.

---

## ✨ Features

- 🖼️ Upload facial images for acne detection.
- 🤖 Classify acne using EfficientNetB1.
- 💊 Display treatment recommendations.
- 📊 Show prediction confidence scores.
- 📜 Save prediction history.
- 👤 Admin dashboard for system management.

---

## 🧠 AI Model

The acne classification model is built using **EfficientNetB1**, a pre-trained Convolutional Neural Network (CNN) initialized with ImageNet weights. The model was fine-tuned to classify facial acne images into five categories.

### Acne Classes

- Blackheads
- Whiteheads
- Papules
- Pustules
- Cysts

### Model Performance

| Metric | Value |
|--------|-------:|
| Accuracy | **90.08%** |
| Precision | **90.96%** |
| Recall | **89.00%** |

The model was trained using TensorFlow and optimized with data augmentation techniques to improve generalization performance.

---

## 📊 Dataset

The model was trained using publicly available acne image datasets collected from **Kaggle** and **Roboflow**. The dataset was divided into training, validation, and test sets.

### Acne Classes

- Blackheads
- Whiteheads
- Papules
- Pustules
- Cysts

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|------------|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| AI Architecture | EfficientNetB1 (Transfer Learning) |
| Backend | Flask |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript |
| Image Processing | Pillow, NumPy |
| Development Tools | Visual Studio Code, Jupyter Notebook |

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/myszf/acne-insight.git
cd acne-insight
```

### 2. Create a virtual environment

Windows

```bash
python -m venv venv
venv\Scripts\activate
```

macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify the model files

Ensure that the trained model is available inside the `models/` directory.

### 5. Run the application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## 📂 Project Structure

```text
acne-insight/
├── configs/
├── metrics/
├── models/
├── notebooks/
│   └── train.ipynb
├── uploads/
├── web/
├── app.py
├── acne_insight.db
├── requirements.txt
├── README.md
└── .gitignore
```