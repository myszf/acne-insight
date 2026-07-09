// ─── Theme Toggle ───
function getStoredTheme() {
  try {
    const theme = localStorage.getItem(THEME_STORAGE_KEY);
    return theme === "light" || theme === "dark" ? theme : null;
  } catch (_error) {
    return null;
  }
}

function getPreferredTheme() {
  const storedTheme = getStoredTheme();
  if (storedTheme) return storedTheme;
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  document.documentElement.style.colorScheme = theme;
}

function saveTheme(theme) {
  try {
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch (_error) {
    // Theme still applies even when storage is unavailable.
  }
}

applyTheme(getPreferredTheme());

const themeToggle =
  document.getElementById("themeToggle");

const THEME_STORAGE_KEY =
  "acne-insight-theme";

themeToggle?.addEventListener("click", () => {

  const currentTheme =
    document.documentElement.getAttribute(
      "data-theme"
    );

  const nextTheme =
    currentTheme === "dark"
      ? "light"
      : "dark";

  applyTheme(nextTheme);
  saveTheme(nextTheme);

});


// ===== TEST IMAGE PREVIEW =====

const testImageInput = document.getElementById("test-image-input");
const previewImg = document.getElementById("preview-img");
const previewPlaceholder = document.getElementById("preview-placeholder");

if (testImageInput) {

  testImageInput.addEventListener("change", function () {

    const file = this.files[0];

    if (!file) return;

    const reader = new FileReader();

    reader.onload = function (e) {

      previewImg.src = e.target.result;

      previewImg.classList.remove("hidden");

      document
        .getElementById("preview-overlay")
        .classList.remove("hidden");

      document
        .querySelector("#upload-zone h4")
        ?.classList.add("hidden");

      document
        .querySelector("#upload-zone p")
        ?.classList.add("hidden");
          };

          reader.readAsDataURL(file);

        });

}

// ===== TESTING MODEL =====

const runTestingBtn = document.getElementById("run-testing-btn");

if (runTestingBtn) {

  runTestingBtn.addEventListener("click", async () => {

    const file =
      testImageInput.files[0];

    if (!file) {

      alert("Pilih gambar terlebih dahulu.");

      return;

    }

    runTestingBtn.disabled = true;
    runTestingBtn.innerText = "Testing...";

    try {

      const formData = new FormData();

      formData.append("image", file);

      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json();

      if (!response.ok) {
        throw new Error(
          payload.error || "Prediction failed."
        );
      }

      // prediction result
      document.getElementById(
        "prediction-result"
      ).innerText =
        payload.predicted_class;

      // confidence
      const confidence =
        Number(payload.confidence).toFixed(2);

      document.getElementById(
        "confidence-text"
      ).innerText =
        confidence + "%";

      document.getElementById(
        "confidence-bar"
      ).style.width =
        confidence + "%";

      // top predictions
      const topPredictions =
        document.getElementById(
          "top-predictions"
        );

      topPredictions.innerHTML = "";

      payload.top_predictions.forEach(
        (item) => {

          const li =
            document.createElement("li");

          li.innerHTML = `
            ${item.class_name}
            <strong>
              ${Number(item.confidence).toFixed(2)}%
            </strong>
          `;

          topPredictions.appendChild(li);

        }
      );

    } catch (error) {

      alert(error.message);

    } finally {

      runTestingBtn.disabled = false;
      runTestingBtn.innerText =
        "Run Testing";

    }

  });

}

const sections = document.querySelectorAll(
  "#pipeline, #analytics, #testing, #history"
);

const navLinks = document.querySelectorAll(".nav-links a");

const observer = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        const id = entry.target.id;

        navLinks.forEach((link) => {
          link.classList.remove("active");

          if (link.getAttribute("href") === `#${id}`) {
            link.classList.add("active");
          }
        });
      }
    });
  },
  {
    threshold: 0.4
  }
);

sections.forEach((section) => {
  observer.observe(section);
});