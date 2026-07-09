/* ══════════════════════════════════════════════════════
   Acne Insight — Application Logic
   ══════════════════════════════════════════════════════ */

// ─── DOM Elements ───
const dropZone = document.getElementById("dropZone");
const imageInput = document.getElementById("imageInput");
const previewWrap = document.getElementById("previewWrap");
const previewImage = document.getElementById("previewImage");
const analyzeButton = document.getElementById("analyzeButton");
const statusText = document.getElementById("statusText");
const resultCard = document.getElementById("resultCard");
const resultEmptyState = document.getElementById("resultEmptyState");
const resultContent = document.getElementById("resultContent");
const predictedClass = document.getElementById("predictedClass");
const confidenceText = document.getElementById("confidenceText");
const confidenceBar = document.getElementById("confidenceBar");
const topPredictions = document.getElementById("topPredictions");
const recFocus = document.getElementById("recFocus");
const recSteps = document.getElementById("recSteps");
const recIngredients = document.getElementById("recIngredients");
const recDoctorNote = document.getElementById("recDoctorNote");
const navbar = document.getElementById("navbar");
const fileName = document.getElementById("fileName");
const changeImageBtn = document.getElementById("changeImageBtn");
const themeToggle = document.getElementById("themeToggle");
const mobileToggle = document.getElementById("mobileToggle");
const navMenu = document.getElementById("navMenu");

let selectedFile = null;
const THEME_STORAGE_KEY = "acne-insight-theme";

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

  if (themeToggle) {
    const nextTheme = theme === "dark" ? "terang" : "gelap";
    themeToggle.setAttribute("aria-label", `Aktifkan mode ${nextTheme}`);
    themeToggle.setAttribute("title", `Aktifkan mode ${nextTheme}`);
  }
}

function saveTheme(theme) {
  try {
    localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch (_error) {
    // Theme still applies even when storage is unavailable.
  }
}

applyTheme(getPreferredTheme());

// ─── Status Helper ───
function setStatus(message, kind) {
  statusText.textContent = message || "";
  statusText.className = "status-bar";
  if (kind === "ok") statusText.classList.add("ok");
  if (kind === "err") statusText.classList.add("err");
}

// ─── File Selection ───
function onFileSelected(file) {
  if (!file || !file.type.startsWith("image/")) {
    setStatus("File harus berupa gambar.", "err");
    return;
  }

  selectedFile = file;
  analyzeButton.disabled = false;

  const reader = new FileReader();
  reader.onload = function (event) {
    previewImage.src = event.target.result;
    previewWrap.style.display = "block";
    dropZone.style.display = "none";
    fileName.textContent = file.name;
  };
  reader.readAsDataURL(file);

  setStatus("Gambar siap diproses.", "ok");
}

// ─── Change Image ───
if (changeImageBtn) {
  changeImageBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    imageInput.value = "";
    selectedFile = null;
    analyzeButton.disabled = true;
    previewWrap.style.display = "none";
    dropZone.style.display = "block";
    setStatus("", "");
  });
}

// ─── Render Prediction Results ───
function renderPrediction(payload) {
  // Show result card and content
  resultCard.classList.add("visible");
  resultEmptyState.style.display = "none";
  resultContent.style.display = "block";

  // Main prediction
  predictedClass.textContent = payload.predicted_class;
  const conf = Number(payload.confidence).toFixed(2);
  confidenceText.textContent = conf + "%";

  // Animate confidence bar
  requestAnimationFrame(() => {
    confidenceBar.style.width = conf + "%";
  });

  // Top 3 predictions
  topPredictions.innerHTML = "";
  (payload.top_predictions || []).forEach((item, index) => {
    const li = document.createElement("li");
    const confVal = Number(item.confidence).toFixed(2);
    li.innerHTML = `
      <span style="display:flex;align-items:center;gap:8px;">
        <span style="
          width:24px;height:24px;border-radius:6px;
          background:${index === 0 ? 'var(--gradient-coral)' : index === 1 ? 'var(--gradient-teal)' : 'var(--gradient-purple)'};
          display:grid;place-items:center;font-size:12px;font-weight:700;color:#fff;flex-shrink:0;
        ">${index + 1}</span>
        ${item.class_name}
      </span>
      <strong>${confVal}%</strong>
    `;
    li.style.animationDelay = `${index * 0.1}s`;
    topPredictions.appendChild(li);
  });

  // Recommendation
  const recommendation = payload.recommendation || {};
  recFocus.textContent = recommendation.focus || "-";

  recSteps.innerHTML = "";
  (recommendation.steps || []).forEach((step) => {
    const li = document.createElement("li");
    li.textContent = step;
    recSteps.appendChild(li);
  });

  recIngredients.innerHTML = "";
  (recommendation.ingredients || []).forEach((ingredient) => {
    const chip = document.createElement("span");
    chip.textContent = ingredient;
    recIngredients.appendChild(chip);
  });

  recDoctorNote.textContent = recommendation.doctor_note || "-";

  // Scroll to result
  resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ─── Analyze Image ───
async function analyzeImage() {
  if (!selectedFile) {
    setStatus("Pilih gambar terlebih dahulu.", "err");
    return;
  }

  analyzeButton.disabled = true;
  analyzeButton.classList.add("loading");
  setStatus("Menganalisis gambar dengan AI...", "ok");

  try {
    const formData = new FormData();
    formData.append("image", selectedFile);

    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Prediksi gagal.");
    }

    renderPrediction(payload);
    setStatus("Analisis selesai.", "ok");
  } catch (error) {
    setStatus(error.message, "err");
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.classList.remove("loading");
  }
}

// ─── Health Check ───
async function checkHealth() {
  try {
    const response = await fetch("/health");
    const payload = await response.json();
    if (!response.ok || payload.status !== "ok") {
      setStatus("Server aktif tetapi model belum siap.", "err");
    }
  } catch (_error) {
    // Silently handle - UI will still work when server is available
  }
}

// ─── Event Listeners ───

if (themeToggle) {
  themeToggle.addEventListener("click", () => {
    const currentTheme = document.documentElement.getAttribute("data-theme") || "dark";
    const nextTheme = currentTheme === "dark" ? "light" : "dark";

    applyTheme(nextTheme);
    saveTheme(nextTheme);
  });
}

function closeMobileMenu() {
  if (!navMenu || !mobileToggle) return;
  navMenu.classList.remove("open");
  mobileToggle.setAttribute("aria-expanded", "false");
  mobileToggle.setAttribute("aria-label", "Buka menu");
}

if (mobileToggle && navMenu) {
  mobileToggle.addEventListener("click", () => {
    const isOpen = navMenu.classList.toggle("open");
    mobileToggle.setAttribute("aria-expanded", String(isOpen));
    mobileToggle.setAttribute("aria-label", isOpen ? "Tutup menu" : "Buka menu");
  });
}

// Drop Zone clicks
dropZone.addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", (event) => {
  if (event.target.files && event.target.files[0]) {
    onFileSelected(event.target.files[0]);
  }
});

// Drag & Drop
["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("drag");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag");
  });
});

dropZone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  onFileSelected(file);
});

// Analyze button
analyzeButton.addEventListener("click", analyzeImage);

// ─── Navbar Scroll Effect ───
let lastScroll = 0;
window.addEventListener("scroll", () => {
  const currentScroll = window.scrollY;
  if (currentScroll > 50) {
    navbar.classList.add("scrolled");
  } else {
    navbar.classList.remove("scrolled");
  }
  lastScroll = currentScroll;
}, { passive: true });

// ─── Smooth Scroll for Navigation Links ───
document.querySelectorAll('a[href^="#"]').forEach((anchor) => {
  anchor.addEventListener("click", function (e) {
    const targetId = this.getAttribute("href");
    if (targetId === "#") return;
    e.preventDefault();
    const targetEl = document.querySelector(targetId);
    if (targetEl) {
      closeMobileMenu();
      const offset = 80; // navbar height
      const y = targetEl.getBoundingClientRect().top + window.scrollY - offset;
      window.scrollTo({ top: y, behavior: "smooth" });
    }
  });
});

// ─── Intersection Observer for Scroll Animations ───
const observerOptions = {
  root: null,
  rootMargin: "0px 0px -80px 0px",
  threshold: 0.1,
};

const animationObserver = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (entry.isIntersecting) {
      entry.target.classList.add("visible");
      animationObserver.unobserve(entry.target);
    }
  });
}, observerOptions);

document.querySelectorAll(".animate-on-scroll").forEach((el) => {
  animationObserver.observe(el);
});

// ─── Active Nav Link Tracking ───
const sections = document.querySelectorAll("section[id]");
const navLinks = document.querySelectorAll(".nav-links a:not(.nav-cta)");

const sectionObserver = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (entry.isIntersecting) {
      navLinks.forEach((link) => {
        link.classList.remove("active");
        if (link.getAttribute("href") === "#" + entry.target.id) {
          link.classList.add("active");
        }
      });
    }
  });
}, { rootMargin: "-100px 0px -50% 0px", threshold: 0 });

sections.forEach((section) => sectionObserver.observe(section));

// ─── Show Result Card with Empty State ───
resultCard.classList.add("visible");

// ─── Initialize ───
checkHealth();
