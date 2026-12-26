const API_BASE = "http://127.0.0.1:8000";

const statusBadge = document.getElementById("status-badge");
const enrollForm = document.getElementById("enroll-form");
const enrollMsg = document.getElementById("enroll-msg");
const galleryCount = document.getElementById("gallery-count");
const galleryList = document.getElementById("gallery-list");
const refreshGalleryBtn = document.getElementById("refresh-gallery");

const predictFile = document.getElementById("predict-file");
const predictBtn = document.getElementById("predict-btn");
const predictCanvas = document.getElementById("predict-canvas");
const predictResults = document.getElementById("predict-results");

const predictVideoFile = document.getElementById("predict-video-file");
const predictVideoBtn = document.getElementById("predict-video-btn");
const videoStatus = document.getElementById("video-status");
const outputVideo = document.getElementById("output-video");
const avgFpsVal = document.getElementById("avg-fps-val");
const totalFramesVal = document.getElementById("total-frames-val");
const videoMatchesVal = document.getElementById("video-matches-val");

const video = document.getElementById("video");
const webcamCanvas = document.getElementById("webcam-canvas");
const startCamBtn = document.getElementById("start-cam");
const stopCamBtn = document.getElementById("stop-cam");
const captureBtn = document.getElementById("capture-btn");
const webcamResults = document.getElementById("webcam-results");

let stream = null;

// --- Health Check & Gallery ---
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();
    statusBadge.textContent = `Online • Thresh: ${data.threshold} • ${data.device.toUpperCase()}`;
    statusBadge.className = "badge online";
  } catch {
    statusBadge.textContent = "Backend Offline";
    statusBadge.className = "badge offline";
  }
}

async function loadGallery() {
  try {
    const res = await fetch(`${API_BASE}/gallery`);
    const data = await res.json();
    galleryCount.textContent = data.count;
    galleryList.innerHTML = "";

    if (data.count === 0) {
      galleryList.innerHTML = `<li style="color:#94a3b8;">No identities enrolled yet.</li>`;
      return;
    }

    data.identities.forEach((name) => {
      const li = document.createElement("li");
      li.innerHTML = `<span>${name}</span>`;
      const delBtn = document.createElement("button");
      delBtn.className = "btn small danger";
      delBtn.textContent = "Delete";
      delBtn.onclick = async () => {
        await fetch(`${API_BASE}/gallery/${encodeURIComponent(name)}`, { method: "DELETE" });
        loadGallery();
      };
      li.appendChild(delBtn);
      galleryList.appendChild(li);
    });
  } catch {
    galleryList.innerHTML = `<li style="color:#ef4444;">Failed to load gallery.</li>`;
  }
}

refreshGalleryBtn.addEventListener("click", loadGallery);

// --- Enroll Form ---
enrollForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = document.getElementById("enroll-name").value.trim();
  const files = document.getElementById("enroll-file").files;
  if (!name || files.length === 0) return;

  enrollMsg.textContent = `Enrolling ${files.length} photo(s)...`;
  enrollMsg.style.color = "#94a3b8";

  const formData = new FormData();
  formData.append("name", name);
  for (let i = 0; i < files.length; i++) {
    formData.append("files", files[i]);
  }

  try {
    const res = await fetch(`${API_BASE}/enroll`, { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Enrollment failed");
    enrollMsg.textContent = data.message;
    enrollMsg.style.color = "#22c55e";
    enrollForm.reset();
    loadGallery();
  } catch (err) {
    enrollMsg.textContent = err.message;
    enrollMsg.style.color = "#ef4444";
  }
});

// --- Tabs ---
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(tab.dataset.tab).classList.add("active");
  });
});

// --- Drawing Helper ---
function drawBoxes(ctx, predictions) {
  ctx.lineWidth = 3;
  ctx.font = "bold 16px system-ui, sans-serif";

  predictions.forEach((pred) => {
    const [x, y, w, h] = pred.bbox;
    const isKnown = pred.name !== "Unknown";
    const color = isKnown ? "#22c55e" : "#ef4444";
    const label = pred.distance !== null ? `${pred.name} (${pred.distance})` : pred.name;

    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, w, h);

    const textWidth = ctx.measureText(label).width;
    ctx.fillStyle = color;
    ctx.fillRect(x, Math.max(0, y - 26), textWidth + 12, 24);

    ctx.fillStyle = "#0f172a";
    ctx.fillText(label, x + 6, Math.max(18, y - 8));
  });
}

// --- Image Upload Recognition ---
predictBtn.addEventListener("click", async () => {
  const file = predictFile.files[0];
  if (!file) {
    predictResults.textContent = "Please choose an image first.";
    return;
  }

  predictResults.textContent = "Running recognition...";
  const img = new Image();
  img.src = URL.createObjectURL(file);
  await new Promise((resolve) => (img.onload = resolve));

  predictCanvas.width = img.width;
  predictCanvas.height = img.height;
  const ctx = predictCanvas.getContext("2d");
  ctx.drawImage(img, 0, 0);

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API_BASE}/predict/image`, { method: "POST", body: formData });
    const data = await res.json();
    drawBoxes(ctx, data.predictions);

    if (data.faces_detected === 0) {
      predictResults.textContent = "No faces detected in this image.";
    } else {
      predictResults.innerHTML = data.predictions
        .map((p) => `• <strong>${p.name}</strong> — distance: ${p.distance ?? "N/A"} (thresh: ${p.threshold})`)
        .join("<br/>");
    }
  } catch {
    predictResults.textContent = "Error contacting backend.";
  }
});

// --- Video Upload Recognition ---
predictVideoBtn.addEventListener("click", async () => {
  const file = predictVideoFile.files[0];
  if (!file) {
    videoStatus.textContent = "Please choose a video file first.";
    videoStatus.style.color = "#ef4444";
    return;
  }

  videoStatus.textContent = "Processing video frames on backend... Please wait.";
  videoStatus.style.color = "#94a3b8";
  outputVideo.style.display = "none";
  avgFpsVal.textContent = "--";
  totalFramesVal.textContent = "--";
  videoMatchesVal.textContent = "--";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API_BASE}/predict/video`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || "Video processing failed.");
    }

    const avgFps = res.headers.get("X-Avg-FPS") || "N/A";
    const totalFrames = res.headers.get("X-Total-Frames") || "N/A";
    const matches = res.headers.get("X-Matches") || "None";

    avgFpsVal.textContent = avgFps;
    totalFramesVal.textContent = totalFrames;
    videoMatchesVal.textContent = matches;

    const blob = await res.blob();
    const videoUrl = URL.createObjectURL(blob);
    outputVideo.src = videoUrl;
    outputVideo.style.display = "block";

    videoStatus.textContent = `Done! Processed ${totalFrames} frames at ${avgFps} Avg FPS.`;
    videoStatus.style.color = "#22c55e";
  } catch (err) {
    videoStatus.textContent = `Error: ${err.message}`;
    videoStatus.style.color = "#ef4444";
  }
});

// --- Webcam Recognition ---
startCamBtn.addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    startCamBtn.disabled = true;
    stopCamBtn.disabled = false;
    captureBtn.disabled = false;
    webcamResults.textContent = "Camera ready. Click 'Recognize Frame'.";
  } catch {
    webcamResults.textContent = "Could not access webcam.";
  }
});

stopCamBtn.addEventListener("click", () => {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  webcamCanvas.getContext("2d").clearRect(0, 0, webcamCanvas.width, webcamCanvas.height);
  startCamBtn.disabled = false;
  stopCamBtn.disabled = true;
  captureBtn.disabled = true;
  webcamResults.textContent = "Camera stopped.";
});

captureBtn.addEventListener("click", async () => {
  if (!stream) return;

  const offscreen = document.createElement("canvas");
  offscreen.width = video.videoWidth;
  offscreen.height = video.videoHeight;
  offscreen.getContext("2d").drawImage(video, 0, 0);

  webcamCanvas.width = video.videoWidth;
  webcamCanvas.height = video.videoHeight;
  const ctx = webcamCanvas.getContext("2d");
  ctx.clearRect(0, 0, webcamCanvas.width, webcamCanvas.height);

  offscreen.toBlob(async (blob) => {
    const formData = new FormData();
    formData.append("file", blob, "frame.jpg");

    try {
      const res = await fetch(`${API_BASE}/predict/image`, { method: "POST", body: formData });
      const data = await res.json();
      drawBoxes(ctx, data.predictions);
      webcamResults.innerHTML =
        data.faces_detected === 0
          ? "No faces detected."
          : data.predictions
              .map((p) => `• <strong>${p.name}</strong> — distance: ${p.distance ?? "N/A"}`)
              .join("<br/>");
    } catch {
      webcamResults.textContent = "Error contacting backend.";
    }
  }, "image/jpeg");
});

// Init
checkHealth();
loadGallery();