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
const webcamResults = document.getElementById("webcam-results");

let stream = null;
let webcamRunning = false;
let isPredictingFrame = false;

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
      galleryList.innerHTML = `<li style="color:#cbd5e1;">No identities enrolled yet.</li>`;
      return;
    }

    data.identities.forEach((name) => {
      const count = data.photo_counts?.[name] ?? 1;
      const photoLabel = count === 1 ? "1 photo" : `${count} photos`;

      const li = document.createElement("li");
      const info = document.createElement("div");
      info.className = "gallery-item-info";
      info.innerHTML = `
        <span class="gallery-name">${name}</span>
        <span class="photo-count-pill">${photoLabel}</span>
      `;

      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-sm danger";
      delBtn.textContent = "Delete";
      delBtn.onclick = async () => {
        await fetch(`${API_BASE}/gallery/${encodeURIComponent(name)}`, { method: "DELETE" });
        loadGallery();
      };

      li.appendChild(info);
      li.appendChild(delBtn);
      galleryList.appendChild(li);
    });
  } catch {
    galleryList.innerHTML = `<li style="color:#f87171;">Failed to load gallery.</li>`;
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
  enrollMsg.style.color = "#cbd5e1";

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
    enrollMsg.style.color = "#4ade80";
    enrollForm.reset();
    loadGallery();
  } catch (err) {
    enrollMsg.textContent = err.message;
    enrollMsg.style.color = "#f87171";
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

    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, x + 6, Math.max(18, y - 8));
  });
}

// --- Image Upload Recognition ---
predictBtn.addEventListener("click", async () => {
  const file = predictFile.files[0];
  if (!file) {
    predictResults.textContent = "Please choose an image first.";
    predictResults.className = "results-box empty";
    return;
  }

  predictResults.textContent = "Running recognition...";
  predictResults.className = "results-box empty";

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
      predictResults.className = "results-box empty";
    } else {
      predictResults.className = "results-box";
      predictResults.innerHTML = data.predictions
        .map((p) => `• <strong>${p.name}</strong> — distance: ${p.distance ?? "N/A"} (thresh: ${p.threshold})`)
        .join("<br/>");
    }
  } catch {
    predictResults.textContent = "Error contacting backend.";
    predictResults.className = "results-box empty";
  }
});

// --- Video Upload Recognition ---
predictVideoBtn.addEventListener("click", async () => {
  const file = predictVideoFile.files[0];
  if (!file) {
    videoStatus.textContent = "Please choose a video file first.";
    videoStatus.style.color = "#f87171";
    return;
  }

  videoStatus.textContent = "Processing video frames on backend... Please wait.";
  videoStatus.style.color = "#cbd5e1";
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
    videoStatus.style.color = "#4ade80";
  } catch (err) {
    videoStatus.textContent = `Error: ${err.message}`;
    videoStatus.style.color = "#f87171";
  }
});

// --- Continuous Live Webcam Recognition ---
async function runContinuousWebcamLoop() {
  if (!webcamRunning || !stream) return;

  if (!isPredictingFrame && video.videoWidth > 0 && video.videoHeight > 0) {
    isPredictingFrame = true;

    const offscreen = document.createElement("canvas");
    offscreen.width = video.videoWidth;
    offscreen.height = video.videoHeight;
    offscreen.getContext("2d").drawImage(video, 0, 0);

    if (webcamCanvas.width !== video.videoWidth || webcamCanvas.height !== video.videoHeight) {
      webcamCanvas.width = video.videoWidth;
      webcamCanvas.height = video.videoHeight;
    }

    const tStart = performance.now();

    offscreen.toBlob(async (blob) => {
      if (!blob || !webcamRunning) {
        isPredictingFrame = false;
        return;
      }

      const formData = new FormData();
      formData.append("file", blob, "frame.jpg");

      try {
        const res = await fetch(`${API_BASE}/predict/image`, { method: "POST", body: formData });
        const data = await res.json();

        const ctx = webcamCanvas.getContext("2d");
        ctx.clearRect(0, 0, webcamCanvas.width, webcamCanvas.height);

        if (webcamRunning) {
          drawBoxes(ctx, data.predictions);
          const fps = (1000 / Math.max(performance.now() - tStart, 1)).toFixed(1);

          if (data.faces_detected === 0) {
            webcamResults.textContent = `Live (${fps} FPS) — No faces detected.`;
            webcamResults.className = "results-box empty";
          } else {
            webcamResults.className = "results-box";
            webcamResults.innerHTML =
              `<span style="color:#7dd3fc;">Live (${fps} FPS)</span><br/>` +
              data.predictions
                .map((p) => `• <strong>${p.name}</strong> — distance: ${p.distance ?? "N/A"}`)
                .join("<br/>");
          }
        }
      } catch {
        if (webcamRunning) {
          webcamResults.textContent = "Error contacting backend.";
          webcamResults.className = "results-box empty";
        }
      } finally {
        isPredictingFrame = false;
        if (webcamRunning) {
          setTimeout(runContinuousWebcamLoop, 100);
        }
      }
    }, "image/jpeg", 0.8);
  } else if (webcamRunning) {
    setTimeout(runContinuousWebcamLoop, 100);
  }
}

startCamBtn.addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    webcamRunning = true;
    startCamBtn.disabled = true;
    stopCamBtn.disabled = false;
    webcamResults.textContent = "Camera started. Live recognition running...";
    webcamResults.className = "results-box empty";
    video.onloadedmetadata = () => runContinuousWebcamLoop();
  } catch {
    webcamResults.textContent = "Could not access webcam.";
    webcamResults.className = "results-box empty";
  }
});

stopCamBtn.addEventListener("click", () => {
  webcamRunning = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  webcamCanvas.getContext("2d").clearRect(0, 0, webcamCanvas.width, webcamCanvas.height);
  startCamBtn.disabled = false;
  stopCamBtn.disabled = true;
  webcamResults.textContent = "Camera stopped.";
  webcamResults.className = "results-box empty";
});

// Init
checkHealth();
loadGallery();  