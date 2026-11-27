"use strict";

const form = document.querySelector("#lab-form");
const result = document.querySelector("#result");
const status = document.querySelector("#run-state");
const feedback = document.querySelector("#feedback");
const run = form.querySelector(".run");
const source = form.elements.namedItem("source");
const media = form.elements.namedItem("media");
const camera = document.querySelector("#camera");
let stream;
let cameraRequest = 0;

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

const reportLink = document.querySelector("#report-open");
const reportDialog = document.querySelector("#report-dialog");

reportLink?.addEventListener("click", (event) => {
  if (!reportDialog?.showModal || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  const preview = reportDialog.querySelector("iframe");
  if (!preview.hasAttribute("src")) preview.src = reportLink.href;
  reportDialog.showModal();
});

function showStatus(label, state) {
  status.textContent = label;
  status.dataset.state = state;
}

function stopCamera() {
  cameraRequest += 1;
  stream?.getTracks().forEach((track) => track.stop());
  stream = undefined;
  if (camera) {
    camera.srcObject = null;
    camera.hidden = true;
  }
}

function syncInput() {
  const mode = media?.value;
  const cameraMode = mode === "camera";
  const upload = source.value === "upload" && !cameraMode;
  const uploadPanel = document.querySelector("#upload-panel");
  document.querySelector(".source-toggle").hidden = cameraMode;
  document.querySelector("#sample-panel").hidden = upload || cameraMode;
  uploadPanel.hidden = !upload;
  for (const field of uploadPanel.querySelectorAll("input")) {
    field.disabled = !upload;
    field.required = upload;
  }
  if (media) {
    form.elements.image.accept = mode === "video" ? ".mp4,.mov,.avi,.webm" : ".png,.jpg,.jpeg,.webp,.bmp";
    document.querySelector("#camera-panel").hidden = !cameraMode;
    for (const preview of form.querySelectorAll("[data-media]")) {
      preview.hidden = preview.dataset.media !== mode;
      if (preview.hidden || upload) preview.querySelector("video")?.pause();
    }
    if (!cameraMode) stopCamera();
  }
  for (const button of form.querySelectorAll("[data-source]")) {
    button.setAttribute("aria-pressed", String(button.dataset.source === source.value));
  }
}

if (source) {
  for (const button of form.querySelectorAll("[data-source]")) {
    button.addEventListener("click", () => {
      source.value = button.dataset.source;
      syncInput();
    });
  }
  syncInput();
}
media?.addEventListener("change", () => {
  form.elements.image.value = "";
  feedback.hidden = true;
  syncInput();
});
document.querySelector("#start-camera")?.addEventListener("click", async () => {
  stopCamera();
  const requestId = cameraRequest;
  feedback.hidden = true;
  try {
    if (!navigator.mediaDevices) throw new Error("Camera access requires localhost or HTTPS.");
    const next = await navigator.mediaDevices.getUserMedia({ video: true });
    if (requestId !== cameraRequest) {
      next.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = next;
    camera.srcObject = stream;
    camera.hidden = false;
  } catch (error) {
    if (requestId !== cameraRequest) return;
    feedback.textContent = error.name === "NotFoundError" ? "No webcam was found." :
      error.name === "NotAllowedError" ? "Camera access was denied. Allow it in the browser and try again." :
        error.message;
    feedback.hidden = false;
  }
});
window.addEventListener("pagehide", stopCamera);

function histogram(values, peak) {
  const chart = element("canvas");
  chart.width = 360;
  chart.height = 112;
  chart.setAttribute("role", "img");
  chart.setAttribute("aria-label", "Intensity histogram from 0 to 255");
  const ctx = chart.getContext("2d");
  ctx.fillStyle = "#bfd98b";
  values.forEach((count, x) => {
    const height = count / peak * 82;
    ctx.fillRect(14 + x * 1.29, 88 - height, 1.35, height);
  });
  ctx.strokeStyle = "#65655d";
  ctx.beginPath();
  ctx.moveTo(14, 89);
  ctx.lineTo(344, 89);
  ctx.stroke();
  ctx.fillStyle = "#c3c1b7";
  ctx.font = '14px "IBM Plex Mono", monospace';
  ctx.fillText("0", 13, 107);
  ctx.fillText("Intensity", 150, 107);
  ctx.fillText("255", 317, 107);
  return chart;
}

function cardView(card, histogramPeak) {
  const figure = element("figure", "result-card");
  if (card.image) {
    const img = element("img");
    img.src = card.image;
    img.alt = card.title;
    figure.append(img);
  }
  if (card.video) {
    const video = element("video");
    video.controls = true;
    video.playsInline = true;
    video.src = card.video;
    video.poster = card.poster;
    video.setAttribute("aria-label", card.title);
    figure.append(video);
  }
  const caption = element("figcaption");
  caption.append(element("strong", "", card.title));
  if (card.detail) caption.append(element("small", "", card.detail));
  if (card.histogram) caption.append(histogram(card.histogram, histogramPeak));
  if (card.download) {
    const download = element("a", "", card.video ? "Download video" : "Download full edited image");
    download.href = card.download;
    download.download = card.video ? "yolo11-annotated.mp4" : "edited-pixel.png";
    caption.append(download);
  }
  figure.append(caption);
  return figure;
}

function tableView({ headings, rows }) {
  const wrapper = element("div", "table-wrap");
  wrapper.tabIndex = 0;
  wrapper.setAttribute("role", "region");
  wrapper.setAttribute("aria-label", "Results table");
  const table = element("table");
  const head = table.createTHead().insertRow();
  for (const label of headings) {
    const cell = element("th", "", label);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.insertCell().textContent = value;
  }
  wrapper.append(table);
  return wrapper;
}

function render(payload) {
  result.replaceChildren();
  for (const group of payload.groups) {
    const section = element("section", "result-group");
    if (group.title) section.append(element("h3", "group-title", group.title));
    if (group.detail) section.append(element("p", "group-detail", group.detail));
    if (group.notice) section.append(element("p", "notice", group.notice));
    if (group.cards?.length) {
      const grid = element("div", "result-grid");
      grid.dataset.count = group.cards.length;
      const histogramPeak = Math.max(1, ...group.cards.flatMap((card) => card.histogram || []));
      grid.append(...group.cards.map((card) => cardView(card, histogramPeak)));
      section.append(grid);
    }
    if (group.table) section.append(tableView(group.table));
    result.append(section);
  }
}

async function cameraImage() {
  if (!camera.videoWidth) throw new Error("Enable the camera and wait for the preview before running detection.");
  const canvas = element("canvas");
  canvas.width = camera.videoWidth;
  canvas.height = camera.videoHeight;
  canvas.getContext("2d").drawImage(camera, 0, 0);
  const image = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", .9));
  if (!image) throw new Error("Could not capture a camera frame.");
  return image;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (run.disabled) return;
  feedback.hidden = true;
  showStatus("Running…", "running");
  result.setAttribute("aria-busy", "true");
  result.replaceChildren(element("p", "group-detail", "Processing the selected input…"));
  run.disabled = true;
  try {
    const data = new FormData(form);
    if (media?.value === "camera") data.set("image", await cameraImage(), "webcam.jpg");
    const response = await fetch(form.action, { method: "POST", body: data });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Processing failed.");
    render(payload);
    const label = payload.archived ? "Archived run" : payload.partial ? "Partial results" : "Complete";
    showStatus(label, "success");
  } catch (error) {
    result.replaceChildren(element("p", "group-detail", "Resolve the error and run the lab again."));
    feedback.textContent = error.message;
    feedback.hidden = false;
    showStatus("Error", "error");
  } finally {
    run.disabled = false;
    result.setAttribute("aria-busy", "false");
  }
});
