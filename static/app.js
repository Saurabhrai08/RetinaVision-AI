"use strict";

const photo = document.querySelector("#photo");
const preview = document.querySelector("#preview");
const placeholder = document.querySelector("#placeholder");
const status = document.querySelector("#image-status");
const analyze = document.querySelector("#analyze");
const remove = document.querySelector("#remove");
const pending = document.querySelector("#pending");
const result = document.querySelector("#result");
const report = document.querySelector("#report");
const allowedTypes = new Set(["image/jpeg", "image/png", "image/webp"]);

let selectedFile = null;
let photoUrl = null;
let request = null;

function reset() {
  request?.abort();
  request = null;
  analyze.disabled = true;
  analyze.textContent = "Analyze image";
  selectedFile = null;
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = null;
  preview.removeAttribute("src");
  preview.hidden = true;
  placeholder.hidden = false;
  remove.hidden = true;
  result.hidden = true;
  report.hidden = true;
  pending.hidden = false;
  pending.textContent = "Choose a fundus image and select Analyze image to run the model.";
}

photo.addEventListener("change", async () => {
  reset();
  status.textContent = "";
  const file = photo.files[0];
  if (!file) return;
  if (!allowedTypes.has(file.type) || file.size > 15 * 1024 * 1024) {
    status.textContent = "Choose a JPEG, PNG, or WebP image up to 15 MB.";
    photo.value = "";
    return;
  }
  const url = URL.createObjectURL(file);
  photoUrl = url;
  preview.src = url;
  try {
    await preview.decode();
    if (photoUrl !== url) return;
    selectedFile = file;
    preview.hidden = false;
    placeholder.hidden = true;
    remove.hidden = false;
    analyze.disabled = false;
    status.textContent = file.name;
  } catch {
    if (photoUrl !== url) return;
    reset();
    status.textContent = "This image could not be opened.";
    photo.value = "";
  }
});

remove.addEventListener("click", () => {
  reset();
  photo.value = "";
  status.textContent = "Image removed.";
  photo.focus();
});

analyze.addEventListener("click", async () => {
  if (!selectedFile || request) return;
  const controller = new AbortController();
  request = controller;
  analyze.disabled = true;
  analyze.textContent = "Analyzing…";
  result.hidden = true;
  report.hidden = true;
  pending.hidden = false;
  pending.textContent = "Estimating vessel density from the selected image…";
  try {
    const response = await fetch("/api/screen", {
      method: "POST",
      body: selectedFile,
      signal: controller.signal,
    });
    const data = await response.json();
    if (request !== controller) return;
    if (!response.ok) throw new Error(data.detail || "The analysis failed.");
    document.querySelector("#score").textContent = data.score.toFixed(3);
    const flagged = data.above_threshold;
    result.dataset.outcome = flagged ? "flagged" : "below";
    document.querySelector("#screening-label").textContent = flagged
      ? "Glaucoma screening flag — review suggested"
      : "Below the glaucoma screening threshold";
    const threshold = data.threshold.toFixed(2);
    document.querySelector("#interpretation").textContent = flagged
      ? `The score meets the experimental threshold of ${threshold}. This flag does not establish a diagnosis.`
      : `The score is below ${threshold}. This result cannot rule out glaucoma.`;
    document.querySelector("#basis").textContent =
      `Estimated vessel density: ${(data.vessel_density * 100).toFixed(2)}%.`;
    document.querySelector("#meter").value = data.score;
    for (const [key, uri] of Object.entries(data.maps)) {
      document.querySelector("#map-" + key).src = uri;
    }
    const measures = data.measurements;
    document.querySelector("#metric-density").textContent = (data.vessel_density * 100).toFixed(2) + "%";
    document.querySelector("#metric-calibre").textContent =
      measures.calibre === null ? "Unavailable" : measures.calibre.toFixed(2) + " px";
    document.querySelector("#metric-tortuosity").textContent =
      measures.tortuosity === null ? "Unavailable" : measures.tortuosity.toFixed(3);
    document.querySelector("#metric-junctions").textContent = measures.junctions;
    document.querySelector("#segments").textContent =
      `Tortuosity based on ${measures.segments} eligible skeleton segments.`;
    report.hidden = false;
    pending.hidden = true;
    result.hidden = false;
  } catch (error) {
    if (request !== controller) return;
    pending.textContent = error instanceof Error ? error.message : "The analysis failed.";
  } finally {
    if (request === controller) {
      request = null;
      analyze.disabled = false;
      analyze.textContent = "Analyze image";
    }
  }
});
