import { runPipeline } from "./pipeline.ts";
import { fileToImage } from "./imageUtils.ts";
import { enroll, identify } from "./catalogue.ts";
import type { EmbeddedDetection } from "./types.ts";

// Ajusta esto para que coincida con las clases con las que se entrenó tu modelo
// YOLOv8-small (mismo orden que en training/data.yaml).
const CLASS_LABELS = ["aleta-dorsal", "mancha-de-silla", "mancha-ocular", "aleta-caudal"];

const fileInput = document.querySelector<HTMLInputElement>("#file")!;
const runButton = document.querySelector<HTMLButtonElement>("#run")!;
const statusEl = document.querySelector<HTMLSpanElement>("#status")!;
const canvas = document.querySelector<HTMLCanvasElement>("#canvas")!;
const resultsEl = document.querySelector<HTMLDivElement>("#results")!;
const thresholdInput = document.querySelector<HTMLInputElement>("#threshold")!;
const thresholdValue = document.querySelector<HTMLSpanElement>("#thresholdValue")!;

let currentImage: HTMLImageElement | null = null;

function setStatus(msg: string) {
  statusEl.textContent = msg;
}

/** Draw the uploaded image and overlay detection boxes onto the main canvas. */
function renderImage(img: HTMLImageElement, dets: EmbeddedDetection[] = []) {
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0);

  const fontSize = Math.max(14, Math.round(img.naturalWidth / 50));
  const pad = 4;
  ctx.lineWidth = Math.max(2, Math.round(img.naturalWidth / 400));
  ctx.font = `${fontSize}px system-ui`;
  ctx.textBaseline = "top";
  for (const d of dets) {
    const label = CLASS_LABELS[d.classId] ?? `clase ${d.classId}`;
    ctx.strokeStyle = "#2dd4bf";
    ctx.strokeRect(d.x, d.y, d.w, d.h);

    const text = `${label} ${(d.score * 100).toFixed(0)}%`;
    const textW = ctx.measureText(text).width;
    const tagH = fontSize + pad * 2;

    // Flip label inside the box when it would go above the image edge.
    const above = d.y >= tagH;
    const tagY = above ? d.y - tagH : d.y;

    // Dark background so the text is always legible.
    ctx.fillStyle = "rgba(0,0,0,0.65)";
    ctx.fillRect(d.x, tagY, textW + pad * 2, tagH);

    ctx.fillStyle = "#2dd4bf";
    ctx.fillText(text, d.x + pad, tagY + pad);
  }
}

/** Render one result card per embedded detection. */
function renderResults(dets: EmbeddedDetection[]) {
  resultsEl.replaceChildren();
  if (dets.length === 0) {
    resultsEl.textContent = "No se detectaron partes de orca.";
    return;
  }
  for (const d of dets) {
    const label = CLASS_LABELS[d.classId] ?? `class ${d.classId}`;
    const preview = Array.from(d.embedding.slice(0, 8))
      .map((x) => x.toFixed(3))
      .join(", ");

    const card = document.createElement("div");
    card.className = "card";
    d.cropCanvas.classList.add("crop");
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.innerHTML = `
      <div class="label">${label} · ${(d.score * 100).toFixed(0)}%</div>
      <div class="vec">dim=${d.embedding.length} · [${preview}, …]</div>
    `;

    // Catalogue controls: enroll this crop under a whale id, or identify it.
    const actions = document.createElement("div");
    actions.className = "actions";
    const idInput = document.createElement("input");
    idInput.placeholder = "id de orca (p. ej. T046)";
    const enrollBtn = document.createElement("button");
    enrollBtn.textContent = "Registrar";
    const idBtn = document.createElement("button");
    idBtn.textContent = "Identificar";
    const out = document.createElement("div");
    out.className = "match";

    enrollBtn.addEventListener("click", async () => {
      if (!idInput.value.trim()) return void (out.textContent = "Introduce primero un id de orca.");
      try {
        const s = await enroll(idInput.value.trim(), label, d.embedding);
        out.textContent = `Registrada. Catálogo: ${s.vectors} recortes / ${s.individuals} orcas.`;
      } catch (e) {
        out.textContent = `Error: ${(e as Error).message}`;
      }
    });
    idBtn.addEventListener("click", async () => {
      try {
        const matches = await identify(d.embedding);
        out.textContent = matches.length
          ? matches
              .slice(0, 3)
              .map((m) => `${m.whaleId} ${(m.bestSimilarity * 100).toFixed(1)}% (${m.votes})`)
              .join("  ·  ")
          : "Sin coincidencias — ¿catálogo vacío?";
      } catch (e) {
        out.textContent = `Error: ${(e as Error).message}`;
      }
    });

    actions.append(idInput, enrollBtn, idBtn);
    meta.append(actions, out);
    card.append(d.cropCanvas, meta);
    resultsEl.append(card);
  }
}

fileInput.addEventListener("change", async () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  currentImage = await fileToImage(file);
  renderImage(currentImage);
  resultsEl.replaceChildren();
  runButton.disabled = false;
  setStatus("Imagen cargada. Haz clic en «Ejecutar pipeline».");
});

async function runPipelineNow() {
  if (!currentImage) return;
  runButton.disabled = true;
  try {
    const scoreThreshold = Number(thresholdInput.value) / 100;
    const dets = await runPipeline(currentImage, setStatus, scoreThreshold);
    renderImage(currentImage, dets);
    renderResults(dets);
  } catch (err) {
    console.error(err);
    setStatus(`Error: ${(err as Error).message}`);
  } finally {
    runButton.disabled = false;
  }
}

runButton.addEventListener("click", runPipelineNow);

// Live-update the label as the slider moves; re-run only on release.
thresholdInput.addEventListener("input", () => {
  thresholdValue.textContent = `${thresholdInput.value}%`;
});
thresholdInput.addEventListener("change", () => {
  if (currentImage) runPipelineNow();
});
