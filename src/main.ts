import { identify, type WhaleMatch } from "./catalogue.ts";
import { fileToImage } from "./imageUtils.ts";
import type { PartLabel } from "./modelManifest.ts";
import { runPipeline } from "./pipeline.ts";
import type { EmbeddedDetection } from "./types.ts";

const fileInput = document.querySelector<HTMLInputElement>("#file")!;
const runButton = document.querySelector<HTMLButtonElement>("#run")!;
const status = document.querySelector<HTMLSpanElement>("#status")!;
const imageCanvas = document.querySelector<HTMLCanvasElement>("#canvas")!;
const results = document.querySelector<HTMLDivElement>("#results")!;

const PART_NAMES: Record<PartLabel, string> = {
  "aleta-dorsal": "dorsal fin",
  "mancha-de-silla": "saddle patch",
  "mancha-ocular": "eye patch",
};

let currentImage: HTMLImageElement | null = null;

function setStatus(message: string): void {
  status.textContent = message;
}

function drawImage(image: HTMLImageElement, detections: EmbeddedDetection[] = []): void {
  imageCanvas.width = image.naturalWidth;
  imageCanvas.height = image.naturalHeight;
  const context = imageCanvas.getContext("2d")!;
  context.drawImage(image, 0, 0);
  context.lineWidth = Math.max(2, Math.round(image.naturalWidth / 400));
  context.font = `${Math.max(14, Math.round(image.naturalWidth / 50))}px system-ui`;
  context.textBaseline = "top";

  for (const detection of detections) {
    const label = `${PART_NAMES[detection.partLabel]} · ${(detection.score * 100).toFixed(0)}%`;
    context.strokeStyle = "#2dd4bf";
    context.strokeRect(detection.x, detection.y, detection.w, detection.h);
    const textWidth = context.measureText(label).width;
    const tagHeight = 24;
    const tagY = detection.y >= tagHeight ? detection.y - tagHeight : detection.y;
    context.fillStyle = "rgba(0, 0, 0, 0.7)";
    context.fillRect(detection.x, tagY, textWidth + 12, tagHeight);
    context.fillStyle = "#2dd4bf";
    context.fillText(label, detection.x + 6, tagY + 4);
  }
}

function renderReferences(candidate: WhaleMatch): HTMLElement {
  const references = document.createElement("div");
  references.className = "references";
  for (const reference of candidate.references) {
    if (!reference.sha256) continue;
    const image = document.createElement("img");
    image.src = `/models/gallery-crops/${reference.sha256}.png`;
    image.alt = `Reference crop for ${candidate.whaleId}`;
    image.loading = "lazy";
    image.onerror = () => image.remove();
    references.append(image);
  }
  return references;
}

function renderResults(
  detections: EmbeddedDetection[],
  rankings: { matches: WhaleMatch[]; error: string | null }[],
): void {
  results.replaceChildren();
  if (detections.length === 0) {
    results.textContent = "The detector found no parts in this image.";
    return;
  }

  detections.forEach((detection, index) => {
    const card = document.createElement("article");
    card.className = "card";
    detection.cropCanvas.classList.add("crop");

    const details = document.createElement("div");
    details.className = "meta";
    const title = document.createElement("h3");
    title.textContent = `${PART_NAMES[detection.partLabel]} · detector ${(detection.score * 100).toFixed(0)}%`;
    details.append(title);

    const ranking = rankings[index];
    if (ranking.error) {
      const message = document.createElement("p");
      message.className = "match error";
      message.textContent = `Could not calculate the ranking: ${ranking.error}`;
      details.append(message);
    } else if (ranking.matches.length === 0) {
      const message = document.createElement("p");
      message.className = "match";
      message.textContent = "There are no candidates for this part in the gallery.";
      details.append(message);
    } else {
      const heading = document.createElement("p");
      heading.className = "match";
      heading.textContent = "Top five same-part candidates · raw cosine, not probability";
      details.append(heading);

      const list = document.createElement("ol");
      list.className = "candidate-list";
      for (const candidate of ranking.matches) {
        const row = document.createElement("li");
        const label = document.createElement("strong");
        label.textContent = `${candidate.whaleId} · ${candidate.rawCosineSimilarity.toFixed(3)}`;
        row.append(label, renderReferences(candidate));
        list.append(row);
      }
      details.append(list);
    }

    card.append(detection.cropCanvas, details);
    results.append(card);
  });
}

fileInput.addEventListener("change", async () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  try {
    currentImage = await fileToImage(file);
    drawImage(currentImage);
    results.replaceChildren();
    runButton.disabled = false;
    setStatus("Image ready. Run the part-based ranking.");
  } catch (error) {
    currentImage = null;
    runButton.disabled = true;
    setStatus(`Could not open the image: ${(error as Error).message}`);
  }
});

runButton.addEventListener("click", async () => {
  if (!currentImage) return;
  runButton.disabled = true;
  try {
    const detections = await runPipeline(currentImage, setStatus);
    drawImage(currentImage, detections);
    setStatus("Querying the local gallery by part…");
    const rankings = await Promise.all(
      detections.map(async (detection) => {
        try {
          const matches = await identify(detection.embedding, {
            part: detection.partLabel,
            embedderRevision: detection.embedderRevision,
            galleryRevision: detection.galleryRevision,
          });
          return { matches, error: null };
        } catch (error) {
          return { matches: [], error: (error as Error).message };
        }
      }),
    );
    renderResults(detections, rankings);
    setStatus(`Done: ${detections.length} part(s), up to five same-part candidates each.`);
  } catch (error) {
    console.error(error);
    setStatus(`Error: ${(error as Error).message}`);
  } finally {
    runButton.disabled = !currentImage;
  }
});
