import { detectOrcaParts } from "./yolo.ts";
import { embedCrop } from "./embedder.ts";
import { cropRegion } from "./imageUtils.ts";
import type { EmbeddedDetection } from "./types.ts";
import { loadRuntimeManifest, type PartLabel } from "./modelManifest.ts";

/**
 * The full OrcaID pipeline:
 *   1. (caller) upload → HTMLImageElement
 *   2. YOLOv8 → orca-part boxes
 *   3. crop each box in memory
 *   4. EfficientNet-B0 → embedding per crop
 */
export async function runPipeline(
  img: HTMLImageElement,
  onProgress?: (msg: string) => void,
): Promise<EmbeddedDetection[]> {
  const manifest = await loadRuntimeManifest();
  onProgress?.("Detecting orca parts (YOLOv8)…");
  const detections = await detectOrcaParts(img);

  const results: EmbeddedDetection[] = [];
  for (let i = 0; i < detections.length; i++) {
    const d = detections[i];
    const partLabel = manifest.detector.classLabels[d.classId] as PartLabel | undefined;
    if (!partLabel) continue;
    onProgress?.(`Embedding crop ${i + 1}/${detections.length} (EfficientNet-B0)…`);
    const cropCanvas = cropRegion(img, d.x, d.y, d.w, d.h);
    const embedded = await embedCrop(cropCanvas, partLabel);
    results.push({
      ...d,
      partLabel,
      embedderRevision: embedded.modelRevision,
      galleryRevision: manifest.galleryRevision,
      embedding: embedded.embedding,
      cropCanvas,
    });
  }

  onProgress?.(`Done — processed ${results.length} region(s).`);
  return results;
}
