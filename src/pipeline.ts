import { detectOrcaParts } from "./yolo.ts";
import { embedCrop } from "./embedder.ts";
import { cropRegion } from "./imageUtils.ts";
import type { EmbeddedDetection } from "./types.ts";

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
  scoreThreshold?: number,
): Promise<EmbeddedDetection[]> {
  onProgress?.("Detectando partes de la orca (YOLOv8)…");
  const detections = await detectOrcaParts(img, { scoreThreshold });

  const results: EmbeddedDetection[] = [];
  for (let i = 0; i < detections.length; i++) {
    const d = detections[i];
    onProgress?.(`Generando embedding del recorte ${i + 1}/${detections.length} (EfficientNet-B0)…`);
    const cropCanvas = cropRegion(img, d.x, d.y, d.w, d.h);
    const embedding = await embedCrop(cropCanvas);
    results.push({ ...d, embedding, cropCanvas });
  }

  onProgress?.(`Listo — ${results.length} región(es) procesada(s).`);
  return results;
}
