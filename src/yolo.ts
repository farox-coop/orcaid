import { loadModel, ort } from "./onnx.ts";
import type { Detection } from "./types.ts";
import { loadRuntimeManifest, type PartLabel } from "./modelManifest.ts";


/**
 * Letterbox-resize an image to a square `size`, preserving aspect ratio and
 * padding with grey. Returns the planar RGB tensor plus the transform needed
 * to map boxes back to the original image.
 */
function letterbox(img: HTMLImageElement, size: number) {
  const scale = Math.min(size / img.naturalWidth, size / img.naturalHeight);
  const newW = Math.round(img.naturalWidth * scale);
  const newH = Math.round(img.naturalHeight * scale);
  const padX = (size - newW) / 2;
  const padY = (size - newH) / 2;

  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "rgb(114,114,114)";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(img, padX, padY, newW, newH);

  const { data } = ctx.getImageData(0, 0, size, size);
  const plane = size * size;
  const tensor = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    // YOLOv8 expects RGB scaled to [0, 1], no mean/std.
    tensor[i] = data[i * 4] / 255;
    tensor[plane + i] = data[i * 4 + 1] / 255;
    tensor[2 * plane + i] = data[i * 4 + 2] / 255;
  }
  return { tensor, scale, padX, padY };
}

/** Intersection-over-union of two [x, y, w, h] boxes. */
function iou(a: Detection, b: Detection): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

/** Greedy non-maximum suppression, highest score first. */
function nms(dets: Detection[], iouThreshold: number): Detection[] {
  const sorted = [...dets].sort((a, b) => b.score - a.score);
  const kept: Detection[] = [];
  for (const d of sorted) {
    if (
      kept.every(
        (k) => k.classId !== d.classId || iou(d, k) < iouThreshold,
      )
    ) {
      kept.push(d);
    }
  }
  return kept;
}

/**
 * Step 2 of the pipeline: run the selected YOLO model and return orca-part boxes
 * in the original image's pixel coordinates.
 */
export async function detectOrcaParts(
  img: HTMLImageElement,
  { scoreThreshold }: { scoreThreshold?: number } = {},
): Promise<Detection[]> {
  const manifest = await loadRuntimeManifest();
  const detector = manifest.detector;
  const inputSize = detector.inputSize;
  const session = await loadModel(detector.model);
  const { tensor, scale, padX, padY } = letterbox(img, inputSize);

  const input = new ort.Tensor("float32", tensor, [1, 3, inputSize, inputSize]);
  const feeds = { [session.inputNames[0]]: input };
  const output = (await session.run(feeds))[session.outputNames[0]];

  // YOLOv8 detect head output: [1, 4 + numClasses, numAnchors].
  if (output.dims.length !== 3 || output.dims[0] !== 1) {
    throw new Error("Detector output must have shape [1, channels, anchors].");
  }
  const [, channels, anchors] = output.dims as [number, number, number];
  if (channels !== 4 + detector.classLabels.length || anchors < 1) {
    throw new Error("Detector output does not match the selected class manifest.");
  }
  const data = output.data as Float32Array;
  const numClasses = channels - 4;

  const candidates: Detection[] = [];
  // Column-major over anchors: value(channel, anchor) = data[channel*anchors + anchor].
  for (let a = 0; a < anchors; a++) {
    let bestClass = 0;
    let bestScore = 0;
    for (let c = 0; c < numClasses; c++) {
      const s = data[(4 + c) * anchors + a];
      if (s > bestScore) {
        bestScore = s;
        bestClass = c;
      }
    }
    const partLabel = detector.classLabels[bestClass] as PartLabel;
    const partThreshold = scoreThreshold ?? detector.scoreThresholdByPart[partLabel];
    if (bestScore < partThreshold) continue;

    const cx = data[a];
    const cy = data[anchors + a];
    const w = data[2 * anchors + a];
    const h = data[3 * anchors + a];

    // Undo letterbox: subtract padding, divide by scale → original pixels.
    const x0 = (cx - w / 2 - padX) / scale;
    const y0 = (cy - h / 2 - padY) / scale;
    const x1 = (cx + w / 2 - padX) / scale;
    const y1 = (cy + h / 2 - padY) / scale;

    // Clamp the box to the image so a spill-over or off-image prediction can't
    // become a zero/negative-area crop later. Drop it if nothing is left.
    const clampedX = Math.max(0, Math.min(x0, img.naturalWidth));
    const clampedY = Math.max(0, Math.min(y0, img.naturalHeight));
    const clampedW = Math.min(x1, img.naturalWidth) - clampedX;
    const clampedH = Math.min(y1, img.naturalHeight) - clampedY;
    if (clampedW < 1 || clampedH < 1) continue;

    candidates.push({
      x: clampedX,
      y: clampedY,
      w: clampedW,
      h: clampedH,
      classId: bestClass,
      score: bestScore,
    });
  }

  return nms(candidates, detector.nmsIouThreshold);
}
