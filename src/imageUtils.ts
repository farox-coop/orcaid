/** Load a File into an HTMLImageElement once it has fully decoded. */
export async function fileToImage(file: File): Promise<HTMLImageElement> {
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  } finally {
    // The bitmap is now owned by the element; the object URL can be released.
    URL.revokeObjectURL(url);
  }
}

/** Draw any image source onto a fresh canvas of the requested size. */
export function drawToCanvas(
  src: CanvasImageSource,
  width: number,
  height: number,
  sx = 0,
  sy = 0,
  sw?: number,
  sh?: number,
): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  if (sw != null && sh != null) {
    ctx.drawImage(src, sx, sy, sw, sh, 0, 0, width, height);
  } else {
    ctx.drawImage(src, 0, 0, width, height);
  }
  return canvas;
}

/**
 * Step 3 of the pipeline: crop a region out of the source image, in memory.
 * The crop is returned as its own canvas so it can be fed to the embedder and
 * also shown in the UI.
 */
export function cropRegion(
  img: HTMLImageElement,
  x: number,
  y: number,
  w: number,
  h: number,
): HTMLCanvasElement {
  // Clamp to image bounds so a box that spills over the edge still works.
  const cx = Math.max(0, Math.round(x));
  const cy = Math.max(0, Math.round(y));
  // Never let the crop collapse to 0 (or negative) — drawImage rejects a
  // 0-sized canvas. Keep at least 1px inside the image bounds.
  const cw = Math.max(1, Math.min(img.naturalWidth - cx, Math.round(w)));
  const ch = Math.max(1, Math.min(img.naturalHeight - cy, Math.round(h)));
  return drawToCanvas(img, cw, ch, cx, cy, cw, ch);
}

/**
 * Convert a canvas to a planar Float32 CHW tensor, resizing to `size` and
 * applying per-channel mean/std normalization (ImageNet stats by default).
 * Returns data laid out as [R...][G...][B...].
 */
export function canvasToCHW(
  source: CanvasImageSource,
  size: number,
  mean: [number, number, number] = [0.485, 0.456, 0.406],
  std: [number, number, number] = [0.229, 0.224, 0.225],
): Float32Array {
  const resized = drawToCanvas(source, size, size);
  const { data } = resized.getContext("2d")!.getImageData(0, 0, size, size);
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    out[i] = (r - mean[0]) / std[0];
    out[plane + i] = (g - mean[1]) / std[1];
    out[2 * plane + i] = (b - mean[2]) / std[2];
  }
  return out;
}
