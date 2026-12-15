/** A detection produced by the YOLOv8 stage, in original-image pixel space. */
import type { PartLabel } from "./modelManifest.ts";

export interface Detection {
  /** Top-left x in original image pixels. */
  x: number;
  /** Top-left y in original image pixels. */
  y: number;
  /** Width in original image pixels. */
  w: number;
  /** Height in original image pixels. */
  h: number;
  /** Class index of the detected orca part (e.g. dorsal fin, saddle patch). */
  classId: number;
  /** Confidence score in [0, 1]. */
  score: number;
}

/** One detection enriched with its EfficientNet-B0 embedding. */
export interface EmbeddedDetection extends Detection {
  partLabel: PartLabel;
  embedderRevision: string;
  galleryRevision: string;
  /** L2-normalized identification embedding (length 1280 for EfficientNet-B0). */
  embedding: Float32Array;
  /** The cropped region, kept for display. */
  cropCanvas: HTMLCanvasElement;
}
