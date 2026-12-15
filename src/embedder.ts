import { loadModel, ort } from "./onnx.ts";
import { canvasToCHW } from "./imageUtils.ts";
import {
  embedderIdentityForPart,
  loadRuntimeManifest,
  type PartLabel,
} from "./modelManifest.ts";
const INPUT_SIZE = 224;

/** L2-normalize a vector in place and return it (cosine similarity ready). */
function l2normalize(v: Float32Array): Float32Array {
  let norm = 0;
  for (const x of v) norm += x * x;
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= norm;
  return v;
}

/**
 * Step 4 of the pipeline: feed a cropped region into EfficientNet-B0 and return
 * its L2-normalized embedding (the model is exported with the classifier head
 * removed, so the output is the 1280-d pooled feature vector).
 */
export async function embedCrop(
  crop: HTMLCanvasElement,
  part: PartLabel,
): Promise<{ embedding: Float32Array; modelRevision: string }> {
  const manifest = await loadRuntimeManifest();
  const session = await loadModel(manifest.embedder.model);
  const chw = canvasToCHW(crop, INPUT_SIZE);

  const input = new ort.Tensor("float32", chw, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const feeds = { [session.inputNames[0]]: input };
  const output = (await session.run(feeds))[session.outputNames[0]];

  if (output.dims.length !== 2 || output.dims[0] !== 1 || output.dims[1] !== 1280) {
    throw new Error("Embedder output does not match the selected 1280-d contract.");
  }
  return {
    embedding: l2normalize(output.data as Float32Array),
    modelRevision: embedderIdentityForPart(manifest, part),
  };
}
