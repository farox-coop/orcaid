import * as ort from "onnxruntime-web";
// Let Vite resolve the runtime files as real assets (?url). This works in dev
// AND in the production build, and avoids the two traps we hit: cross-origin
// CDN loading (COEP) and importing a module from public/ (Vite can't).
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.jsep.wasm?url";
import mjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.jsep.mjs?url";

// Point ORT at those exact URLs, and run single-threaded so no SharedArrayBuffer
// / worker is needed (keeps us out of cross-origin-isolation requirements).
ort.env.wasm.wasmPaths = { wasm: wasmUrl, mjs: mjsUrl };
ort.env.wasm.numThreads = 1;

/** Lazily create (and cache) an inference session for a model URL. */
const sessions = new Map<string, Promise<ort.InferenceSession>>();

async function fetchModel(url: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Model not found at ${url} (HTTP ${res.status}). Add the .onnx file — see public/models/README.md.`);
  }
  const buf = await res.arrayBuffer();
  // A valid ONNX file is a protobuf; the dev server's SPA fallback returns
  // HTML, which would otherwise crash deep inside the wasm parser. Catch it.
  const head = new Uint8Array(buf.slice(0, 16));
  const looksLikeHtml = head[0] === 0x3c; // '<'
  if (looksLikeHtml || buf.byteLength < 64) {
    throw new Error(`${url} is not a valid ONNX model (got ${buf.byteLength} bytes, likely an HTML 404 page). Add the real .onnx file — see public/models/README.md.`);
  }
  return buf;
}

export function loadModel(url: string): Promise<ort.InferenceSession> {
  let session = sessions.get(url);
  if (!session) {
    session = fetchModel(url).then((buf) =>
      ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      }),
    );
    // Don't cache a rejected load — let the next attempt retry.
    session.catch(() => sessions.delete(url));
    sessions.set(url, session);
  }
  return session;
}

export { ort };
