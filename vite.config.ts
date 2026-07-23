import { defineConfig } from "vite";

// onnxruntime-web ships prebuilt .wasm binaries that must NOT be processed by
// Vite's dependency optimizer, otherwise the runtime can't locate them.
export default defineConfig({
  optimizeDeps: {
    // ORT ships prebuilt wasm; don't let the dep optimizer mangle it.
    exclude: ["onnxruntime-web"],
  },
});
