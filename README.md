# OrcaID

OrcaID is a browser app that detects visible orca parts and creates an
embedding for each crop using ONNX models. The uploaded photo is processed in
the browser and is not sent to the catalogue API or another service. If you
choose **Registrar**, the optional catalogue API receives the crop's embedding,
whale ID, and part label. **Identificar** sends the embedding. Neither action
sends the photo.

## Run the app

From the repository root, install the web dependencies and start Vite:

```bash
npm install
npm run dev
```

Actual inference requires `yolov8s-orca.onnx` and
`efficientnet-b0-embed.onnx` in `public/models/`. See the
[model artifact reference](public/models/README.md) for the file contracts and
the [training guide](training/README.md) for preparing and exporting them.

## Choose a workflow

- [Train the detector, train the embedder, or export both models](training/README.md).
- [Review model inputs, outputs, and export commands](public/models/README.md).

## Try local demos

These commands create synthetic artifacts for plumbing checks. They do not
train or evaluate an orca model.

### Browser pipeline with dummy ONNX files

Run from `training/`, then start the app from the repository root:

```bash
cd training
python make_dummy_models.py
cd ..
npm run dev
```

The generator writes or replaces both ONNX files in `public/models/`. It
ignores image content and emits fixed outputs. Its detector has four output
classes while the app configures three, so one sample box uses the fallback
label `class 3`. This path checks pipeline plumbing only; it provides no
evidence of detection or identity quality.

### Catalogue with random vectors

Run from the repository root. Seed the local catalogue, then start its API:

```bash
npm run seed -- --demo
npm run server
```

The seed command adds random normalized vectors for four sample IDs (three
crops each) to `orca.db`; the API uses that file by default. To keep this demo
separate from an existing catalogue, set the same `DB_PATH` for both commands:

```bash
DB_PATH=/tmp/orcaid-demo.db npm run seed -- --demo
DB_PATH=/tmp/orcaid-demo.db npm run server
```
