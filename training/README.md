# Training the OrcaID models

This folder contains two independent training workflows. The detector finds
visible orca parts in full photos. The embedder learns an identity vector from
part crops grouped by individual. They meet when the detector crops are used
to prepare the embedder's training data.

Run the commands in this guide from the `training/` directory unless a step
says otherwise. Install Python dependencies there first:

```bash
pip install -r requirements.txt
```

The web app expects both ONNX files in `public/models/`. See
[`../public/models/README.md`](../public/models/README.md) for their runtime
contracts and export command.

## Train the detector

The YOLOv8 detector learns boxes for three visible parts. Create a YOLOv8
dataset at the repository root with this layout:

```text
datasets/orca/
  train/images/*.jpg
  train/labels/*.txt
  valid/images/*.jpg
  valid/labels/*.txt
```

The dataset descriptor is [`data.yaml`](data.yaml); its `path` is
`../datasets/orca`. Every label row is a class ID and normalized box in the
form `<class_id> <cx> <cy> <w> <h>`. Class IDs must keep this exact order to
match `CLASS_LABELS` in [`../src/main.ts`](../src/main.ts):

1. `aleta-dorsal`
2. `mancha-de-silla`
3. `mancha-ocular`

Use a fit/letterbox resize that preserves the image aspect ratio; the browser
uses letterboxing at inference in `src/yolo.ts`.

Train from this directory:

```bash
python train_yolo.py
```

The script starts from the COCO-pretrained `yolov8s.pt` weights (downloaded by
Ultralytics if they are not cached), trains for up to 100 epochs at 640px, and
writes run artifacts under `training/runs/`. The run name is based on the
descriptor's parent folder: the default `training/data.yaml` creates
`training/runs/yolov8s-training/weights/best.pt`; a descriptor at
`datasets/orca/data.yaml` creates `training/runs/yolov8s-orca/weights/best.pt`.
Ultralytics adds a suffix if a run directory already exists. To use that
dataset descriptor, pass its path and make sure its `path:` points to the
dataset root:

```bash
python train_yolo.py ../datasets/orca/data.yaml
```

## Train the embedder

The embedder needs full photos already grouped by individual under the
repository root, with enough examples of each known whale to form useful
identity groups:

```text
datasets/orca_photos/
  T046/*.jpg
  J027/*.jpg
```

First train the detector above. `make_crops.py` uses the fixed checkpoint
`training/runs/yolov8s-orca/weights/best.pt` and writes detected crops to
`datasets/orca_ids/`, preserving the individual folders. The default detector
descriptor creates a `yolov8s-training` run, so the crop script will not find
that checkpoint automatically. Use a descriptor under `datasets/orca/` to
create the expected `yolov8s-orca` run, or update the `WEIGHTS` path in
`make_crops.py` to the checkpoint you trained:

```bash
python make_crops.py
```

Then train the embedder on those crops. It uses ImageNet-pretrained
EfficientNet-B0 weights (downloaded by `timm` if they are not cached), with an
ArcFace training head:

```bash
python train_embedder.py
```

The training script reads `../datasets/orca_ids/` and saves only the backbone
weights to `training/efficientnet-b0-embed.pt`, replacing that checkpoint if
it already exists. During inference it outputs a 1280-dimensional pooled
feature vector. It drops incomplete batches at its batch size of 32, so the
crop set needs at least 32 images. This workflow needs identity labels; the
detector dataset in `datasets/orca/` has part boxes but no individual IDs.
Training does not measure generalization; see the
[`../docs/readiness-web-identificacion-orcas.md`](../docs/readiness-web-identificacion-orcas.md)
evaluation notes.

## Export the models

After training both models, run this from `training/`:

```bash
python export_onnx.py
```

The exporter selects the newest `runs/**/best.pt` detector checkpoint by
modification time. To choose a specific detector checkpoint, pass it as the
first argument, for example:

```bash
python export_onnx.py runs/yolov8s-orca/weights/best.pt
```

The embedder checkpoint path is fixed at
`training/efficientnet-b0-embed.pt`. Export writes or replaces
`public/models/yolov8s-orca.onnx` and
`public/models/efficientnet-b0-embed.onnx`. The detector's class names and
order must match `data.yaml` and `CLASS_LABELS` in `src/main.ts`.

## Local demos and smoke data

These workflows are separate from training and do not measure model quality.

### Try the browser pipeline with dummy models

From `training/`, generate the fixed-output ONNX files:

```bash
python make_dummy_models.py
```

This writes or replaces both ONNX files in `public/models/`. The models ignore
the image content; they only exercise the upload, detection, crop, and
embedding plumbing. The synthetic detector has four output classes while the
app currently labels three, so one dummy box appears as `class 3`. These files
are not trained models and say nothing about detection or identification
quality. After generation, run `npm run dev` from the repository root.

### Try the local catalogue with random vectors

Run these commands from the repository root, using a separate terminal for
the server:

```bash
npm run seed -- --demo
npm run server
```

The seed command inserts random normalized vectors for four sample IDs, three
crops per ID, into `orca.db`. The server uses that same database by default.
This changes the local catalogue; set `DB_PATH` to a separate file for an
isolated demo. These vectors are synthetic and do not represent real orcas or
model output.

### Optional Happywhale retrieval fixture

From the repository root, this command downloads 20 photos and writes a
manifest under `datasets/happywhale-orca-smoke/`:

```bash
node scripts/download-happywhale-orca-smoke.mjs
```

The downloader prepares local files only; the app does not automatically
ingest the manifest or create a gallery from them. The photos come from the
source training split and are not a benchmark or training recommendation. The
source declares no license: do not publish or redistribute these photos, or
use them for training or a public demo, until the rights are confirmed.
See [`../docs/readiness-web-identificacion-orcas.md`](../docs/readiness-web-identificacion-orcas.md)
for the data-readiness context.
