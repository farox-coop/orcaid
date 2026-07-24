# Training the OrcaID models

You train two models in Python, then export each to `.onnx` for the browser.

---

## Step by step — from raw photos to working models

### Step 1 — Install Python dependencies

```bash
cd training
pip install -r requirements.txt
```

---

### Step 2 — Label bounding boxes (for the detector)

You need to draw boxes around orca parts in each photo. Use **Roboflow** — it's the easiest option and exports directly in YOLOv8 format.

1. Create a free account at roboflow.com
2. Create a new project → **Object Detection**
3. Upload all your orca photos
4. Draw boxes and assign one of these 3 classes to each (same order as
   `data.yaml` and `CLASS_LABELS` in `src/main.ts`):
   - `aleta-dorsal` (dorsal fin — the tall fin on the back)
   - `mancha-de-silla` (saddle patch — grey area behind the dorsal fin)
   - `mancha-ocular` (eye patch — white oval near the eye)
5. **Preprocessing → resize: use "Fit (white edges) / letterbox", not
   "Stretch to".** The app resizes with letterbox at inference
   (`src/yolo.ts`), so training must match — see note below.
6. Export → **YOLOv8 format** → download the zip

> You don't need to label every part in every photo. Label what's clearly visible. ~200–300 boxes total is enough to start.

---

### Step 3 — Arrange the labeled data

Unzip Roboflow's export. It already has the right layout — just move it:

```bash
mv /path/to/roboflow-export ../datasets/orca
```

It should look like:
```
datasets/orca/
  images/train/*.jpg
  images/val/*.jpg
  labels/train/*.txt
  labels/val/*.txt
```

---

### Step 4 — Train the detector

```bash
python train_yolo.py
```

Takes ~30 min on a GPU, a few hours on CPU. When done, best weights are at:
```
training/runs/yolov8s-orca/weights/best.pt
```

#### Using a different dataset per training run

`train_yolo.py` uses `training/data.yaml` by default, but you can pass any
other dataset descriptor as an argument. Each dataset keeps its own `data.yaml`
(YAML has no `include`/`import`, so there's no cross-file sharing — copy the
`names:` block into each one).

```bash
python train_yolo.py                        # default: training/data.yaml
python train_yolo.py ../datasets/orca/data.yaml   # a specific dataset's yaml
```

The run is named after the yaml's parent folder, so results don't clobber each
other — e.g. `../datasets/orca/data.yaml` → `training/runs/yolov8s-orca/`.

> Ultralytics resolves a yaml's `path:` relative to its own location (or your
> `datasets_dir` setting), not relative to `training/`. If you keep the yaml
> inside the dataset folder, set `path: .` in it.

---

### Step 5 — Organize photos by individual (for the embedder)

Create one folder per individual you can identify, and put their photos in it:

```
datasets/orca_photos/
  T046/   photo1.jpg  photo2.jpg ...
  J027/   photo1.jpg ...
  K025/   ...
```

The folder name becomes the whale ID shown in the app. You need **at least 3–5 photos per individual**, and **at least 5–10 different individuals** to train a useful embedder.

---

### Step 6 — Auto-crop parts using the detector you just trained

```bash
python make_crops.py
```

This runs your YOLOv8 model over every photo in `datasets/orca_photos/` and saves the detected crops into `datasets/orca_ids/`, preserving the per-whale folder structure.

---

### Step 7 — Train the embedder

```bash
python train_embedder.py
```

Takes ~20 min on GPU. Saves `training/efficientnet-b0-embed.pt` when done.

---

### Step 8 — Export both models to ONNX

```bash
python export_onnx.py
```

Writes both files directly into `public/models/`:
```
public/models/yolov8s-orca.onnx
public/models/efficientnet-b0-embed.onnx
```

---

### Step 9 — Run the app

```bash
cd ..
npm run dev
```

Upload a photo → detects real parts → generates real embeddings.

---

### Step 10 — Build your catalogue

Start the catalogue API, then use the **Registrar** button in the app to enroll each known individual:

```bash
npm run server
```

From then on, new photos will return the closest known individual via **Identificar**.

---

## Practical tips

| Situation | What to do |
|---|---|
| Training is slow / crashes | Reduce `batch=16` to `batch=8` in `train_yolo.py` |
| Only have CPU | Add `device="cpu"` to `model.train(...)` in `train_yolo.py` |
| Very few photos per whale | Focus on dorsal fin only — it's the most distinctive part |
| Want to use Google Colab (free GPU) | Upload the `training/` folder, run the scripts there, download the `.pt` files |
| Detector finds wrong things | Lower `scoreThreshold` in `src/yolo.ts` (currently 0.25) |

---

## Don't have data yet?

The exact same problem is the Kaggle **"Happywhale — Whale and Dolphin
Identification"** competition — its dataset and public notebooks are a great
starting point for both the detector and the embedder. You can also bootstrap
the detector from a generic "marine animal" dataset and fine-tune.
