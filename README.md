# OrcaID · Part-based ranking PoC

OrcaID detects visible orca parts in the browser, creates an embedding for each
crop, and displays the five closest individuals for that same part. Scores are
raw cosine similarities for human review; they are not probabilities or
identity decisions.

## Download PoC assets

The models, catalogue, and reference crops are kept out of version control.
Open the [OrcaID Google Drive folder](https://drive.google.com/drive/u/0/folders/1nA9mOCP0M21YaKnLab1rcsiIJSjSnPf5), download the `poc-assets-v1` subfolder, and extract its ZIP to:

```text
$HOME/Downloads/poc-assets-v1
```

The extracted folder should contain:

```text
poc-assets-v1/
├── yolov8s-orca.onnx
├── efficientnet-b0-embed-poc-letterbox-20261215.onnx
├── orcaid-pilot-catalogue-v2.sqlite
└── gallery-crops/
    └── <sha256>.png  (30 crops)
```

From the repository root, copy the files to their local, Git-ignored runtime
paths:

```bash
ASSETS_DIR="$HOME/Downloads/poc-assets-v1"
mkdir -p public/models/gallery-crops datasets/orca_identity
cp -n "$ASSETS_DIR/yolov8s-orca.onnx" public/models/
cp -n "$ASSETS_DIR/efficientnet-b0-embed-poc-letterbox-20261215.onnx" public/models/
cp -n "$ASSETS_DIR/orcaid-pilot-catalogue-v2.sqlite" datasets/orca_identity/
cp -n "$ASSETS_DIR"/gallery-crops/*.png public/models/gallery-crops/
```

`cp -n` keeps any files that already exist. The 30 PNG filenames must be their
SHA-256 hashes because the UI uses them to load reference crops.

## Run locally

Install dependencies once:

```bash
npm install
```

Start the API in one terminal:

```bash
npm run server
```

Start the web app in another terminal:

```bash
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173`, choose a photo, and click **Detect and search**.

## Data and privacy

The selected photo is processed in the browser. The local API receives only
embeddings, the detected part, and model/gallery revision metadata. Candidate
reference crops are loaded locally from `public/models/gallery-crops/`.

The PoC gallery has 11 dorsal-fin, 10 saddle-patch, and 9 eye-patch references.
Results are exploratory; this sample is too small to calibrate a reliable
match decision.

See the [model and gallery contracts](public/models/README.md).
