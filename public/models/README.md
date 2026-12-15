# PoC models and gallery

The small manifests are versioned. Model files, the SQLite catalogue, and
reference crops are not. Download `poc-assets-v1` from the [OrcaID Google Drive
folder](https://drive.google.com/drive/u/0/folders/1nA9mOCP0M21YaKnLab1rcsiIJSjSnPf5) and follow the [local setup instructions](../../README.md#download-poc-assets).

| Local file | Purpose | Contract |
| --- | --- | --- |
| `yolov8s-orca.onnx` | Detect body parts | Input `[1,3,640,640]`; output `[1,7,8400]` |
| `efficientnet-b0-embed-poc-letterbox-20261215.onnx` | Embed each crop | Input `[1,3,224,224]`; output `[1,1280]`, normalized in the browser |
| `../../datasets/orca_identity/orcaid-pilot-catalogue-v2.sqlite` | Gallery embeddings | 30 references, filtered by part and revision |
| `gallery-crops/<sha256>.png` | Candidate reference crops | 30 PNGs named by their content SHA-256 |

The ONNX files are checked against the hashes in `model-manifest.json`. The API
checks that the catalogue revision and counts match
`orcaid-identity-gallery-poc-v1.json`.

The detector class order matches `training/data.yaml`:

1. `aleta-dorsal` — dorsal fin
2. `mancha-de-silla` — saddle patch
3. `mancha-ocular` — eye patch

The embedder uses `letterbox-meanpad-v1`: it preserves crop proportions, pads
with the ImageNet mean color, then applies ImageNet normalization. The
catalogue calculates a normalized prototype per individual and compares each
query only with prototypes for the same part. The PoC shows raw cosine scores
without an acceptance threshold or automatic identity confirmation.
