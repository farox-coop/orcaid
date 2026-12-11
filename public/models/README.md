# Model artifacts

The browser app loads these two ONNX files from `public/models/`:

| File | Stage | Input | Output |
| --- | --- | --- | --- |
| `yolov8s-orca.onnx` | Detect orca parts | `[1,3,640,640]`, RGB floats in `[0,1]`, letterboxed | `[1,7,8400]` for 3 classes: 4 box values plus 3 class scores per anchor |
| `efficientnet-b0-embed.onnx` | Embed each crop | `[1,3,224,224]`, ImageNet-normalized | `[1,1280]` pooled feature vector; the browser L2-normalizes it |

The detector class scores must use the same names and order as `training/data.yaml`
and `CLASS_LABELS` in `src/main.ts`:

1. `aleta-dorsal`
2. `mancha-de-silla`
3. `mancha-ocular`

## Export trained models

Train the detector and embedder first; see the
[training guide](../../training/README.md). From `training/`, run:

```bash
python export_onnx.py
```

By default, the exporter uses the newest `runs/**/best.pt` detector checkpoint
by modification time. To choose a detector checkpoint, pass its path as the
first argument:

```bash
python export_onnx.py runs/yolov8s-orca/weights/best.pt
```

The embedder weights must be at `training/efficientnet-b0-embed.pt`. The
exporter writes both files above into `public/models/`, replacing files with
the same names if they already exist. Check that the detector checkpoint was
trained with the three classes and ordering listed above.

## Dummy files for a plumbing demo

From `training/`, run `python make_dummy_models.py` to write fixed-output
files to `public/models/`. This replaces the same ONNX filenames and ignores
image content. The dummy detector has four classes and outputs
`[1,8,8400]`; the current app has three labels, so the extra dummy class is
shown as `class 3`. The dummy embedder emits a fixed vector. These models are
only for checking the app pipeline and are not evidence of model quality.
