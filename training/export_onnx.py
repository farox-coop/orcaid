"""
Export both trained models to the .onnx files the web app loads.

Run:  python export_onnx.py
Copies the results into ../public/models/.
"""
import shutil
import sys
from pathlib import Path
import torch
import timm
from ultralytics import YOLO

MODELS_DIR = Path("../public/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def latest_best_pt() -> Path:
    """Newest best.pt under runs/ (by mtime), or the path given as argv[1].

    Ultralytics auto-increments run names (yolov8s-orca, yolov8s-orca-2, …),
    so hardcoding one path silently exports a stale model. Always grab the
    most recent unless a checkpoint is passed explicitly.
    """
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    candidates = sorted(
        Path("runs").rglob("best.pt"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    if not candidates:
        raise FileNotFoundError("No runs/**/best.pt found — train first.")
    return candidates[0]


def export_yolo():
    weights = latest_best_pt()
    print(f"Exporting YOLO from: {weights}")
    model = YOLO(str(weights))

    # Sanity check: these class names must match CLASS_LABELS in src/main.ts
    # (same count and order). A mismatch here is what ships invalid crops.
    names = list(model.names.values())
    print(f"  classes ({len(names)}): {names}")
    print(f"  -> ONNX detect head will be [1, {4 + len(names)}, 8400]")

    # opset 12 + simplify keeps it onnxruntime-web friendly.
    path = model.export(format="onnx", imgsz=640, opset=12, simplify=True)
    dst = MODELS_DIR / "yolov8s-orca.onnx"
    shutil.copy(path, dst)
    print(f"-> {dst}")


def export_embedder():
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
    model.load_state_dict(torch.load("efficientnet-b0-embed.pt", map_location="cpu"))
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)
    dst = MODELS_DIR / "efficientnet-b0-embed.onnx"
    torch.onnx.export(
        model, dummy, str(dst),
        input_names=["input"], output_names=["embedding"],
        opset_version=12,
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
    )
    print(f"-> {dst}")


if __name__ == "__main__":
    export_yolo()
    export_embedder()
    print("Both models exported into public/models/. Run `npm run dev`.")
