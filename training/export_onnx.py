"""
Export both trained models to the .onnx files the web app loads.

Run:  python export_onnx.py
Copies the results into ../public/models/.
"""
import shutil
from pathlib import Path
import torch
import timm
from ultralytics import YOLO

MODELS_DIR = Path("../public/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def export_yolo():
    model = YOLO("runs/detect/runs/yolov8s-orca/weights/best.pt")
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
