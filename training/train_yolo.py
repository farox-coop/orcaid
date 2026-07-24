"""
Train the YOLOv8-small orca-part detector.

Prereqs:
  1. Label photos with bounding boxes around orca parts. Tools: Roboflow,
     CVAT, or Label Studio — all can export "YOLOv8 format" directly.
  2. Arrange them as described in data.yaml.

Run:  python train_yolo.py                       # uses data.yaml
      python train_yolo.py datasets/orca/data.yaml  # use a different dataset
Then: python export_onnx.py  (to produce yolov8s-orca.onnx)
"""
import sys
from pathlib import Path

from ultralytics import YOLO

# Pick the dataset descriptor: first CLI arg, or ORCAID_DATA env var, or the
# default data.yaml next to this script. Each dataset keeps its own yaml.
data_yaml = sys.argv[1] if len(sys.argv) > 1 else "data.yaml"
# Name the run after the yaml's parent dir so runs don't clobber each other.
run_name = f"yolov8s-{Path(data_yaml).resolve().parent.name}"

# Start from COCO-pretrained small weights — transfer learning means you need
# far fewer labeled orca images (a few hundred boxes can already work).
model = YOLO("yolov8s.pt")

model.train(
    data=data_yaml,
    epochs=100,
    imgsz=640,        # must match INPUT_SIZE in src/yolo.ts
    batch=16,
    patience=20,      # early-stop if val stops improving
    project="runs",
    name=run_name,
    device="mps",     # use the Apple M3 Pro GPU via Metal. Use "cuda" for NVIDIA GPUs.
)

# Best weights are saved to runs/yolov8s-orca/weights/best.pt
print(f"Done. Best weights: runs/{run_name}/weights/best.pt")
