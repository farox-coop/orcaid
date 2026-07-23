"""
Train the YOLOv8-small orca-part detector.

Prereqs:
  1. Label photos with bounding boxes around orca parts. Tools: Roboflow,
     CVAT, or Label Studio — all can export "YOLOv8 format" directly.
  2. Arrange them as described in data.yaml.

Run:  python train_yolo.py
Then: python export_onnx.py  (to produce yolov8s-orca.onnx)
"""
from ultralytics import YOLO

# Start from COCO-pretrained small weights — transfer learning means you need
# far fewer labeled orca images (a few hundred boxes can already work).
model = YOLO("yolov8s.pt")

model.train(
    data="data.yaml",
    epochs=100,
    imgsz=640,        # must match INPUT_SIZE in src/yolo.ts
    batch=16,
    patience=20,      # early-stop if val stops improving
    project="runs",
    name="yolov8s-orca",
    device="mps",     # use the Apple M3 Pro GPU via Metal. Use "cuda" for NVIDIA GPUs.
)

# Best weights are saved to runs/yolov8s-orca/weights/best.pt
print("Done. Best weights: runs/yolov8s-orca/weights/best.pt")
