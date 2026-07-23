# Models

Drop two ONNX files here. They are loaded by the browser at runtime.

| File | Stage | Input | Output |
| --- | --- | --- | --- |
| `yolov8s-orca.onnx` | Detect orca parts | `[1,3,640,640]` RGB 0–1 | `[1, 4+numClasses, 8400]` |
| `efficientnet-b0-embed.onnx` | Identification embedding | `[1,3,224,224]` ImageNet-normalized | `[1, 1280]` pooled feature vector |

## Export YOLOv8-small (Ultralytics)

```python
from ultralytics import YOLO
model = YOLO("yolov8s-orca.pt")      # your fine-tuned weights
model.export(format="onnx", imgsz=640, opset=12, simplify=True)
# → rename the result to yolov8s-orca.onnx
```

## Export EfficientNet-B0 *without the classifier head*

We want the 1280-d embedding, not 1000 class logits, so replace the head with
identity before export:

```python
import torch, timm
m = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)  # num_classes=0 → pooled features
m.eval()
dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    m, dummy, "efficientnet-b0-embed.onnx",
    input_names=["input"], output_names=["embedding"],
    opset_version=12, dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
)
```

Fine-tune on your orca catalogue (e.g. with an ArcFace / triplet head) for
embeddings that actually cluster by individual whale.
