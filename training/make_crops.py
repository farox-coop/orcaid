"""
Build the embedder's training set from the detector.

The embedder trains on CROPS of orca parts, grouped by individual. Rather than
crop by hand, run your trained YOLOv8 detector over photos you've already sorted
into per-individual folders, and save the detected crops mirroring that layout.

Input:   datasets/orca_photos/whale_T046/*.jpg  (full photos, one folder per whale)
Output:  datasets/orca_ids/whale_T046/*.jpg     (cropped parts, ready for train_embedder.py)

Run:  python make_crops.py
"""
from pathlib import Path
from ultralytics import YOLO

SRC = Path("../datasets/orca_photos")
DST = Path("../datasets/orca_ids")
WEIGHTS = "runs/yolov8s-orca/weights/best.pt"
MIN_CONF = 0.4

model = YOLO(WEIGHTS)

for whale_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):
    out_dir = DST / whale_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for img_path in whale_dir.glob("*.[jp][pn]g"):
        for r in model.predict(str(img_path), conf=MIN_CONF, verbose=False):
            orig = r.orig_img  # HWC BGR numpy array
            for i, box in enumerate(r.boxes.xyxy.cpu().numpy().astype(int)):
                x1, y1, x2, y2 = box
                crop = orig[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                import cv2
                cv2.imwrite(str(out_dir / f"{img_path.stem}_{i}.jpg"), crop)
                n += 1
    print(f"{whale_dir.name}: {n} crops")

print("Done. Now run: python train_embedder.py")
