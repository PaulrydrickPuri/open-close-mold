#!/usr/bin/env python3
"""Run ultralytics val with save_json + try tighter NMS to confirm the duplicate-box theory."""
from pathlib import Path
from ultralytics import YOLO

MODEL = "./model_v2/model_v2.pt"
DATA = "/tmp/yolo_dataset/data.yaml"

model = YOLO(MODEL)

print("=== BASELINE (default NMS iou=0.7) ===")
m1 = model.val(data=DATA, save_json=True, project="./model_v2/val_runs", name="baseline", exist_ok=True)
print(f"P={m1.box.mp:.3f}  R={m1.box.mr:.3f}  mAP50={m1.box.map50:.3f}  mAP50-95={m1.box.map:.3f}")
for i, name in m1.names.items():
    print(f"  {name}: P={m1.box.p[i]:.3f} R={m1.box.r[i]:.3f} mAP50={m1.box.ap50[i]:.3f} mAP50-95={m1.box.ap[i]:.3f}")

print("\n=== TIGHTER NMS (iou=0.5) ===")
m2 = model.val(data=DATA, iou=0.5, save_json=True, project="./model_v2/val_runs", name="nms050", exist_ok=True)
print(f"P={m2.box.mp:.3f}  R={m2.box.mr:.3f}  mAP50={m2.box.map50:.3f}  mAP50-95={m2.box.map:.3f}")
for i, name in m2.names.items():
    print(f"  {name}: P={m2.box.p[i]:.3f} R={m2.box.r[i]:.3f} mAP50={m2.box.ap50[i]:.3f} mAP50-95={m2.box.ap[i]:.3f}")

print("\n=== EVEN TIGHTER NMS (iou=0.4) ===")
m3 = model.val(data=DATA, iou=0.4, save_json=True, project="./model_v2/val_runs", name="nms040", exist_ok=True)
print(f"P={m3.box.mp:.3f}  R={m3.box.mr:.3f}  mAP50={m3.box.map50:.3f}  mAP50-95={m3.box.map:.3f}")
for i, name in m3.names.items():
    print(f"  {name}: P={m3.box.p[i]:.3f} R={m3.box.r[i]:.3f} mAP50={m3.box.ap50[i]:.3f} mAP50-95={m3.box.ap[i]:.3f}")
