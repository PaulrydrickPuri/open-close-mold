#!/usr/bin/env python3
"""Break down hallucinations by predicted class and 'near-miss' IoU.

A 'near-miss' = pred had best-IoU 0.3-0.5 with a GT of SAME class but failed
the 0.5 match threshold. That's a localization problem, not a class problem.
"""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL_PATH = Path("./model_v2/model_v2.pt")
VAL_IMG_DIR = Path("/tmp/yolo_dataset/val/images")
VAL_LBL_DIR = Path("/tmp/yolo_dataset/val/labels")
CLASS_NAMES = {0: "open_mold", 1: "close_mold", 2: "person"}


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    a_area = (ax2 - ax1) * (ay2 - ay1)
    b_area = (bx2 - bx1) * (by2 - by1)
    return inter / (a_area + b_area - inter) if (a_area + b_area - inter) > 0 else 0.0


def load_gt(p, w, h):
    if not p.exists(): return []
    out = []
    for line in p.read_text().strip().splitlines():
        if not line.strip(): continue
        c, cx, cy, bw, bh = line.split()
        c, cx, cy, bw, bh = int(c), float(cx)*w, float(cy)*h, float(bw)*w, float(bh)*h
        out.append({"cls": c, "xyxy": (cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2)})
    return out


model = YOLO(str(MODEL_PATH))
images = sorted(p for p in VAL_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".png"})

halluc_by_class = Counter()
near_miss_same_class = Counter()  # halluc with 0.3<=IoU<0.5 to SAME-class gt
duplicate_boxes = Counter()  # halluc with 0.5+ IoU to another PRED of same class
gt_total = Counter()
missed_by_class = Counter()

for img_path in images:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    gt = load_gt(VAL_LBL_DIR / (img_path.stem + ".txt"), w, h)
    for g in gt:
        gt_total[g["cls"]] += 1

    res = model.predict(str(img_path), conf=0.25, verbose=False)[0]
    preds = [{"cls": int(c), "xyxy": tuple(b), "conf": float(cf)}
             for b, c, cf in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist())]

    gt_matched = [False] * len(gt)
    matched_pred = [False] * len(preds)
    for pi, p in enumerate(preds):
        best, gi_best = 0.0, -1
        for gi, g in enumerate(gt):
            if gt_matched[gi]: continue
            v = iou(p["xyxy"], g["xyxy"])
            if v > best:
                best, gi_best = v, gi
        if best >= 0.5:
            gt_matched[gi_best] = True
            matched_pred[pi] = True

    for pi, p in enumerate(preds):
        if matched_pred[pi]: continue
        halluc_by_class[p["cls"]] += 1
        # Check if there's a same-class GT nearby (near-miss localization)
        for g in gt:
            if g["cls"] == p["cls"] and iou(p["xyxy"], g["xyxy"]) >= 0.3:
                near_miss_same_class[p["cls"]] += 1
                break
        # Check if there's another pred of same class with high overlap (duplicate)
        for pj, q in enumerate(preds):
            if pj == pi or q["cls"] != p["cls"]: continue
            if iou(p["xyxy"], q["xyxy"]) >= 0.5:
                duplicate_boxes[p["cls"]] += 1
                break

    for gi, m in enumerate(gt_matched):
        if not m:
            missed_by_class[gt[gi]["cls"]] += 1

print(json.dumps({
    "gt_instances_per_class": {CLASS_NAMES[k]: v for k, v in gt_total.items()},
    "missed_per_class": {CLASS_NAMES[k]: v for k, v in missed_by_class.items()},
    "halluc_per_class": {CLASS_NAMES[k]: v for k, v in halluc_by_class.items()},
    "halluc_that_were_near_miss_same_class_localization": {CLASS_NAMES[k]: v for k, v in near_miss_same_class.items()},
    "halluc_that_were_duplicates_of_another_pred": {CLASS_NAMES[k]: v for k, v in duplicate_boxes.items()},
}, indent=2))
