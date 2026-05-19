#!/usr/bin/env python3
"""Audit false positives on the YOLO val set.

For each val image, runs the model, matches predictions to ground-truth boxes
via IoU >= IOU_MATCH, then bucketizes every detection into:
    correct                : pred class == gt class
    misclass_open_as_close : gt=open_mold, pred=close_mold (or vice versa)
    misclass_other         : any other class swap
    hallucination          : pred matched no gt (false positive, nothing there)
    missed                 : gt matched no pred (false negative)

Writes annotated images grouped by error type to OUT_DIR/<error_type>/.
GREEN = correct match, RED = error. Each error PNG shows GT (cyan) and PRED (red)
with class labels.

Usage:
    python fp_audit.py
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL_PATH = Path("./model_v2/model_v2.pt")
VAL_IMG_DIR = Path("/tmp/yolo_dataset/val/images")
VAL_LBL_DIR = Path("/tmp/yolo_dataset/val/labels")
OUT_DIR = Path("./model_v2/fp_audit_out")

CLASS_NAMES = {0: "open_mold", 1: "close_mold", 2: "person"}
CONF_THRESHOLD = 0.25
IOU_MATCH = 0.5


def load_gt(label_path: Path, w: int, h: int) -> list[dict]:
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().strip().splitlines():
        if not line.strip():
            continue
        cls, cx, cy, bw, bh = line.split()
        cls = int(cls)
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        out.append({"cls": cls, "xyxy": (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)})
    return out


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def draw_box(img, xyxy, color, label, thick=2):
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    cv2.putText(img, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def categorize(gt_cls: int | None, pred_cls: int | None) -> str:
    if gt_cls is not None and pred_cls is not None and gt_cls == pred_cls:
        return "correct"
    if gt_cls is None and pred_cls is not None:
        return "hallucination"
    if gt_cls is not None and pred_cls is None:
        return "missed"
    # both not None and different
    if {gt_cls, pred_cls} == {0, 1}:
        return f"misclass_{CLASS_NAMES[gt_cls]}_as_{CLASS_NAMES[pred_cls]}"
    return f"misclass_{CLASS_NAMES[gt_cls]}_as_{CLASS_NAMES[pred_cls]}"


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    model = YOLO(str(MODEL_PATH))
    images = sorted(p for p in VAL_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".png"})
    print(f"Loaded model. Auditing {len(images)} val images.")

    error_counts: Counter[str] = Counter()
    worst_offenders: defaultdict[str, list] = defaultdict(list)

    for img_path in images:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt = load_gt(VAL_LBL_DIR / (img_path.stem + ".txt"), w, h)

        res = model.predict(str(img_path), conf=CONF_THRESHOLD, verbose=False)[0]
        preds = []
        for box, cls, conf in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            preds.append({"cls": int(cls), "xyxy": tuple(box), "conf": float(conf)})

        # Greedy match: for each pred, find best-IoU unmatched gt
        gt_matched = [False] * len(gt)
        pred_results = []
        for pi, p in enumerate(preds):
            best, best_gi = 0.0, -1
            for gi, g in enumerate(gt):
                if gt_matched[gi]:
                    continue
                v = iou(p["xyxy"], g["xyxy"])
                if v > best:
                    best, best_gi = v, gi
            if best >= IOU_MATCH:
                gt_matched[best_gi] = True
                bucket = categorize(gt[best_gi]["cls"], p["cls"])
                pred_results.append({"pred": p, "gt": gt[best_gi], "iou": best, "bucket": bucket})
            else:
                pred_results.append({"pred": p, "gt": None, "iou": best, "bucket": "hallucination"})

        for gi, matched in enumerate(gt_matched):
            if not matched:
                pred_results.append({"pred": None, "gt": gt[gi], "iou": 0.0, "bucket": "missed"})

        image_buckets = [r["bucket"] for r in pred_results if r["bucket"] != "correct"]
        error_counts.update(image_buckets)
        if not image_buckets:
            continue

        # Draw + save per error type
        canvas = img.copy()
        for r in pred_results:
            if r["bucket"] == "correct":
                draw_box(canvas, r["pred"]["xyxy"], (0, 200, 0),
                         f"OK {CLASS_NAMES[r['pred']['cls']]} {r['pred']['conf']:.2f}")
            elif r["bucket"] == "missed":
                draw_box(canvas, r["gt"]["xyxy"], (255, 200, 0),
                         f"MISSED gt={CLASS_NAMES[r['gt']['cls']]}", thick=3)
            elif r["bucket"] == "hallucination":
                draw_box(canvas, r["pred"]["xyxy"], (0, 0, 255),
                         f"HALLUC {CLASS_NAMES[r['pred']['cls']]} {r['pred']['conf']:.2f}", thick=3)
            else:
                # misclass — draw both
                draw_box(canvas, r["gt"]["xyxy"], (255, 200, 0),
                         f"gt={CLASS_NAMES[r['gt']['cls']]}", thick=2)
                draw_box(canvas, r["pred"]["xyxy"], (0, 0, 255),
                         f"pred={CLASS_NAMES[r['pred']['cls']]} {r['pred']['conf']:.2f}", thick=3)

        # Save under each distinct bucket this image triggered
        for b in set(image_buckets):
            (OUT_DIR / b).mkdir(exist_ok=True)
            cv2.imwrite(str(OUT_DIR / b / img_path.name), canvas)
            worst_offenders[b].append((img_path.name, image_buckets.count(b)))

    # Report
    summary = {
        "model": str(MODEL_PATH),
        "val_images": len(images),
        "conf_threshold": CONF_THRESHOLD,
        "iou_match": IOU_MATCH,
        "error_counts": dict(error_counts.most_common()),
        "worst_offenders": {
            k: sorted(v, key=lambda x: -x[1])[:10] for k, v in worst_offenders.items()
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote annotated images + summary to {OUT_DIR}/")


if __name__ == "__main__":
    main()
