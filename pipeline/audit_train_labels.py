#!/usr/bin/env python3
"""Audit train labels for the split-assembly pattern — NEAR angle only.

Hypothesis: the trained model fires two close_mold boxes per mold assembly
because the training labels are inconsistent — some assemblies are labelled as
one whole-assembly box, others as two per-half boxes.

NEAR scope: only inspect images where the resplit COCO marks angle=='near'.
NEAR images are the ones where the mold occupies ~6-7% of the frame (vs FAR
at ~1%). The duplicate-box pattern was observed on NEAR frames in the val
audit, so we restrict the inspection to that subpopulation.

Bucketizes every NEAR train image by mold-labelling pattern:
    no_mold            : zero mold boxes
    single             : exactly one mold box
    two_separate       : two same-class mold boxes, far apart (different assemblies)
    two_adjacent       : two same-class mold boxes overlapping OR horizontally
                         adjacent with gap < min_width — split-assembly signature
    two_stacked        : two same-class mold boxes overlapping at IoU >= 0.3
    three_plus         : 3+ mold boxes of same class
    mixed_classes      : both open_mold and close_mold present

For 'two_adjacent', 'two_stacked', and 'three_plus', writes overlay PNGs to
OUT_DIR/<pattern>/ for visual review.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2

COCO_TRAIN_ANN = Path("/tmp/resplit_v2/train/annotations/annotations.json")
YOLO_TRAIN_IMG_DIR = Path("/tmp/yolo_dataset/train/images")
YOLO_TRAIN_LBL_DIR = Path("/tmp/yolo_dataset/train/labels")
OUT_DIR = Path("./model_v2/train_label_audit_near")

CLASS_NAMES = {0: "open_mold", 1: "close_mold", 2: "person"}
MOLD_CLASSES = {0, 1}
COLORS = {0: (0, 200, 255), 1: (255, 100, 0), 2: (0, 255, 0)}  # BGR


def load_near_filenames() -> set[str]:
    coco = json.loads(COCO_TRAIN_ANN.read_text())
    return {img["file_name"] for img in coco["images"] if img.get("angle") == "near"}


def load_labels(label_path: Path, w: int, h: int) -> list[dict]:
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().strip().splitlines():
        if not line.strip():
            continue
        cls, cx, cy, bw, bh = line.split()
        cls = int(cls)
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        out.append({
            "cls": cls,
            "xyxy": (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2),
            "w": bw, "h": bh,
        })
    return out


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def horizontal_gap(a, b) -> float:
    ax1, _, ax2, _ = a
    bx1, _, bx2, _ = b
    if ax2 < bx1:
        return bx1 - ax2
    if bx2 < ax1:
        return ax1 - bx2
    return -1.0


def vertical_overlap_frac(a, b) -> float:
    _, ay1, _, ay2 = a
    _, by1, _, by2 = b
    overlap = max(0.0, min(ay2, by2) - max(ay1, by1))
    return overlap / max(1e-6, min(ay2 - ay1, by2 - by1))


def classify(labels: list[dict]) -> str:
    molds = [l for l in labels if l["cls"] in MOLD_CLASSES]
    if len(molds) == 0:
        return "no_mold"
    classes = {l["cls"] for l in molds}
    if len(classes) > 1:
        return "mixed_classes"
    if len(molds) == 1:
        return "single"
    if len(molds) >= 3:
        return "three_plus"
    a, b = molds[0], molds[1]
    if iou(a["xyxy"], b["xyxy"]) >= 0.3:
        return "two_stacked"
    gap = horizontal_gap(a["xyxy"], b["xyxy"])
    vfrac = vertical_overlap_frac(a["xyxy"], b["xyxy"])
    min_w = min(a["w"], b["w"])
    if gap < min_w * 0.4 and vfrac > 0.5:
        return "two_adjacent"
    return "two_separate"


def overlay(img_path: Path, labels: list[dict], out_path: Path) -> None:
    img = cv2.imread(str(img_path))
    if img is None:
        return
    for l in labels:
        x1, y1, x2, y2 = [int(v) for v in l["xyxy"]]
        color = COLORS[l["cls"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, CLASS_NAMES[l["cls"]], (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imwrite(str(out_path), img)


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    near = load_near_filenames()
    print(f"NEAR train images per COCO: {len(near)}")

    save_for = {"two_adjacent", "two_stacked", "three_plus", "mixed_classes"}
    pattern_counts: Counter[str] = Counter()
    examples: defaultdict[str, list] = defaultdict(list)
    close_box_dist: Counter[int] = Counter()
    open_box_dist: Counter[int] = Counter()

    inspected = 0
    for img_path in sorted(YOLO_TRAIN_IMG_DIR.iterdir()):
        if img_path.name not in near:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        labels = load_labels(YOLO_TRAIN_LBL_DIR / (img_path.stem + ".txt"), w, h)
        inspected += 1

        pattern = classify(labels)
        pattern_counts[pattern] += 1
        examples[pattern].append(img_path.name)
        close_box_dist[sum(1 for l in labels if l["cls"] == 1)] += 1
        open_box_dist[sum(1 for l in labels if l["cls"] == 0)] += 1

        if pattern in save_for:
            (OUT_DIR / pattern).mkdir(exist_ok=True)
            overlay(img_path, labels, OUT_DIR / pattern / img_path.name)

    n = max(1, inspected)
    summary = {
        "scope": "NEAR train images only",
        "near_train_images_inspected": inspected,
        "pattern_counts": dict(pattern_counts.most_common()),
        "pattern_pct": {k: round(v / n * 100, 1) for k, v in pattern_counts.items()},
        "close_mold_boxes_per_image": dict(sorted(close_box_dist.items())),
        "open_mold_boxes_per_image": dict(sorted(open_box_dist.items())),
        "diagnosis": (
            "Split-assembly labelling — molds are inconsistently labelled "
            "(some whole-box, some two halves)."
            if pattern_counts["two_adjacent"] / n > 0.10
            else "Labels mostly consistent on NEAR; duplicates are model behaviour."
        ),
        "sample_filenames_per_pattern": {k: v[:5] for k, v in examples.items()},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nOverlays saved to {OUT_DIR}/<pattern>/")


if __name__ == "__main__":
    main()
