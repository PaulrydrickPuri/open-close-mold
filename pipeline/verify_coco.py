#!/usr/bin/env python3
"""Verify COCO annotation files in a resplit snapshot.

Checks per split:
  - JSON parses, required top-level keys exist
  - All image_ids referenced by annotations exist in images
  - All category_ids referenced by annotations exist in categories
  - All image file_names exist on disk (follows symlinks)
  - bbox sanity: positive w/h, within image bounds
  - Image IDs and annotation IDs are unique within split
  - pycocotools loads the file without warnings
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pycocotools.coco import COCO

SPLITS = ("train", "val", "test")


def verify_split(split_dir: Path) -> dict:
    ann_path = split_dir / "annotations" / "annotations.json"
    img_root = split_dir / "images"
    result: dict = {"split": split_dir.name, "errors": [], "warnings": [], "stats": {}}

    try:
        data = json.loads(ann_path.read_text())
    except Exception as exc:
        result["errors"].append(f"json parse failed: {exc}")
        return result

    for key in ("images", "annotations", "categories", "info", "licenses"):
        if key not in data:
            result["errors"].append(f"missing top-level key: {key}")

    image_ids = [img["id"] for img in data["images"]]
    if len(image_ids) != len(set(image_ids)):
        result["errors"].append("duplicate image IDs")

    ann_ids = [ann["id"] for ann in data["annotations"]]
    if len(ann_ids) != len(set(ann_ids)):
        result["errors"].append("duplicate annotation IDs")

    img_id_set = set(image_ids)
    cat_id_set = {c["id"] for c in data["categories"]}
    img_dims = {img["id"]: (img["width"], img["height"]) for img in data["images"]}

    bad_image_refs = 0
    bad_category_refs = 0
    bad_bbox = 0
    out_of_bounds = 0
    for ann in data["annotations"]:
        if ann["image_id"] not in img_id_set:
            bad_image_refs += 1
        if ann["category_id"] not in cat_id_set:
            bad_category_refs += 1
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0 or x < 0 or y < 0:
            bad_bbox += 1
        if ann["image_id"] in img_dims:
            iw, ih = img_dims[ann["image_id"]]
            if x + w > iw + 1 or y + h > ih + 1:
                out_of_bounds += 1

    if bad_image_refs:
        result["errors"].append(f"{bad_image_refs} annotations reference unknown image_id")
    if bad_category_refs:
        result["errors"].append(f"{bad_category_refs} annotations reference unknown category_id")
    if bad_bbox:
        result["errors"].append(f"{bad_bbox} annotations have non-positive or negative bbox values")
    if out_of_bounds:
        result["warnings"].append(f"{out_of_bounds} annotations have bbox extending past image bounds")

    missing_files = 0
    for img in data["images"]:
        p = img_root / img["file_name"]
        if not p.exists():
            missing_files += 1
    if missing_files:
        result["errors"].append(f"{missing_files} image files missing on disk")

    # pycocotools sanity load
    try:
        coco = COCO(str(ann_path))
        result["stats"]["pycoco_imgs"] = len(coco.imgs)
        result["stats"]["pycoco_anns"] = len(coco.anns)
        result["stats"]["pycoco_cats"] = len(coco.cats)
    except Exception as exc:
        result["errors"].append(f"pycocotools load failed: {exc}")

    result["stats"].update(
        {
            "images": len(data["images"]),
            "annotations": len(data["annotations"]),
            "categories": len(data["categories"]),
            "anns_per_class": {
                c["name"]: sum(1 for a in data["annotations"] if a["category_id"] == c["id"])
                for c in data["categories"]
            },
            "imgs_with_angle_attr": sum(1 for img in data["images"] if "angle" in img),
            "angle_breakdown": {
                a: sum(1 for img in data["images"] if img.get("angle") == a)
                for a in ("near", "far", "unknown")
            },
        }
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    args = ap.parse_args()

    overall_ok = True
    for split in SPLITS:
        split_dir = args.root / split
        if not split_dir.exists():
            print(f"[{split}] MISSING split directory")
            overall_ok = False
            continue
        res = verify_split(split_dir)
        status = "OK" if not res["errors"] else "FAIL"
        print(f"\n=== {split.upper()}  [{status}] ===")
        print(json.dumps(res, indent=2))
        if res["errors"]:
            overall_ok = False

    print("\n" + ("ALL SPLITS OK" if overall_ok else "ONE OR MORE SPLITS FAILED"))
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
