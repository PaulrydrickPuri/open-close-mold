#!/usr/bin/env python3
"""Convert the cleaned COCO snapshot to Ultralytics YOLO format and zip it.

Input layout (output of dedup_resplit.py):
    INPUT/{train,val,test}/images/*.{jpg,png}
    INPUT/{train,val,test}/annotations/annotations.json

Output layout (Ultralytics HUB-compatible):
    OUTPUT/
    ├── data.yaml
    ├── train/
    │   ├── images/<file>.jpg
    │   └── labels/<file>.txt
    ├── val/...
    └── test/...

YOLO label format per line:  class_id  cx  cy  w  h   (all normalised 0–1)

Usage:
    python coco_to_yolo.py \
        --input  /tmp/resplit_v2 \
        --output /tmp/yolo_dataset \
        --zip    ./data/yolo.zip
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")


def convert_split(src_dir: Path, dst_dir: Path) -> dict:
    coco = json.loads((src_dir / "annotations" / "annotations.json").read_text())
    img_meta = {img["id"]: img for img in coco["images"]}
    ann_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco["annotations"]:
        ann_by_img[ann["image_id"]].append(ann)

    img_out = dst_dir / "images"
    lbl_out = dst_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    stats = {"images": 0, "annotations": 0, "empty_label_files": 0}
    for img_id, img in img_meta.items():
        src_img = src_dir / "images" / img["file_name"]
        dst_img = img_out / img["file_name"]
        # Materialise — Ultralytics HUB needs real files inside the zip, not symlinks.
        shutil.copy(src_img.resolve(), dst_img)
        stats["images"] += 1

        w, h = img["width"], img["height"]
        lines = []
        for ann in ann_by_img.get(img_id, []):
            x, y, bw, bh = ann["bbox"]
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h
            lines.append(f"{ann['category_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            stats["annotations"] += 1
        if not lines:
            stats["empty_label_files"] += 1
        label_name = Path(img["file_name"]).with_suffix(".txt").name
        (lbl_out / label_name).write_text("\n".join(lines) + ("\n" if lines else ""))

    stats["categories"] = [(c["id"], c["name"]) for c in sorted(coco["categories"], key=lambda c: c["id"])]
    return stats


def write_data_yaml(output_dir: Path, categories: list[tuple[int, str]]) -> Path:
    # Ultralytics HUB resolves relative paths from the data.yaml location.
    names = "\n".join(f"  {cid}: {cname}" for cid, cname in categories)
    yaml = (
        f"path: .\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: test/images\n"
        f"\n"
        f"names:\n{names}\n"
    )
    p = output_dir / "data.yaml"
    p.write_text(yaml)
    return p


def make_zip(src_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in src_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(src_dir))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path, help="resplit COCO directory")
    ap.add_argument("--output", required=True, type=Path, help="YOLO output directory")
    ap.add_argument("--zip", type=Path, help="Optional zip output path")
    args = ap.parse_args()

    if args.output.exists():
        raise SystemExit(f"Output {args.output} exists — refusing to overwrite.")

    summary = {}
    categories: list[tuple[int, str]] = []
    for split in SPLITS:
        src_dir = args.input / split
        if not src_dir.exists():
            print(f"[{split}] no source dir, skipping")
            continue
        dst_dir = args.output / split
        stats = convert_split(src_dir, dst_dir)
        summary[split] = stats
        categories = stats.pop("categories")  # same across splits

    yaml_path = write_data_yaml(args.output, categories)
    summary["data_yaml"] = str(yaml_path.resolve())

    if args.zip:
        make_zip(args.output, args.zip)
        summary["zip"] = {
            "path": str(args.zip.resolve()),
            "size_mb": round(args.zip.stat().st_size / 1024 / 1024, 2),
        }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
