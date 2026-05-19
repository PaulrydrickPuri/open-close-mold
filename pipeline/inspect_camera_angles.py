#!/usr/bin/env python3
"""Verify camera-angle separation across clusters via mold bbox area.

Hypothesis: the 6 mega-clusters split into 2 camera angles (near vs far).
A "near" camera makes the fixed mold press cover a larger fraction of the
image; a "far" camera makes it smaller. Person bboxes are less reliable
(people move; molds are bolted down).

For each cluster >= MIN_SIZE we report:
  - n images
  - resolutions present
  - mold (open_mold + close_mold, class ids 0+1) bbox area as % of image area:
    min / median / max  (per-image medians, then aggregated)
  - person (class 2) bbox area as % of image area: median (for context only)
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image
from tqdm import tqdm

SPLITS = ("train", "val", "test")
MOLD_CLASSES = {0, 1}  # open_mold, close_mold
PERSON_CLASS = 2


def load_records(input_dir: Path) -> list[dict]:
    records = []
    by_image: dict[tuple[str, int], list[dict]] = defaultdict(list)
    img_meta: dict[tuple[str, int], dict] = {}

    for split in SPLITS:
        coco = json.loads((input_dir / split / "annotations" / "annotations.json").read_text())
        for img in coco["images"]:
            img_meta[(split, img["id"])] = img
        for ann in coco["annotations"]:
            by_image[(split, ann["image_id"])].append(ann)

    for (split, img_id), meta in img_meta.items():
        anns = by_image.get((split, img_id), [])
        w, h = meta["width"], meta["height"]
        img_area = w * h
        mold_pct = [
            (a["bbox"][2] * a["bbox"][3]) / img_area * 100
            for a in anns
            if a["category_id"] in MOLD_CLASSES
        ]
        person_pct = [
            (a["bbox"][2] * a["bbox"][3]) / img_area * 100
            for a in anns
            if a["category_id"] == PERSON_CLASS
        ]
        records.append(
            {
                "split": split,
                "image_id": img_id,
                "file_name": meta["file_name"],
                "width": w,
                "height": h,
                "path": input_dir / split / "images" / meta["file_name"],
                "mold_pct": statistics.median(mold_pct) if mold_pct else None,
                "person_pct": statistics.median(person_pct) if person_pct else None,
            }
        )
    return records


def hash_all(records: list[dict]) -> None:
    for rec in tqdm(records, desc="hashing"):
        with Image.open(rec["path"]) as im:
            rec["phash"] = imagehash.phash(im)


def cluster(records: list[dict], threshold: int) -> list[list[int]]:
    n = len(records)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in tqdm(range(n), desc="clustering"):
        for j in range(i + 1, n):
            if records[i]["phash"] - records[j]["phash"] <= threshold:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=len, reverse=True)


def summarise_cluster(records: list[dict], members: list[int], cluster_id: int) -> dict:
    sizes = defaultdict(int)
    for i in members:
        sizes[f"{records[i]['width']}x{records[i]['height']}"] += 1

    mold_vals = [records[i]["mold_pct"] for i in members if records[i]["mold_pct"] is not None]
    person_vals = [records[i]["person_pct"] for i in members if records[i]["person_pct"] is not None]

    def stat(xs):
        return {
            "n": len(xs),
            "min": round(min(xs), 2) if xs else None,
            "median": round(statistics.median(xs), 2) if xs else None,
            "mean": round(statistics.mean(xs), 2) if xs else None,
            "max": round(max(xs), 2) if xs else None,
        }

    return {
        "cluster_id": cluster_id,
        "size": len(members),
        "resolutions": dict(sizes),
        "mold_area_pct": stat(mold_vals),
        "person_area_pct": stat(person_vals),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--min-size", type=int, default=39)
    args = ap.parse_args()

    records = load_records(args.input)
    hash_all(records)
    clusters = cluster(records, args.threshold)

    summaries = [
        summarise_cluster(records, m, ci)
        for ci, m in enumerate(clusters)
        if len(m) >= args.min_size
    ]
    print(json.dumps(summaries, indent=2))

    print("\n--- Single-frame singletons (size=1), mold pct distribution ---")
    singletons_mold = [
        records[m[0]]["mold_pct"]
        for m in clusters
        if len(m) == 1 and records[m[0]]["mold_pct"] is not None
    ]
    if singletons_mold:
        print(
            json.dumps(
                {
                    "n_singletons_with_mold": len(singletons_mold),
                    "median": round(statistics.median(singletons_mold), 2),
                    "min": round(min(singletons_mold), 2),
                    "max": round(max(singletons_mold), 2),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
