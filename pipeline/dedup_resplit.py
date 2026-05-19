#!/usr/bin/env python3
"""
Dedup + angle-stratified resplit for the molddet snapshot.

Why:
    Original snapshot: 96.4% within-split duplication, 99.5% test→train leakage,
    only ~37 unique scenes (mostly 6 mega-clusters that are video clips).
    Two camera angles exist — NEAR and FAR — separable by mold bbox area %.
    A blind resplit ends up with all-near or all-far in one bin, which models
    can't generalise across.

This script:
    1. phash-clusters all images across train/val/test.
    2. Labels each cluster as `near` / `far` / `unknown` from median mold bbox area %.
    3. Uniformly samples K frames per cluster (`--frames-per-cluster`).
    4. Splits clusters stratified by angle so train/val/test each see both angles.
    5. Writes COCO with an `angle` attribute on every image record.
    6. Images are symlinked (no extra disk).

Usage:
    python dedup_resplit.py \
        --input  "/tmp/molddet_snapshot/snapshot(18-05-2026_16-07-25)" \
        --output "/tmp/resplit_v2" \
        --threshold 5 --frames-per-cluster 20 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image
from tqdm import tqdm

SPLITS = ("train", "val", "test")
MOLD_CLASSES = {0, 1}
DEFAULT_ANGLE_THRESHOLD = 3.0  # mold area % below this = far, above = near


def load_coco(split_dir: Path) -> dict:
    return json.loads((split_dir / "annotations" / "annotations.json").read_text())


def load_records(input_dir: Path) -> list[dict]:
    by_image: dict[tuple[str, int], list[dict]] = defaultdict(list)
    img_meta: dict[tuple[str, int], dict] = {}

    for split in SPLITS:
        coco = load_coco(input_dir / split)
        for img in coco["images"]:
            img_meta[(split, img["id"])] = img
        for ann in coco["annotations"]:
            by_image[(split, ann["image_id"])].append(ann)

    records = []
    for (split, img_id), meta in img_meta.items():
        anns = by_image.get((split, img_id), [])
        w, h = meta["width"], meta["height"]
        img_area = w * h
        mold_pct_list = [
            (a["bbox"][2] * a["bbox"][3]) / img_area * 100
            for a in anns
            if a["category_id"] in MOLD_CLASSES
        ]
        records.append(
            {
                "split": split,
                "image_id": img_id,
                "file_name": meta["file_name"],
                "width": w,
                "height": h,
                "path": input_dir / split / "images" / meta["file_name"],
                "mold_pct": statistics.median(mold_pct_list) if mold_pct_list else None,
            }
        )
    return records


def hash_all(records: list[dict]) -> None:
    for rec in tqdm(records, desc="hashing"):
        with Image.open(rec["path"]) as im:
            rec["phash"] = imagehash.phash(im)


def cluster_records(records: list[dict], threshold: int) -> list[list[int]]:
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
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

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=len, reverse=True)


def cluster_angle(members: list[int], records: list[dict], threshold: float) -> str:
    mold_pcts = [records[i]["mold_pct"] for i in members if records[i]["mold_pct"] is not None]
    if not mold_pcts:
        return "unknown"
    return "near" if statistics.median(mold_pcts) >= threshold else "far"


def sample_uniform(members: list[int], records: list[dict], k: int) -> list[int]:
    """Pick up to k frames from a cluster, spaced uniformly in file_name order
    (UUID filenames so it's not strictly time order, but uniform across the cluster
    is what we want for variety; phash variance within the cluster covers temporal
    diversity)."""
    if len(members) <= k:
        return list(members)
    sorted_members = sorted(members, key=lambda i: records[i]["file_name"])
    step = len(sorted_members) / k
    return [sorted_members[int(i * step)] for i in range(k)]


def stratified_split(
    clusters: list[list[int]],
    cluster_angles: list[str],
    mega_min: int,
    seed: int,
) -> dict[int, str]:
    """Two-phase assignment:
       Phase 1 (mega-clusters, size >= mega_min):
           Stratify by angle so each non-empty angle bucket distributes ≥1 cluster
           to each of train/val/test when count allows.
       Phase 2 (small clusters incl. singletons):
           Plain 80/10/10 shuffle. Small clusters are noise diversity, not the
           main signal — they go where they fit.
    """
    rng = random.Random(seed)
    mega = [ci for ci, m in enumerate(clusters) if len(m) >= mega_min]
    small = [ci for ci, m in enumerate(clusters) if len(m) < mega_min]
    assignment: dict[int, str] = {}

    by_angle: dict[str, list[int]] = defaultdict(list)
    for ci in mega:
        by_angle[cluster_angles[ci]].append(ci)
    for angle, cis in by_angle.items():
        rng.shuffle(cis)
        n = len(cis)
        if n == 1:
            assignment[cis[0]] = "train"
        elif n == 2:
            assignment[cis[0]] = "train"
            assignment[cis[1]] = "val"
        elif n == 3:
            assignment[cis[0]] = "train"
            assignment[cis[1]] = "val"
            assignment[cis[2]] = "test"
        else:
            n_train = max(1, n - 2)
            for rank, ci in enumerate(cis):
                if rank < n_train:
                    assignment[ci] = "train"
                elif rank == n_train:
                    assignment[ci] = "val"
                else:
                    assignment[ci] = "test"

    rng.shuffle(small)
    n = len(small)
    n_train = round(n * 0.80)
    n_val = round(n * 0.10)
    for rank, ci in enumerate(small):
        if rank < n_train:
            assignment[ci] = "train"
        elif rank < n_train + n_val:
            assignment[ci] = "val"
        else:
            assignment[ci] = "test"
    return assignment


def build_coco(
    input_dir: Path,
    records: list[dict],
    record_to_split: dict[int, str],
    record_to_angle: dict[int, str],
    record_to_cluster: dict[int, int],
    keep_indices: set[int],
) -> dict[str, dict]:
    template = load_coco(input_dir / "train")
    out = {
        s: {
            "info": template["info"],
            "licenses": template["licenses"],
            "categories": template["categories"],
            "images": [],
            "annotations": [],
        }
        for s in SPLITS
    }

    orig_anns: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for split in SPLITS:
        for ann in load_coco(input_dir / split)["annotations"]:
            orig_anns[(split, ann["image_id"])].append(ann)

    new_ann_id = {s: 0 for s in SPLITS}
    for new_id, rec_i in enumerate(sorted(keep_indices)):
        rec = records[rec_i]
        target = record_to_split[rec_i]
        out[target]["images"].append(
            {
                "id": new_id,
                "license": 1,
                "file_name": rec["file_name"],
                "height": rec["height"],
                "width": rec["width"],
                "angle": record_to_angle[rec_i],
                "cluster_id": record_to_cluster[rec_i],
            }
        )
        for ann in orig_anns[(rec["split"], rec["image_id"])]:
            new_ann = dict(ann)
            new_ann["id"] = new_ann_id[target]
            new_ann["image_id"] = new_id
            out[target]["annotations"].append(new_ann)
            new_ann_id[target] += 1
    return out


def write_split(
    output_dir: Path,
    split: str,
    coco: dict,
    records: list[dict],
    keep_indices: set[int],
    record_to_split: dict[int, str],
) -> None:
    img_out = output_dir / split / "images"
    ann_out = output_dir / split / "annotations"
    img_out.mkdir(parents=True, exist_ok=True)
    ann_out.mkdir(parents=True, exist_ok=True)

    for rec_i in keep_indices:
        if record_to_split[rec_i] != split:
            continue
        rec = records[rec_i]
        dst = img_out / rec["file_name"]
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(rec["path"].resolve())

    (ann_out / "annotations.json").write_text(json.dumps(coco, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--threshold", type=int, default=5, help="phash Hamming distance for near-duplicate")
    ap.add_argument("--frames-per-cluster", type=int, default=20,
                    help="Uniformly sample up to N frames per cluster (singletons always kept).")
    ap.add_argument("--mega-min", type=int, default=10,
                    help="Cluster size >= this is treated as a mega-cluster (angle-stratified assignment).")
    ap.add_argument("--angle-threshold", type=float, default=DEFAULT_ANGLE_THRESHOLD,
                    help="Cluster median mold bbox area %% above this = near, below = far.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.output.exists():
        raise SystemExit(f"Output dir {args.output} already exists. Refusing to overwrite.")

    records = load_records(args.input)
    hash_all(records)
    clusters = cluster_records(records, args.threshold)

    cluster_angles = [
        cluster_angle(members, records, args.angle_threshold) for members in clusters
    ]
    cluster_to_split = stratified_split(clusters, cluster_angles, args.mega_min, args.seed)

    record_to_split: dict[int, str] = {}
    record_to_angle: dict[int, str] = {}
    record_to_cluster: dict[int, int] = {}
    for ci, members in enumerate(clusters):
        for rec_i in members:
            record_to_split[rec_i] = cluster_to_split[ci]
            record_to_angle[rec_i] = cluster_angles[ci]
            record_to_cluster[rec_i] = ci

    keep_indices: set[int] = set()
    for ci, members in enumerate(clusters):
        keep_indices.update(sample_uniform(members, records, args.frames_per_cluster))

    new_coco = build_coco(
        args.input, records, record_to_split, record_to_angle, record_to_cluster, keep_indices
    )
    for split in SPLITS:
        write_split(args.output, split, new_coco[split], records, keep_indices, record_to_split)

    cluster_report = []
    for ci, members in enumerate(clusters):
        kept = [m for m in members if m in keep_indices]
        cluster_report.append(
            {
                "cluster_id": ci,
                "angle": cluster_angles[ci],
                "split": cluster_to_split[ci],
                "size_original": len(members),
                "size_kept": len(kept),
                "resolutions": dict(
                    sorted(
                        {
                            f"{records[m]['width']}x{records[m]['height']}": sum(
                                1
                                for x in members
                                if f"{records[x]['width']}x{records[x]['height']}"
                                == f"{records[m]['width']}x{records[m]['height']}"
                            )
                            for m in members
                        }.items()
                    )
                ),
            }
        )

    report = {
        "input": str(args.input),
        "output": str(args.output),
        "threshold": args.threshold,
        "frames_per_cluster": args.frames_per_cluster,
        "angle_threshold": args.angle_threshold,
        "seed": args.seed,
        "n_input_images": len(records),
        "n_clusters": len(clusters),
        "n_kept_images": len(keep_indices),
        "split_counts": {
            s: sum(1 for i in keep_indices if record_to_split[i] == s) for s in SPLITS
        },
        "split_by_angle": {
            s: {
                a: sum(
                    1
                    for i in keep_indices
                    if record_to_split[i] == s and record_to_angle[i] == a
                )
                for a in ("near", "far", "unknown")
            }
            for s in SPLITS
        },
        "clusters": cluster_report,
    }
    (args.output / "clusters_report.json").write_text(json.dumps(report, indent=2))
    summary = {
        k: v
        for k, v in report.items()
        if k not in ("clusters",)
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
