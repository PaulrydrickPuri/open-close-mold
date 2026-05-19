#!/usr/bin/env python3
"""Dedup the molddet snapshot and keep only NEAR-angle clusters.

Workflow:
    1. Load all images across train/val/test from the original snapshot.
    2. Compute median mold (class 0+1) bbox area % per image.
    3. phash-cluster all images (Hamming threshold).
    4. Label each cluster `near` / `far` / `unknown` from cluster-median mold %.
    5. Drop FAR and UNKNOWN clusters entirely.
    6. Uniformly sample up to N frames from each NEAR cluster.
    7. Plain 80/10/10 cluster-level shuffle split — no angle stratification needed.
    8. Write COCO with `angle="near"` on every image, symlinking image files.

Reuses logic from dedup_resplit.py but skips the angle-stratified split phase
since every kept cluster is NEAR.

Usage:
    python dedup_near_only.py \\
        --input "/tmp/molddet_snapshot/snapshot(18-05-2026_16-07-25)" \\
        --output "/tmp/near_dataset" \\
        --threshold 5 --frames-per-cluster 50 --seed 42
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
DEFAULT_ANGLE_THRESHOLD = 3.0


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
        mold_pcts = [
            (a["bbox"][2] * a["bbox"][3]) / img_area * 100
            for a in anns if a["category_id"] in MOLD_CLASSES
        ]
        records.append({
            "split": split,
            "image_id": img_id,
            "file_name": meta["file_name"],
            "width": w, "height": h,
            "path": input_dir / split / "images" / meta["file_name"],
            "mold_pct": statistics.median(mold_pcts) if mold_pcts else None,
        })
    return records


def hash_all(records: list[dict]) -> None:
    for rec in tqdm(records, desc="hashing"):
        with Image.open(rec["path"]) as im:
            rec["phash"] = imagehash.phash(im)


def cluster_records(records: list[dict], threshold: int) -> list[list[int]]:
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
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=len, reverse=True)


def cluster_angle(members: list[int], records: list[dict], threshold: float) -> str:
    pcts = [records[i]["mold_pct"] for i in members if records[i]["mold_pct"] is not None]
    if not pcts:
        return "unknown"
    return "near" if statistics.median(pcts) >= threshold else "far"


def sample_uniform(members: list[int], records: list[dict], k: int) -> list[int]:
    if len(members) <= k:
        return list(members)
    sorted_members = sorted(members, key=lambda i: records[i]["file_name"])
    step = len(sorted_members) / k
    return [sorted_members[int(i * step)] for i in range(k)]


def intra_cluster_split(members: list[int], records: list[dict], seed: int) -> dict[int, str]:
    """Split frames WITHIN a cluster 80/10/10.

    NEAR-only has so few scenes (~6) that cluster-level split lands val and test
    on a single scene each. Intra-cluster splits each cluster's frames across
    all three splits so every split sees every scene. Frames are sorted by
    file_name (UUID — pseudo-random) before being assigned so the split is
    deterministic but distributes spatially across the cluster.
    """
    rng = random.Random(seed)
    sorted_members = sorted(members, key=lambda i: records[i]["file_name"])
    rng.shuffle(sorted_members)
    n = len(sorted_members)
    assignment: dict[int, str] = {}
    if n == 1:
        assignment[sorted_members[0]] = "train"
        return assignment
    if n == 2:
        assignment[sorted_members[0]] = "train"
        assignment[sorted_members[1]] = "val"
        return assignment
    n_val = max(1, round(n * 0.10))
    n_test = max(1, round(n * 0.10))
    n_train = n - n_val - n_test
    for rank, rec_i in enumerate(sorted_members):
        if rank < n_train:
            assignment[rec_i] = "train"
        elif rank < n_train + n_val:
            assignment[rec_i] = "val"
        else:
            assignment[rec_i] = "test"
    return assignment


def build_coco(input_dir: Path, records: list[dict],
               record_to_split: dict[int, str], record_to_cluster: dict[int, int],
               keep_indices: set[int]) -> dict[str, dict]:
    template = load_coco(input_dir / "train")
    out = {s: {"info": template["info"], "licenses": template["licenses"],
               "categories": template["categories"], "images": [], "annotations": []}
           for s in SPLITS}
    orig_anns: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for split in SPLITS:
        for ann in load_coco(input_dir / split)["annotations"]:
            orig_anns[(split, ann["image_id"])].append(ann)

    new_ann_id = {s: 0 for s in SPLITS}
    for new_id, rec_i in enumerate(sorted(keep_indices)):
        rec = records[rec_i]
        target = record_to_split[rec_i]
        out[target]["images"].append({
            "id": new_id, "license": 1,
            "file_name": rec["file_name"],
            "height": rec["height"], "width": rec["width"],
            "angle": "near",
            "cluster_id": record_to_cluster[rec_i],
        })
        for ann in orig_anns[(rec["split"], rec["image_id"])]:
            new_ann = dict(ann)
            new_ann["id"] = new_ann_id[target]
            new_ann["image_id"] = new_id
            out[target]["annotations"].append(new_ann)
            new_ann_id[target] += 1
    return out


def write_split(output_dir: Path, split: str, coco: dict, records: list[dict],
                keep_indices: set[int], record_to_split: dict[int, str]) -> None:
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
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--frames-per-cluster", type=int, default=50)
    ap.add_argument("--angle-threshold", type=float, default=DEFAULT_ANGLE_THRESHOLD)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.output.exists():
        raise SystemExit(f"Output {args.output} exists — refusing to overwrite.")

    records = load_records(args.input)
    hash_all(records)
    clusters = cluster_records(records, args.threshold)
    cluster_angles = [cluster_angle(m, records, args.angle_threshold) for m in clusters]

    near_cluster_ids = [ci for ci, a in enumerate(cluster_angles) if a == "near"]
    print(f"Total clusters: {len(clusters)}  | NEAR: {len(near_cluster_ids)}  "
          f"FAR: {sum(1 for a in cluster_angles if a == 'far')}  "
          f"UNKNOWN: {sum(1 for a in cluster_angles if a == 'unknown')}")

    # Sample first, then split the sampled frames within each cluster so we
    # don't end up with a cluster contributing 0 frames to val/test.
    record_to_split: dict[int, str] = {}
    record_to_cluster: dict[int, int] = {}
    keep_indices: set[int] = set()
    for ci_idx, ci in enumerate(near_cluster_ids):
        sampled = sample_uniform(clusters[ci], records, args.frames_per_cluster)
        keep_indices.update(sampled)
        per_cluster = intra_cluster_split(sampled, records, args.seed + ci_idx)
        for rec_i, split in per_cluster.items():
            record_to_split[rec_i] = split
            record_to_cluster[rec_i] = ci

    new_coco = build_coco(args.input, records, record_to_split, record_to_cluster, keep_indices)
    for split in SPLITS:
        write_split(args.output, split, new_coco[split], records, keep_indices, record_to_split)

    cluster_report = []
    for ci in near_cluster_ids:
        members = clusters[ci]
        kept = [m for m in members if m in keep_indices]
        per_split = {s: sum(1 for m in kept if record_to_split[m] == s) for s in SPLITS}
        cluster_report.append({
            "cluster_id": ci,
            "size_original": len(members),
            "size_kept": len(kept),
            "split_counts": per_split,
        })

    report = {
        "input": str(args.input),
        "output": str(args.output),
        "scope": "NEAR clusters only",
        "threshold": args.threshold,
        "frames_per_cluster": args.frames_per_cluster,
        "angle_threshold": args.angle_threshold,
        "seed": args.seed,
        "n_input_images": len(records),
        "n_clusters_total": len(clusters),
        "n_clusters_near": len(near_cluster_ids),
        "n_kept_images": len(keep_indices),
        "split_counts": {s: sum(1 for i in keep_indices if record_to_split[i] == s) for s in SPLITS},
        "clusters": cluster_report,
    }
    (args.output / "clusters_report.json").write_text(json.dumps(report, indent=2))
    summary = {k: v for k, v in report.items() if k != "clusters"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
