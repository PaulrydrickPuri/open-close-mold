#!/usr/bin/env python3
"""Inspect mega-clusters from the dedup_resplit run.

Re-hashes images, rebuilds clusters, then for each cluster >= MIN_SIZE prints:
  - Cluster ID and size
  - Representative frames (first, 25%, 50%, 75%, last) with absolute paths
  - Min / max / mean pairwise Hamming distance within cluster
  - Per-cluster image-mtime range (lets you tell if frames are sequential captures)

Run:
    python inspect_clusters.py \
        --input "/tmp/molddet_snapshot/snapshot(18-05-2026_16-07-25)" \
        --threshold 5 --min-size 39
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


def load_records(input_dir: Path) -> list[dict]:
    records = []
    for split in SPLITS:
        coco = json.loads((input_dir / split / "annotations" / "annotations.json").read_text())
        for img in coco["images"]:
            records.append(
                {
                    "split": split,
                    "image_id": img["id"],
                    "file_name": img["file_name"],
                    "path": input_dir / split / "images" / img["file_name"],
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


def inspect_cluster(records: list[dict], members: list[int], cluster_id: int) -> None:
    members = sorted(members, key=lambda i: records[i]["path"].stat().st_mtime)
    size = len(members)
    pick_idx = [0, size // 4, size // 2, (3 * size) // 4, size - 1]
    pick_idx = sorted(set(pick_idx))

    hashes = [records[i]["phash"] for i in members]
    dists = []
    for a in range(len(hashes)):
        for b in range(a + 1, len(hashes)):
            dists.append(hashes[a] - hashes[b])

    mtimes = sorted(records[i]["path"].stat().st_mtime for i in members)
    split_breakdown = defaultdict(int)
    for i in members:
        split_breakdown[records[i]["split"]] += 1

    print(f"\n=== CLUSTER #{cluster_id}  size={size} ===")
    print(f"Split breakdown : {dict(split_breakdown)}")
    if dists:
        print(
            f"Pairwise hamming: min={min(dists)} max={max(dists)} "
            f"mean={statistics.mean(dists):.2f}"
        )
    print(
        f"mtime range     : {mtimes[0]:.0f} → {mtimes[-1]:.0f}  "
        f"(span {mtimes[-1] - mtimes[0]:.0f}s)"
    )
    print("Representative frames:")
    for label, k in zip(["first", "25%", "50%", "75%", "last"], pick_idx[: len(pick_idx)]):
        rec = records[members[k]]
        print(f"  [{label:>5}] {rec['split']:>5}/{rec['file_name']}")
        print(f"          {rec['path']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--min-size", type=int, default=39)
    args = ap.parse_args()

    records = load_records(args.input)
    hash_all(records)
    clusters = cluster(records, args.threshold)

    big = [(ci, m) for ci, m in enumerate(clusters) if len(m) >= args.min_size]
    print(f"\n{len(big)} clusters with size >= {args.min_size}")
    for ci, members in big:
        inspect_cluster(records, members, ci)


if __name__ == "__main__":
    main()
