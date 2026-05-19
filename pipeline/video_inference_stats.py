#!/usr/bin/env python3
"""Re-run inference on cam1 videos for stats only (no encoding).

For each video, the filename encodes the expected state (openmold/closedmold).
We measure how often the model's mold detection agrees with the filename.

Per-frame logic:
    - "mold frame state" = class of the highest-conf mold detection in the frame
      (open_mold | close_mold | none)
    - expected state from filename: open_mold for *openmold*/*moldopen*, close_mold for *closedmold*
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL = Path("./model_v2_near.pt")
SRC_DIR = Path("./molddet 2")
OUT_JSON = Path("./model_v2/cam1_videos_out/stats.json")
CONF = 0.25

VIDEOS = [
    ("cam1-closedmold.avi",  "close_mold"),
    ("cam1-closedmold2.avi", "close_mold"),
    ("cam1-moldopen.avi",    "open_mold"),
    ("cam1-openmold2.avi",   "open_mold"),
    ("cam1-openmold3.avi",   "open_mold"),
]

CLASS_NAMES = {0: "open_mold", 1: "close_mold", 2: "person"}


def process(model: YOLO, src: Path, expected: str) -> dict:
    cap = cv2.VideoCapture(str(src))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0

    frame_state = Counter()      # frame-level mold state: open_mold / close_mold / none
    box_counts = Counter()       # total boxes per class across all frames
    mold_confs = {"open_mold": [], "close_mold": []}
    frames_with_person = 0
    multi_mold_frames = 0
    idx = 0
    t0 = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1

        res = model.predict(frame, conf=CONF, verbose=False, imgsz=640)[0]
        molds = []
        has_person = False
        for cls, conf in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            c = int(cls)
            box_counts[CLASS_NAMES[c]] += 1
            if c in (0, 1):
                molds.append((c, float(conf)))
                mold_confs[CLASS_NAMES[c]].append(float(conf))
            elif c == 2:
                has_person = True

        if has_person:
            frames_with_person += 1
        if len(molds) >= 2:
            multi_mold_frames += 1
        if not molds:
            frame_state["none"] += 1
        else:
            top_cls = max(molds, key=lambda x: x[1])[0]
            frame_state[CLASS_NAMES[top_cls]] += 1

    cap.release()
    elapsed = time.time() - t0

    n = max(1, idx)
    agreement = frame_state[expected] / n
    disagreement = frame_state["open_mold" if expected == "close_mold" else "close_mold"] / n
    no_mold = frame_state["none"] / n

    return {
        "frames": idx,
        "fps_source": fps,
        "duration_s": idx / fps,
        "expected_state": expected,
        "elapsed_s": round(elapsed, 1),
        "frame_state_counts": dict(frame_state),
        "agreement_pct": round(agreement * 100, 1),
        "wrong_class_pct": round(disagreement * 100, 1),
        "no_mold_pct": round(no_mold * 100, 1),
        "box_counts_total": dict(box_counts),
        "frames_with_person_pct": round(frames_with_person / n * 100, 1),
        "multi_mold_frames_pct": round(multi_mold_frames / n * 100, 1),
        "mean_conf": {
            k: round(sum(v) / len(v), 3) if v else None
            for k, v in mold_confs.items()
        },
    }


def main() -> None:
    model = YOLO(str(MODEL))
    all_stats = {}
    total_frames = 0
    total_correct = 0
    total_wrong = 0
    total_none = 0

    for name, expected in VIDEOS:
        src = SRC_DIR / name
        if not src.exists():
            print(f"SKIP {name}")
            continue
        print(f"\n[{name}]  expected={expected}")
        s = process(model, src, expected)
        all_stats[name] = s
        print(f"  frames={s['frames']}, agree={s['agreement_pct']}%, wrong={s['wrong_class_pct']}%, none={s['no_mold_pct']}%, person={s['frames_with_person_pct']}%, multi-mold={s['multi_mold_frames_pct']}%")
        print(f"  mean conf: {s['mean_conf']}")
        print(f"  elapsed: {s['elapsed_s']}s")

        total_frames += s["frames"]
        total_correct += s["frame_state_counts"].get(expected, 0)
        wrong_key = "open_mold" if expected == "close_mold" else "close_mold"
        total_wrong += s["frame_state_counts"].get(wrong_key, 0)
        total_none += s["frame_state_counts"].get("none", 0)

    overall = {
        "total_frames": total_frames,
        "overall_agreement_pct": round(total_correct / max(1, total_frames) * 100, 1),
        "overall_wrong_class_pct": round(total_wrong / max(1, total_frames) * 100, 1),
        "overall_no_mold_pct": round(total_none / max(1, total_frames) * 100, 1),
    }
    print("\n=== OVERALL ===")
    print(json.dumps(overall, indent=2))

    OUT_JSON.write_text(json.dumps({"per_video": all_stats, "overall": overall}, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
