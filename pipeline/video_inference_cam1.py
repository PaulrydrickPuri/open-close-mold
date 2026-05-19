#!/usr/bin/env python3
"""Run molddetyolonearv1 over every cam1 video and write annotated mp4s.

One output per input video, same fps, mp4v codec. Boxes coloured by class.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL = Path("./model_v2_near.pt")
SRC_DIR = Path("./molddet 2")
OUT_DIR = Path("./model_v2/cam1_videos_out")
CONF = 0.25

VIDEOS = [
    "cam1-closedmold.avi",
    "cam1-closedmold2.avi",
    "cam1-moldopen.avi",
    "cam1-openmold2.avi",
    "cam1-openmold3.avi",
]

CLASS_NAMES = {0: "open_mold", 1: "close_mold", 2: "person"}
COLORS = {0: (0, 200, 255), 1: (255, 100, 0), 2: (0, 255, 0)}


def process(model: YOLO, src: Path, dst: Path) -> None:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        print(f"  FAILED to open {src.name}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst), fourcc, fps, (w, h))
    if not writer.isOpened():
        print(f"  FAILED to open writer for {dst}")
        cap.release()
        return

    print(f"  {src.name}: {w}x{h} @ {fps:.1f}fps, {total} frames")
    t0 = time.time()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        res = model.predict(frame, conf=CONF, verbose=False, imgsz=640)[0]
        for box, cls, conf in zip(
            res.boxes.xyxy.tolist(),
            res.boxes.cls.tolist(),
            res.boxes.conf.tolist(),
        ):
            x1, y1, x2, y2 = map(int, box)
            c = int(cls)
            color = COLORS[c]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
            label = f"{CLASS_NAMES[c]} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

        writer.write(frame)
        idx += 1
        if idx % 100 == 0 or idx == total:
            elapsed = time.time() - t0
            fps_proc = idx / elapsed if elapsed > 0 else 0
            eta = (total - idx) / fps_proc if fps_proc > 0 else 0
            print(f"    {idx}/{total}  {fps_proc:.1f} fps  ETA {eta:.0f}s")

    cap.release()
    writer.release()
    print(f"  -> {dst}  ({time.time() - t0:.0f}s)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    print(f"Model loaded. Output dir: {OUT_DIR}")

    for name in VIDEOS:
        src = SRC_DIR / name
        dst = OUT_DIR / (Path(name).stem + "_annotated.mp4")
        print(f"\n[{name}]")
        if not src.exists():
            print(f"  SKIP — not found: {src}")
            continue
        process(model, src, dst)

    print(f"\nAll done. mp4s in {OUT_DIR}")


if __name__ == "__main__":
    main()
