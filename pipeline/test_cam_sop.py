#!/usr/bin/env python3
"""Run molddetyolonearv1 on the cam1/cam11 SOP raw frames.

For each raw frame, runs the model, then writes an annotated PNG whose
filename encodes the predicted mold class so you can eyeball whether
the model agrees with the SOP label.

Output naming:
    <cam>__gt-<open|closed>__pred-<openmold|closemold|none>__conf-<NN>.png
"""
from __future__ import annotations

from pathlib import Path

import cv2
from ultralytics import YOLO

MODEL = Path("./model_v2_near.pt")
OUT_DIR = Path("./model_v2/cam_sop_test")
CONF = 0.25

INPUTS = [
    ("cam1",  "open",   "./cam1/open/raw.png"),
    ("cam1",  "closed", "./cam1/closed/raw image.png"),
    ("cam11", "open",   "./cam11/open/raw.png"),
    ("cam11", "closed", "./cam11/close/raw.png"),
]

CLASS_NAMES = {0: "openmold", 1: "closemold", 2: "person"}
COLORS = {0: (0, 200, 255), 1: (255, 100, 0), 2: (0, 255, 0)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))

    print(f"{'cam':<6}{'gt':<8}{'pred_mold':<12}{'conf':<7}{'n_boxes':<8}{'details'}")
    print("-" * 80)

    for cam, gt, src in INPUTS:
        img = cv2.imread(src)
        if img is None:
            print(f"{cam:<6}{gt:<8}MISSING {src}")
            continue

        res = model.predict(src, conf=CONF, verbose=False)[0]
        boxes = list(zip(
            res.boxes.xyxy.tolist(),
            res.boxes.cls.tolist(),
            res.boxes.conf.tolist(),
        ))

        mold = [(b, int(c), cf) for b, c, cf in boxes if int(c) in (0, 1)]
        mold.sort(key=lambda x: -x[2])
        pred_mold = CLASS_NAMES[mold[0][1]] if mold else "none"
        top_conf = mold[0][2] if mold else 0.0

        details = ", ".join(f"{CLASS_NAMES[int(c)]}={cf:.2f}" for _, c, cf in boxes) or "(no detections)"
        print(f"{cam:<6}{gt:<8}{pred_mold:<12}{top_conf:<7.2f}{len(boxes):<8}{details}")

        canvas = img.copy()
        for (x1, y1, x2, y2), c, cf in boxes:
            c = int(c)
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            color = COLORS[c]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
            cv2.putText(canvas, f"{CLASS_NAMES[c]} {cf:.2f}", (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        name = f"{cam}__gt-{gt}__pred-{pred_mold}__conf-{int(top_conf*100):02d}.png"
        cv2.imwrite(str(OUT_DIR / name), canvas)

    print(f"\nWrote annotated outputs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
