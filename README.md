# Mold-Cycle Detection — Dev Log

> YOLO26s object detection for an industrial molding press: detecting the
> `open_mold` / `close_mold` cycle state plus operator (`person`) presence
> from production CCTV footage.

---

## Project Overview

A multi-camera computer vision system for detecting mold-press cycle state
on an industrial production line. The model is trained on a curated subset
of real production frames (deduped + camera-angle filtered) and deployed
against the close-up camera ("cam1") to track production cycles and
operator presence.

This repo is a sanitized public dev log. It contains pipeline scripts,
config, and per-session writeups. It does **not** contain the dataset,
trained weights, or any production footage.

---

## Progress

| Date | Session | What Was Done |
|---|---|---|
| 2026-05-18 | [near-only-retrain-and-cam1-validation](sessions/2026-05-18_near-only-retrain-and-cam1-validation.md) | Diagnosed v1 duplicate-box failure, retrained v2 on cam1-only (NEAR-angle) frames, validated on 8.7k cam1 video frames |

---

## Dataset

| Item | Detail |
|---|---|
| Type | Object Detection |
| Source | Industrial CCTV (cam1, NEAR-angle only) |
| Total images (v2) | 341 (after phash dedup + camera-angle filter) |
| Split | 273 train / 34 val / 34 test (intra-cluster 80/10/10) |
| Classes | 3 — `open_mold`, `close_mold`, `person` |
| Format | YOLO (txt labels) |
| Train instances | 590 (open_mold: 164, close_mold: 109, person: 317) |

---

## Model

| Item | Detail |
|---|---|
| Architecture | YOLO26s |
| Optimizer | MuSGD (lr0=0.001, momentum=0.937) |
| Task | Object Detection |
| Status | v2 trained — passing cam1 validation, gated to cam1 deployment only |
| Platform | Ultralytics HUB (cloud training) |

### v2 Validation Metrics (val set, n=34 images, 73 instances)

| Class | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.909 | 0.861 | 0.912 | 0.599 |
| open_mold | 0.782 | 0.789 | 0.799 | 0.440 |
| close_mold | 0.972 | 0.867 | 0.945 | 0.574 |
| person | 0.973 | 0.926 | 0.992 | 0.783 |

### v2 Real-Video Sanity Check (cam1 production footage, 8,709 frames)

| Signal | Value |
|---|---|
| Mold detected (any class) | 96.4% of frames |
| Person detected | 96.8% of frames |
| Multi-mold frames (duplicate-box rate) | 1.6% — v1 failure mode resolved |
| Steady-state close_mold agreement | 99.8% (one 145s clip) |
| Steady-state open_mold agreement | 100.0% (one 91s clip) |

---

## Class Map

| ID | Class | Notes |
|---|---|---|
| 0 | open_mold | Mold press in open state |
| 1 | close_mold | Mold press in closed state |
| 2 | person | Operator presence |

---

## Key Files

| File | Purpose |
|---|---|
| `sessions/` | Per-session dev log entries |
| `pipeline/` | All training & evaluation scripts |
| `configs/train_config_v2_near.json` | Sanitized YOLO26s/MuSGD training config |
| `PROGRESS.md` | Session index |

### Pipeline scripts

| Script | What it does |
|---|---|
| `inspect_camera_angles.py` | Classifies images as NEAR vs FAR by median mold bbox area |
| `inspect_clusters.py` | Reports phash-cluster sizes for dedup planning |
| `dedup_resplit.py` | Full-dataset phash dedup + 80/10/10 split |
| `dedup_near_only.py` | NEAR-camera-only dedup + intra-cluster frame splitting |
| `coco_to_yolo.py` | Converts COCO JSON annotations to YOLO txt format |
| `verify_coco.py` | Validates COCO annotation integrity |
| `audit_train_labels.py` | Audits train labels for the split-assembly mislabel pattern |
| `fp_audit.py` | Buckets val predictions into correct / hallucination / misclass |
| `fp_breakdown.py` | Breaks down hallucinations: near-miss vs duplicate-box |
| `run_val.py` | Runs ultralytics val with save_json + variable NMS IoU |
| `test_cam_sop.py` | Inference sanity check on canonical SOP frames |
| `video_inference_cam1.py` | Annotated mp4 generation for full cam1 videos |
| `video_inference_stats.py` | Per-frame state stats over cam1 videos |

---

## Tech Stack

- Python 3.12
- Ultralytics 8.4 (YOLO26)
- PyTorch 2.11 + CUDA / MPS
- OpenCV (frame I/O + overlay)
- imagehash (phash dedup)

---

## Next Steps

- [ ] Production cam11 support — current v2 has zero cam11 mold coverage
      (excluded by NEAR-angle filter). Decide whether to train a separate
      cam11 model or fold it into v3.
- [ ] Confidence-floor tuning on close_mold (mean conf ~0.55 — correct
      but low)
- [ ] Cycle-state temporal smoothing on the deployment side (state
      transitions should be voted across N consecutive frames)

---

*This repo is a personal dev log. Generated with
[session-github-journal](https://github.com/PaulrydrickPuri) — Claude Code skill.*
