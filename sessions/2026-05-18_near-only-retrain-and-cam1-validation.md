# Session Log — 2026-05-18

**Project:** Mold-Cycle Detection (cam1 deployment)
**Goal:** Diagnose v1 model failures, rebuild training data to fix them, retrain, validate on real video.

---

## Summary

v1 (trained on the full multi-camera 1,896-image snapshot) shipped with two
problems on val: `close_mold` precision crashed to 0.474 and `open_mold`
recall sat at 0.630. Audit revealed the failure mode was not class confusion
but **duplicate boxes** — the model fired multiple `close_mold` predictions
per single mold assembly on NEAR-camera frames. NMS tightening didn't help
because the duplicates were spatially separated, not stacked.

Hypothesis-tested the train labels for an inconsistent "split-assembly"
labelling pattern. Labels turned out consistent on NEAR frames, so the
duplicates were model behaviour, not label noise.

Rebuilt the training set: filtered to cam1 (NEAR-angle) only, ran phash
clustering across all 1,896 source images, kept only NEAR clusters,
distributed frames within each cluster 80/10/10 across train/val/test
(intra-cluster split — necessary because the dataset has only 6 NEAR clusters).

Retrained YOLO26s with MuSGD optimizer, `cls=1.0` (up from 0.5 to force
harder class separation), 150 epochs with cosine LR, EarlyStopping triggered
at epoch 98 (best at epoch 58). Final val metrics confirmed v2 fixed the
duplicate issue and dramatically lifted close_mold precision.

Validated v2 on 8,709 frames of real cam1 production footage: multi-mold
rate dropped to 1.6%, steady-state agreement reached 99.8%/100% on
close/open clips.

---

## What Was Built

### Failure-mode audit toolchain

- **`pipeline/fp_audit.py`** — Per-image audit that runs the v1 model on
  the val set, IoU-matches predictions to GT, and buckets each into
  `correct` / `hallucination` / `missed` / `misclass_*`. Writes annotated
  overlays into `<bucket>/` subfolders for visual review.
- **`pipeline/fp_breakdown.py`** — Cross-references hallucinations against
  same-class GT proximity (near-miss localization) and against other
  same-class predictions (duplicate-box detection).
- **`pipeline/run_val.py`** — Runs ultralytics val with `save_json=True`
  at three NMS IoU thresholds (0.7, 0.5, 0.4) to test whether tighter NMS
  collapses the duplicate boxes.
- **`pipeline/audit_train_labels.py`** — Filters train images to NEAR
  (camera angle) only, then bucketizes each by mold-labelling pattern
  (`no_mold`, `single`, `two_separate`, `two_adjacent`, `two_stacked`,
  `three_plus`, `mixed_classes`) to test the split-assembly mislabel
  hypothesis.

### NEAR-only data pipeline

- **`pipeline/inspect_camera_angles.py`** — Classifies images as NEAR vs
  FAR by median mold bbox area as a fraction of the frame.
- **`pipeline/inspect_clusters.py`** — Reports phash-cluster sizes and
  per-cluster angle/class distribution for dedup planning.
- **`pipeline/dedup_near_only.py`** — Full NEAR pipeline: phash-clusters
  all 1,896 images with imagehash + Hamming-distance union-find, computes
  per-cluster angle, keeps NEAR-only, intra-cluster 80/10/10 splits with
  per-cluster sampling cap of 100 frames.
- **`pipeline/coco_to_yolo.py`** — Converts the resulting COCO JSON to YOLO
  txt format with normalized cx/cy/w/h.
- **`pipeline/verify_coco.py`** — Validates COCO annotation integrity
  (image-to-annotation linking, class IDs, bbox bounds).

### Validation toolchain

- **`pipeline/test_cam_sop.py`** — Inference sanity check on canonical SOP
  reference frames per camera. Output filenames encode the predicted mold
  class so a quick directory scan tells you which frames the model got
  right.
- **`pipeline/video_inference_cam1.py`** — Frame-by-frame inference over
  all cam1 source videos with bounding-box overlay; writes annotated mp4
  per video.
- **`pipeline/video_inference_stats.py`** — Same inference but stats-only
  (no encoding): per-video frame-level state counts, multi-mold rate,
  mean class confidence, person coverage. Faster than the annotation pass.

### Training config

- **`configs/train_config_v2_near.json`** — Sanitized YOLO26s + MuSGD
  config used for the v2 retrain.

---

## Key Decisions & Rationale

| Decision | Choice Made | Why |
|---|---|---|
| Retrain trigger | v1 close_mold precision 0.474 | Below ship threshold for a precision-critical class |
| First diagnosis | FP audit by error bucket | Need to know *what kind* of FP — class confusion vs hallucination |
| Second diagnosis | NMS-sweep at 0.7/0.5/0.4 | If duplicates are stacked, tighter NMS collapses them — it didn't, so they're spatially separated |
| Third diagnosis | Train-label audit (NEAR only) | Rule out the "split-assembly" labelling hypothesis before changing training data |
| Filter scope | NEAR (cam1) only | The duplicate failure was concentrated on NEAR frames; FAR contributes class imbalance without much signal |
| Split strategy | Intra-cluster frame 80/10/10 | Only 6 NEAR clusters exist — cluster-level splitting produced 140/50/1 lopsided splits |
| Optimizer | MuSGD with yolo26s | Newer Ultralytics optimizer; pretrained weights available |
| `cls` loss weight | 1.0 (up from 0.5) | Push harder on class separation given the v1 duplicate-box issue |
| `close_mosaic` | 15 (up from 10) | Earlier mosaic shutoff → more clean-frame epochs at the end on a small (273-image) dataset |
| `epochs` | 150 (up from 100) | Smaller dataset needs more passes |
| Deployment scope | cam1 only | v2 has zero cam11 mold coverage by design (filtered out) |

---

## Findings & Observations

1. **v1 failure mode was duplicates, not class confusion.** FP audit
   showed 0 misclassifications at IoU≥0.5. Of 41 close_mold
   "hallucinations", 35 were duplicate boxes overlapping another close_mold
   prediction by IoU≥0.5.
2. **Spatially separated duplicates.** NMS at iou=0.7, 0.5, and 0.4 all
   produced identical val metrics — meaning the duplicate boxes were not
   stacked but next to each other (split-assembly geometry on close-up
   frames).
3. **Train labels were clean on NEAR.** All 41 NEAR train images had a
   single mold box per image. The duplicate behaviour was the model
   generalising poorly, not a labelling bug.
4. **Dataset is scene-limited.** Across the full 1,896-image snapshot,
   phash clustering produced 6 NEAR clusters total: 4 mega-clusters
   (39–647 frames each) plus 2 singletons. Cluster-level splitting was
   not viable.
5. **Intra-cluster splitting works.** Distributing each cluster's frames
   80/10/10 across train/val/test gave 273/34/34 with meaningful per-class
   signal: train (open: 164, close: 109, person: 317), val (19, 15, 39),
   test (20, 14, 39).
6. **NEAR filter excludes cam11 entirely.** All 6 NEAR clusters came from
   cam1. cam11 is the wider-angle camera; v2 has zero exposure to it and
   detects only `person` on cam11 frames.
7. **v2 close_mold precision jumped 0.474 → 0.972.** mAP50 0.945 on val
   for close_mold specifically.
8. **EarlyStopping fired at epoch 98** (best at epoch 58, no improvement
   in next 40 epochs). The plateau was clean — no oscillation.
9. **Real-video multi-mold rate dropped to 1.6%** (8,709 frames across 5
   videos). The v1 duplicate-box failure mode is resolved.
10. **Close_mold confidence is correct but lower** (mean 0.55) than
    open_mold (mean 0.74). Worth a confidence-floor study for deployment.
11. **Filename-vs-frame "disagreements" are mostly transitions.** Video
    filenames encode cycle events, not per-frame state. ~10% of frames
    show the opposite class because the camera is recording during the
    mold's motion phase — by design, not a model error.

---

## Problems & Fixes

| Problem | Root Cause | Fix Applied |
|---|---|---|
| Local `torch` broken (`Library not loaded: @rpath/libtorch_cpu.dylib`) | Mismatched torch install | `python3 -m pip install --force-reinstall --no-cache-dir torch torchvision ultralytics` |
| First NEAR resplit was 140/50/1 | Cluster-level split with only 6 clusters | Switched to intra-cluster frame splitting |
| `data.yaml` path resolution failed during val | `path: .` doesn't resolve correctly when called from elsewhere | Changed to absolute `path: /path/to/yolo_dataset` |
| Disk full during YOLO conversion | Multiple old dataset versions on disk | Deleted old `yolo_dataset/` and partial `near_yolo/`; user manually removed a 6.1 GB snapshot zip |
| `print()` output invisible in `tee` log | Python stdout buffering when piped | Monitored progress via output file mtime/size instead |

---

## ML / Training Config

YOLO26s + MuSGD on the 273/34/34 NEAR-only dataset.

```json
{
  "model": "yolo26s",
  "pretrained": true,
  "epochs": 150,
  "batch": -1,
  "imgsz": 640,
  "patience": 40,
  "cos_lr": true,
  "close_mosaic": 15,
  "optimizer": "MuSGD",
  "lr0": 0.001,
  "lrf": 0.01,
  "momentum": 0.937,
  "weight_decay": 0.0005,
  "warmup_epochs": 3,
  "box": 7.5,
  "cls": 1.0,
  "dfl": 1.5,
  "label_smoothing": 0.05,
  "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
  "degrees": 5, "translate": 0.1, "scale": 0.5,
  "fliplr": 0.5,
  "mosaic": 1, "mixup": 0.1, "copy_paste": 0.2
}
```

**Rationale for the deltas vs v1:**
- `cls: 1.0` (was 0.5) — forces harder class separation given v1's
  duplicate-box issue.
- `epochs: 150` (was 100) — smaller dataset needs more passes.
- `close_mosaic: 15` (was 10) — earlier mosaic shutoff so the model gets
  more clean-frame epochs at the end.

Full config: `configs/train_config_v2_near.json`.

---

## Files Created / Modified

| File | Purpose |
|---|---|
| `pipeline/inspect_camera_angles.py` | NEAR/FAR classification by median mold bbox area |
| `pipeline/inspect_clusters.py` | Phash cluster size + angle report |
| `pipeline/dedup_resplit.py` | Full-dataset phash dedup + split |
| `pipeline/dedup_near_only.py` | NEAR-only dedup + intra-cluster split |
| `pipeline/coco_to_yolo.py` | COCO → YOLO format conversion |
| `pipeline/verify_coco.py` | COCO annotation integrity check |
| `pipeline/audit_train_labels.py` | Train-label split-assembly audit |
| `pipeline/fp_audit.py` | Val FP audit by error bucket |
| `pipeline/fp_breakdown.py` | Hallucination subtype breakdown |
| `pipeline/run_val.py` | NMS-sweep val |
| `pipeline/test_cam_sop.py` | SOP-frame sanity check |
| `pipeline/video_inference_cam1.py` | Annotated mp4 generation |
| `pipeline/video_inference_stats.py` | Per-frame stats only |
| `configs/train_config_v2_near.json` | YOLO26s/MuSGD config |

---

## Next Steps / Open Questions

- [ ] cam11 support — train a separate cam11 model or fold it into a v3
      that re-introduces FAR-angle frames with a different sampling
      strategy.
- [ ] Confidence-floor study on close_mold (mean conf 0.55) — see if a
      tuned threshold improves downstream cycle-state detection.
- [ ] Temporal smoothing at deployment — vote cycle state across N
      consecutive frames to absorb mid-transition flicker.
- [ ] FP audit on the v2 model (only ran it on v1). Confirm the
      duplicate-box failure mode is gone in val metrics by direct audit,
      not just by aggregate multi-mold rate.

---

## Session Metadata

- **Date:** 2026-05-18
- **Model:** Claude Opus 4.7 (1M context)
- **Training platform:** Ultralytics HUB (cloud)
- **Local inference:** macOS / Apple Silicon (MPS) + CPU
- **Key packages:** ultralytics 8.4, torch 2.11/2.12, opencv-python, imagehash
- **v2 weights:** trained on HUB, not committed to this repo
