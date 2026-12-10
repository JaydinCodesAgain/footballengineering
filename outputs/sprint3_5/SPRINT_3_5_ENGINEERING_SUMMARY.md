# Sprint 3.5 — PR #7 training-readiness fixes

## Current outcome

A first football-only YOLO11s ball detector candidate (`outputs/sprint3_5/weights/best.pt`) was trained on Kaggle GPU using the eligible manually reviewed, match-disjoint dataset (**307 manually verified frames** and **229 verified active-ball boxes**: **258 train images / 180 train boxes** and **49 validation images / 49 validation boxes**) with the configured `1280px`, `100`-epoch (`patience=20`), `lr0=0.001`, `cos_lr=True` schedule.

The existing 74-frame SoccerTrack benchmark remains unchanged: precision **79.41%**, recall **49.09%**, F1 **0.607**. No generalisation claim is made yet because an independently reviewed, untouched final-test match is still required.

### Head-to-head validation on the 49-frame held-out match (`man_utd_4_4_aston_villa_highlights`)

Reproducible comparison recorded in `outputs/sprint3_5/validation_head_to_head.json` via `python scripts/eval_sprint3_5_ball_comparison.py --device cpu` (both models evaluated at `imgsz=1280` on the exact same 49 validation frames / 49 GT boxes):

| Model & Stage | Operating Conf | Precision | Recall | F1 (`<=25px`) | AP (`<=25px`) | AP50 (IoU>=0.50) | Best F1 (IoU>=0.50) | FP / frame | CPU Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `yolo11s.pt` (raw, COCO ball) | `>=0.35` | 61.1% | 44.9% | 0.518 | 47.89% | 10.04% | 0.200 | 0.286 | 833.3 ms/img |
| Candidate `best.pt` (raw, ball) | `>=0.05` | 53.7% | 59.2% | 0.563 | 53.67% | 43.75% | 0.507 | 0.510 | 793.5 ms/img |
| Baseline `yolo11s.pt` + `filter_ball_candidates` | `>=0.25` | 59.6% | 57.1% | 0.583 | 53.98% | 10.48% | 0.206 | 0.388 | 833.3 ms/img |
| Candidate `best.pt` + `filter_ball_candidates` | `>=0.05` | **77.1%** | **55.1%** | **0.643** | **56.74%** | **45.23%** | **0.524** | **0.163** | **793.5 ms/img** |

Key findings:
- On the 49-frame held-out validation match, `best.pt` outperforms the COCO `yolo11s.pt` baseline in both raw (**0.563 vs 0.518 F1@25px**; **43.75% vs 10.04% AP50**) and pipeline-filtered (**0.643 vs 0.583 F1@25px**; **45.23% vs 10.48% AP50**) evaluations, while cutting false positives per frame by more than half (**0.163 vs 0.388**) and running slightly faster on CPU (**793.5 vs 833.3 ms/img**).
- Because training contained only 180 positive boxes (and 78 negative frames), `best.pt` confidence scores are compressed downward (`conf >= 0.05` is the optimal operating threshold rather than `0.25`).
- The baseline remains the production default until `best.pt` is validated end-to-end inside the full video tracking pipeline (with Kalman filtering) and evaluated on a genuinely untouched final-test match.

### Prior local hardware blocker (historical record)

The local NVIDIA driver reports an RTX 500 Ada (4 GB), but the installed PyTorch runtime reports `cuda_available=false` and zero CUDA devices. On 2026-11-24, a real CPU pilot was launched with `configs/sprint3_5_ball_training_cpu_pilot.yaml` (YOLO11s, 1280px, batch 1, 1 epoch) and reached 161.6 s/it (~11h 32m projected for 1 epoch) before being interrupted. Training was therefore executed on Kaggle GPU instead.

## PR fixes

- Export now validates every reviewed box in image space before normalization: `0 <= x1 < x2 <= width` and `0 <= y1 < y2 <= height`. It rejects negative, reversed, zero-area, and out-of-image boxes with match and frame context; it never clips labels.
- The gate now requires 300 reviewed frames, 100 active-ball boxes overall, and positive examples in **both** roles: at least 80 train and 20 validation. Unsupported splits, duplicate manifest sources, bad provenance, missing/corrupt images, invalid metadata, and invalid boxes block export.
- Normal preparation imports a reviewer CSV before writing anything, preserving CSV-only work. It refuses a changed frame selection. Destructive regeneration is available only with an explicit backup directory and exact confirmation phrase.
- The existing HTML reviewer now has zoom-aware native-pixel drawing, browser-progress save/restore, complete-CSV import, confirmed clearing, verified-negative support, and visible separation of dashed suggestions from manual boxes.
- The environment has the Ultralytics Python package and `yolo11s.pt`, but no `yolo` console executable. The repository launcher uses the Python API and is dry-run by default; `--execute` independently rechecks the reviewed-data gate.
- Added 40 unreviewed 3840×1504 SoccerTrack 132831 panoramic frames as train-only review context. The original 360 highlight frames remain unchanged. Total review workload is now 400 frames.

## Synthetic end-to-end proof

`test_yolo_export_requires_manual_match_disjoint_review` constructs one reviewed train image and one reviewed validation image, passes the manual-provenance and per-split-positive gates, exports a ball-only YOLO dataset, and checks the generated labels. It is a test fixture only and does not contribute to training readiness.

## Representativeness

`batch_representativeness_audit.json` records measurable dimensions, luminance summaries, and perceptual near-duplicate candidates. It does not guess whether a frame is a replay, close-up, transition, or contains a small football. Three sources remain 1280×720 highlights; the new SoccerTrack source is panoramic but previously inspected. A genuinely untouched, manually reviewed final test match is still required.

## Required next action

1. Wire `best.pt` (`conf=0.05`) as an opt-in ball-only detector inside the full video pipeline (with `filter_ball_candidates` + Kalman tracking) and benchmark end-to-end ball continuity and possession coverage on full clips (locally or on Kaggle GPU).
2. Review the 40 queued SoccerTrack 132831 panoramic frames and expand the training dataset (targeting 1,000+ diverse ball boxes) for v2 fine-tuning to improve recall and confidence calibration.
3. Evaluate the frozen candidate on an independently reviewed, untouched final-test match before promoting it to production default or making generalisation claims.
