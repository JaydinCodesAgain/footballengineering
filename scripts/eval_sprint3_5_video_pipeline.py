"""End-to-end temporal video benchmark: Baseline YOLO11s vs. dual-model (YOLO11s + Sprint 3.5 ball).

Runs full-frame detection + `filter_ball_candidates` + `KalmanBallTracker` + Kalman-guided
`detect_ball_in_roi(upscale_factor=2.0)` on a video clip and reports:
  - Direct observed ball coverage (%)
  - ROI-recovered observations
  - Tracked (observed + coasted/predicted) ball coverage (%)
  - Longest consecutive missing gap
  - End-to-end FPS
  - Optional GT Precision / Recall / F1 on frames overlapping verified YOLO validation labels.

Works identically on local CPU (`--device cpu`) or Kaggle GPU (`--device 0`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import BallTrackingConfig, DetectionConfig
from src.detection.detector import FootballDetector
from src.possession.ball_tracker import KalmanBallTracker, filter_ball_candidates
from src.schemas import BallObservationMode


def load_gt_by_frame_number(
    val_lbl_dir: Optional[Path],
    frame_shape: Tuple[int, int],
    prefix: str = "man_utd_4_4_aston_villa_highlights",
) -> Dict[int, List[Tuple[float, float, float, float]]]:
    if val_lbl_dir is None or not val_lbl_dir.is_dir():
        return {}
    fh, fw = frame_shape
    out: Dict[int, List[Tuple[float, float, float, float]]] = {}
    pat = re.compile(rf"^{re.escape(prefix)}_frame_(\d+)\.txt$")
    for p in sorted(val_lbl_dir.glob("*.txt")):
        m = pat.match(p.name)
        if not m:
            continue
        fno = int(m.group(1))
        boxes: List[Tuple[float, float, float, float]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                _, xc, yc, bw, bh = map(float, parts)
                boxes.append(
                    (
                        (xc - bw / 2.0) * fw,
                        (yc - bh / 2.0) * fh,
                        (xc + bw / 2.0) * fw,
                        (yc + bh / 2.0) * fh,
                    )
                )
        out[fno] = boxes
    return out


def run_temporal_pass(
    label: str,
    video_path: Path,
    det_cfg: DetectionConfig,
    track_cfg: BallTrackingConfig,
    device: str,
    start_frame: int,
    max_frames: int,
    stride: int,
    roi_upscale: float,
    gt_by_frame: Dict[int, List[Tuple[float, float, float, float]]],
) -> Dict[str, Any]:
    detector = FootballDetector(det_cfg, device=device)
    tracker = KalmanBallTracker(track_cfg)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    processed = 0
    observed = 0
    roi_recovered = 0
    predicted = 0
    missing = 0
    curr_miss = 0
    max_miss = 0

    gt_eval_frames = 0
    gt_tp = gt_fp = gt_fn = 0

    t0 = time.perf_counter()
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_idx = start_frame
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if (frame_idx - start_frame) % stride != 0:
                frame_idx += 1
                continue

            ts = round(frame_idx / fps, 3)
            dets = detector.detect_frame(frame, frame_number=frame_idx, timestamp=ts)
            players = [d for d in dets if d.class_name == "player"]
            raw_balls = [d for d in dets if d.class_name == "ball"]

            pred_pos = tracker.get_predicted_position()
            balls = filter_ball_candidates(
                raw_balls,
                players,
                frame.shape[:2],
                blacklisted_zones=getattr(tracker, "_blacklisted_zone_entries", None),
                frame_bgr=frame,
                predicted_pos=pred_pos,
                filter_crowd_horizon=True,
            )
            source = "full_frame"

            # Kalman-guided zoomed ROI recovery when full-frame misses
            if not balls and det_cfg.enable_roi_ball_search:
                roi = tracker.get_predicted_search_roi(frame.shape[:2], roi_size=det_cfg.roi_size_px)
                if roi is not None:
                    roi_raw = detector.detect_ball_in_roi(
                        frame,
                        roi,
                        frame_number=frame_idx,
                        timestamp=ts,
                        conf_threshold=det_cfg.roi_conf_threshold,
                        upscale_factor=roi_upscale,
                    )
                    balls = filter_ball_candidates(
                        roi_raw,
                        players,
                        frame.shape[:2],
                        blacklisted_zones=getattr(tracker, "_blacklisted_zone_entries", None),
                        frame_bgr=frame,
                        predicted_pos=pred_pos,
                        filter_crowd_horizon=True,
                    )
                    if balls:
                        source = "kalman_roi"

            rec = tracker.step(
                frame_number=frame_idx,
                timestamp=ts,
                ball_candidates=balls,
                frame_bgr=frame,
                detection_source=source,
                player_detections=players,
            )

            processed += 1
            if rec.is_observed:
                observed += 1
                if source == "kalman_roi":
                    roi_recovered += 1
                curr_miss = 0
            elif rec.is_interpolated:
                predicted += 1
                curr_miss = 0
            else:
                missing += 1
                curr_miss += 1
                max_miss = max(max_miss, curr_miss)

            if frame_idx in gt_by_frame:
                gt_eval_frames += 1
                gts = gt_by_frame[frame_idx]
                has_pred = rec.center_x is not None and rec.center_y is not None
                if has_pred:
                    matched = any(
                        math.hypot(float(rec.center_x) - (g[0] + g[2]) / 2.0, float(rec.center_y) - (g[1] + g[3]) / 2.0) <= 25.0
                        for g in gts
                    )
                    if matched:
                        gt_tp += 1
                    else:
                        gt_fp += 1
                        if gts:
                            gt_fn += 1
                else:
                    gt_fn += len(gts)

            frame_idx += 1
    finally:
        cap.release()

    elapsed = max(1e-6, time.perf_counter() - t0)
    tracked = observed + predicted
    gt_p = gt_tp / (gt_tp + gt_fp) if (gt_tp + gt_fp) else None
    gt_r = gt_tp / (gt_tp + gt_fn) if (gt_tp + gt_fn) else None
    gt_f1 = (2 * gt_p * gt_r / (gt_p + gt_r)) if (gt_p and gt_r and (gt_p + gt_r) > 0) else None

    result = {
        "label": label,
        "frames_processed": processed,
        "observed_frames": observed,
        "observed_pct": round(100.0 * observed / max(1, processed), 2),
        "roi_recovered_frames": roi_recovered,
        "predicted_frames": predicted,
        "tracked_frames": tracked,
        "tracked_pct": round(100.0 * tracked / max(1, processed), 2),
        "missing_frames": missing,
        "max_missing_gap": max_miss,
        "fps": round(processed / elapsed, 2),
        "ms_per_frame": round(1000.0 * elapsed / max(1, processed), 1),
        "gt_overlap": {
            "frames": gt_eval_frames,
            "tp": gt_tp,
            "fp": gt_fp,
            "fn": gt_fn,
            "precision": round(gt_p, 4) if gt_p is not None else None,
            "recall": round(gt_r, 4) if gt_r is not None else None,
            "f1": round(gt_f1, 4) if gt_f1 is not None else None,
        },
    }
    print(
        f"[{label}] {processed} frames | Obs={result['observed_pct']:.1f}% (ROI+{roi_recovered}) | "
        f"Tracked={result['tracked_pct']:.1f}% | MaxGap={max_miss} | {result['fps']:.2f} FPS "
        f"({result['ms_per_frame']:.1f} ms/f)"
    )
    if gt_eval_frames > 0:
        print(
            f"   GT overlap ({gt_eval_frames} f): TP={gt_tp} FP={gt_fp} FN={gt_fn} "
            f"P={gt_p*100 if gt_p else 0:.1f}% R={gt_r*100 if gt_r else 0:.1f}% F1={gt_f1 if gt_f1 else 0:.3f}"
        )
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Temporal video benchmark for Sprint 3.5 ball detector.")
    p.add_argument("--video", default="data/Man Utd 4-4 Aston Villa _ Highlights.mp4")
    p.add_argument("--baseline-weights", default="yolo11s.pt")
    p.add_argument("--candidate-weights", default="outputs/sprint3_5/weights/best_v4.pt")
    p.add_argument("--val-labels", default="data/sprint3_5_ball_yolo/labels/val")
    p.add_argument("--device", default="0")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--roi-upscale", type=float, default=2.0)
    p.add_argument("--output-json", default="outputs/sprint3_5/video_pipeline_comparison_v4.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    cap = cv2.VideoCapture(str(video_path))
    ok, sample_frm = cap.read()
    cap.release()
    if not ok or sample_frm is None:
        raise RuntimeError(f"Failed to read first frame from {video_path}")
    gt_map = load_gt_by_frame_number(Path(args.val_labels), sample_frm.shape[:2])

    base_det = DetectionConfig(
        model_name=args.baseline_weights,
        ball_model_name=None,
        imgsz=args.imgsz,
        person_conf=0.40,
        ball_conf=0.20,
        roi_conf_threshold=0.14,
        enable_roi_ball_search=True,
    )
    base_track = BallTrackingConfig()

    cand_det = DetectionConfig(
        model_name=args.baseline_weights,
        ball_model_name=args.candidate_weights,
        ball_model_class_id=0,
        imgsz=args.imgsz,
        person_conf=0.40,
        ball_conf=0.35,
        roi_conf_threshold=0.35,
        enable_roi_ball_search=True,
    )
    cand_track = BallTrackingConfig(init_high_conf_threshold=0.45)

    base_res = run_temporal_pass(
        "Baseline (yolo11s.pt + Kalman + ROI)",
        video_path,
        base_det,
        base_track,
        device=args.device,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        stride=args.stride,
        roi_upscale=args.roi_upscale,
        gt_by_frame=gt_map,
    )
    cand_res = run_temporal_pass(
        "Candidate (yolo11s.pt + best.pt@0.05 + Kalman + ROI)",
        video_path,
        cand_det,
        cand_track,
        device=args.device,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        stride=args.stride,
        roi_upscale=args.roi_upscale,
        gt_by_frame=gt_map,
    )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "video": str(video_path),
                "start_frame": args.start_frame,
                "max_frames": args.max_frames,
                "stride": args.stride,
                "device": args.device,
                "baseline": base_res,
                "candidate": cand_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved temporal comparison -> {out_path}")


if __name__ == "__main__":
    main()
