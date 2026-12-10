"""Reproducible Sprint 3.5 head-to-head evaluation: Baseline YOLO11s vs. fine-tuned ball candidate.

Evaluates both models on the held-out validation split (`data/sprint3_5_ball_yolo/images/val`)
under identical conditions:
  1. Raw single-pass detector output (1280px)
  2. Pipeline-filtered output using `filter_ball_candidates` (pitch horizon, crowd/scoreboard,
     player-scale/torso, and appearance filters) with shared player detections.

Reports Precision, Recall, F1, FP/frame, and inference speed across confidence thresholds
for both 25px centre tolerance (project standard) and IoU >= 0.50, plus Ultralytics AP50.
Works identically on CPU (`--device cpu`) or Kaggle/local GPU (`--device 0`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.possession.ball_tracker import filter_ball_candidates
from src.schemas import DetectionRecord


DEFAULT_THRESHOLDS = (0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.35, 0.50)


def load_validation_samples(
    val_img_dir: Path,
    val_lbl_dir: Path,
) -> List[Tuple[Path, np.ndarray, List[Tuple[float, float, float, float]]]]:
    imgs = sorted(val_img_dir.glob("*.jpg")) + sorted(val_img_dir.glob("*.png"))
    samples: List[Tuple[Path, np.ndarray, List[Tuple[float, float, float, float]]]] = []
    for img_path in imgs:
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise RuntimeError(f"Failed to read validation image: {img_path}")
        h, w = frame.shape[:2]
        lbl_path = val_lbl_dir / f"{img_path.stem}.txt"
        gt_boxes: List[Tuple[float, float, float, float]] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    _, xc, yc, bw, bh = map(float, parts)
                    gt_boxes.append(
                        (
                            (xc - bw / 2.0) * w,
                            (yc - bh / 2.0) * h,
                            (xc + bw / 2.0) * w,
                            (yc + bh / 2.0) * h,
                        )
                    )
        samples.append((img_path, frame, gt_boxes))
    return samples


def compute_iou(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def center_distance(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    return math.hypot(
        (a[0] + a[2]) / 2.0 - (b[0] + b[2]) / 2.0,
        (a[1] + a[3]) / 2.0 - (b[1] + b[3]) / 2.0,
    )


def score_predictions(
    preds_per_frame: Sequence[Sequence[DetectionRecord]],
    gts_per_frame: Sequence[Sequence[Tuple[float, float, float, float]]],
    thresholds: Sequence[float],
    mode: str,
) -> List[Dict[str, Any]]:
    n_frames = len(gts_per_frame)
    rows: List[Dict[str, Any]] = []
    for cth in thresholds:
        tp = fp = fn = 0
        for preds, gts in zip(preds_per_frame, gts_per_frame):
            kept = [d for d in preds if float(d.confidence) >= cth]
            used = set()
            for det in kept:
                box = tuple(map(float, det.bbox))
                matched = False
                for gi, gt in enumerate(gts):
                    if gi in used:
                        continue
                    ok = (
                        compute_iou(box, gt) >= 0.50
                        if mode == "iou_050"
                        else center_distance(box, gt) <= 25.0
                    )
                    if ok:
                        used.add(gi)
                        matched = True
                        break
                if matched:
                    tp += 1
                else:
                    fp += 1
            fn += len(gts) - len(used)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        rows.append(
            {
                "conf_threshold": float(cth),
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "fp_per_frame": round(fp / max(1, n_frames), 4),
            }
        )
    return rows


def compute_ap(
    preds_per_frame: Sequence[Sequence[DetectionRecord]],
    gts_per_frame: Sequence[Sequence[Tuple[float, float, float, float]]],
    mode: str,
) -> float:
    """Compute standard VOC/COCO-style all-point interpolated AP across all predictions."""
    all_preds: List[Tuple[float, int, Tuple[float, float, float, float]]] = []
    total_gt = sum(len(g) for g in gts_per_frame)
    if total_gt == 0:
        return 0.0
    for fi, preds in enumerate(preds_per_frame):
        for det in preds:
            all_preds.append((float(det.confidence), fi, tuple(map(float, det.bbox))))
    all_preds.sort(key=lambda x: x[0], reverse=True)

    matched_gt = [set() for _ in gts_per_frame]
    tps = np.zeros(len(all_preds), dtype=np.float64)
    fps = np.zeros(len(all_preds), dtype=np.float64)
    for idx, (_, fi, box) in enumerate(all_preds):
        best_gi = -1
        best_score = -1.0
        for gi, gt in enumerate(gts_per_frame[fi]):
            if gi in matched_gt[fi]:
                continue
            if mode == "iou_050":
                sc = compute_iou(box, gt)
                if sc >= 0.50 and sc > best_score:
                    best_score = sc
                    best_gi = gi
            else:
                dist = center_distance(box, gt)
                if dist <= 25.0 and (25.0 - dist) > best_score:
                    best_score = 25.0 - dist
                    best_gi = gi
        if best_gi >= 0:
            matched_gt[fi].add(best_gi)
            tps[idx] = 1.0
        else:
            fps[idx] = 1.0

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    rec = cum_tp / float(total_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    i_change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[i_change + 1] - mrec[i_change]) * mpre[i_change + 1]))
    return round(ap, 4)


def run_single_model(
    weights: str,
    ball_class_id: int,
    samples: Sequence[Tuple[Path, np.ndarray, List[Tuple[float, float, float, float]]]],
    players_per_frame: Sequence[List[DetectionRecord]],
    imgsz: int,
    device: str,
    min_conf: float = 0.01,
    failure_output: Path | None = None,
    failure_confidence: float = 0.35,
) -> Dict[str, Any]:
    model = YOLO(weights)
    raw_preds: List[List[DetectionRecord]] = []
    filtered_preds: List[List[DetectionRecord]] = []
    gts = [s[2] for s in samples]

    t0 = time.perf_counter()
    for idx, (_, frame, _) in enumerate(samples):
        res = model.predict(
            frame,
            imgsz=imgsz,
            conf=min_conf,
            classes=[ball_class_id],
            device=device,
            verbose=False,
        )[0]
        frame_dets: List[DetectionRecord] = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            order = np.argsort(-confs)
            for oi in order:
                x1, y1, x2, y2 = xyxy[oi]
                frame_dets.append(
                    DetectionRecord(
                        frame_number=idx,
                        timestamp=float(idx),
                        class_id=ball_class_id,
                        class_name="ball",
                        bbox=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                        confidence=float(confs[oi]),
                        tracking_id=None,
                    )
                )
        raw_preds.append(frame_dets)

        kept = filter_ball_candidates(
            frame_dets,
            players_per_frame[idx],
            frame.shape[:2],
            frame_bgr=frame,
            predicted_pos=None,
            filter_crowd_horizon=True,
        )
        filtered_preds.append(kept)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(samples))

    def summarize(preds: Sequence[Sequence[DetectionRecord]]) -> Dict[str, Any]:
        c25 = score_predictions(preds, gts, DEFAULT_THRESHOLDS, "center_25px")
        i50 = score_predictions(preds, gts, DEFAULT_THRESHOLDS, "iou_050")
        best_c25 = max(c25, key=lambda r: (r["f1"], r["precision"]))
        best_i50 = max(i50, key=lambda r: (r["f1"], r["precision"]))
        return {
            "ap_center_25px": compute_ap(preds, gts, "center_25px"),
            "ap_iou_050": compute_ap(preds, gts, "iou_050"),
            "best_center_25px": best_c25,
            "best_iou_050": best_i50,
            "sweep_center_25px": c25,
            "sweep_iou_050": i50,
        }

    res = {
        "weights": weights,
        "ball_class_id": ball_class_id,
        "imgsz": imgsz,
        "device": device,
        "inference_ms_per_image": round(elapsed_ms, 2),
        "raw": summarize(raw_preds),
        "pipeline_filtered": summarize(filtered_preds),
    }
    if failure_output is not None:
        export_failure_review(failure_output, samples, filtered_preds, failure_confidence)

    return res


def extract_players(
    player_weights: str,
    samples: Sequence[Tuple[Path, np.ndarray, List[Tuple[float, float, float, float]]]],
    imgsz: int,
    device: str,
    person_conf: float = 0.40,
) -> List[List[DetectionRecord]]:
    model = YOLO(player_weights)
    out: List[List[DetectionRecord]] = []
    for idx, (_, frame, _) in enumerate(samples):
        res = model.predict(
            frame,
            imgsz=imgsz,
            conf=person_conf,
            classes=[0],
            device=device,
            verbose=False,
        )[0]
        players: List[DetectionRecord] = []
        if res.boxes is not None and len(res.boxes):
            for xyxy, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = xyxy
                players.append(
                    DetectionRecord(
                        frame_number=idx,
                        timestamp=float(idx),
                        class_id=0,
                        class_name="player",
                        bbox=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                        confidence=float(conf),
                        tracking_id=None,
                    )
                )
        out.append(players)
    return out


def match_predictions_to_ground_truth(
    preds: Sequence[DetectionRecord],
    gts: Sequence[Tuple[float, float, float, float]],
    confidence_threshold: float,
    center_tolerance_px: float = 25.0,
) -> tuple[list[DetectionRecord], list[Tuple[float, float, float, float]]]:
    """Return unmatched false positives and unmatched ground-truth misses."""
    used_gt: set[int] = set()
    false_positives: list[DetectionRecord] = []
    for pred in sorted(preds, key=lambda item: item.confidence, reverse=True):
        if pred.confidence < confidence_threshold:
            continue
        match_index = -1
        best_distance = float("inf")
        for gt_index, gt in enumerate(gts):
            if gt_index in used_gt:
                continue
            distance = center_distance(tuple(map(float, pred.bbox)), gt)
            if distance <= center_tolerance_px and distance < best_distance:
                match_index = gt_index
                best_distance = distance
        if match_index >= 0:
            used_gt.add(match_index)
        else:
            false_positives.append(pred)
    misses = [gt for index, gt in enumerate(gts) if index not in used_gt]
    return false_positives, misses


def export_failure_review(
    output_dir: Path,
    samples: Sequence[Tuple[Path, np.ndarray, List[Tuple[float, float, float, float]]]],
    predictions: Sequence[Sequence[DetectionRecord]],
    confidence_threshold: float,
) -> dict[str, Any]:
    """Write annotated false-positive/miss frames plus a machine-readable review manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_dir = output_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    totals = {"false_positive": 0, "miss": 0, "affected_frames": 0}
    for frame_index, ((source_path, frame, gts), preds) in enumerate(zip(samples, predictions)):
        fps, misses = match_predictions_to_ground_truth(preds, gts, confidence_threshold)
        if not fps and not misses:
            continue
        totals["affected_frames"] += 1
        totals["false_positive"] += len(fps)
        totals["miss"] += len(misses)
        canvas = frame.copy()
        for gt in gts:
            x1, y1, x2, y2 = map(int, gt)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for pred in fps:
            x1, y1, x2, y2 = map(int, pred.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(canvas, f"FP {pred.confidence:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        for pred in fps:
            rows.append({
                "kind": "false_positive", "frame_index": frame_index, "source": source_path.name,
                "confidence": round(float(pred.confidence), 4), "bbox": json.dumps(list(pred.bbox)),
                "gt_bbox": "", "category": "unreviewed",
            })
        for gt in misses:
            rows.append({
                "kind": "miss", "frame_index": frame_index, "source": source_path.name,
                "confidence": "", "bbox": "", "gt_bbox": json.dumps(list(map(float, gt))),
                "category": "unreviewed",
            })
        cv2.imwrite(str(frame_dir / f"{frame_index:04d}_{source_path.stem}.jpg"), canvas)

    csv_path = output_dir / "failure_review.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["kind", "frame_index", "source", "confidence", "bbox", "gt_bbox", "category"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "weights": "candidate",
        "confidence_threshold": confidence_threshold,
        "center_tolerance_px": 25.0,
        "totals": totals,
        "review_csv": str(csv_path),
        "frames_dir": str(frame_dir),
        "failures": rows,
    }
    (output_dir / "failure_review.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Head-to-head Sprint 3.5 ball validation benchmark.")
    p.add_argument("--val-images", default="data/sprint3_5_ball_yolo/images/val")
    p.add_argument("--val-labels", default="data/sprint3_5_ball_yolo/labels/val")
    p.add_argument("--baseline-weights", default="yolo11s.pt")
    p.add_argument("--candidate-weights", default="outputs/sprint3_5/weights/best_v4.pt")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output-json", default="outputs/sprint3_5/validation_head_to_head_v4.json")
    p.add_argument("--failure-output", type=Path, default=Path("outputs/sprint3_6/v4_failure_review"))
    p.add_argument("--failure-confidence", type=float, default=0.35)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_validation_samples(Path(args.val_images), Path(args.val_labels))
    total_gt = sum(len(s[2]) for s in samples)
    print(f"Loaded {len(samples)} validation frames with {total_gt} GT ball boxes.")

    print(f"Extracting shared player boxes with {args.baseline_weights} on {args.device}...")
    players = extract_players(args.baseline_weights, samples, imgsz=args.imgsz, device=args.device)

    print(f"Evaluating baseline ({args.baseline_weights}, COCO class 32)...")
    baseline_res = run_single_model(
        args.baseline_weights, 32, samples, players, imgsz=args.imgsz, device=args.device
    )

    print(f"Evaluating candidate ({args.candidate_weights}, ball class 0)...")
    candidate_res = run_single_model(
        args.candidate_weights, 0, samples, players, imgsz=args.imgsz, device=args.device,
        failure_output=args.failure_output,
        failure_confidence=args.failure_confidence,
    )

    report = {
        "validation_split": str(args.val_images),
        "num_frames": len(samples),
        "num_gt_boxes": total_gt,
        "imgsz": args.imgsz,
        "device": args.device,
        "baseline": baseline_res,
        "candidate": candidate_res,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {out_path}")

    for label, res in (("Baseline yolo11s.pt", baseline_res), ("Candidate best.pt", candidate_res)):
        print(f"\n=== {label} ({res['inference_ms_per_image']:.1f} ms/img) ===")
        for stage in ("raw", "pipeline_filtered"):
            s = res[stage]
            bc = s["best_center_25px"]
            bi = s["best_iou_050"]
            print(
                f"  [{stage}] AP@25px={s['ap_center_25px']*100:.2f}%  AP50={s['ap_iou_050']*100:.2f}% | "
                f"Best F1@25px={bc['f1']:.3f} (conf>={bc['conf_threshold']:.2f}, P={bc['precision']*100:.1f}%, "
                f"R={bc['recall']*100:.1f}%, FP/frm={bc['fp_per_frame']:.3f}) | "
                f"Best F1@IoU50={bi['f1']:.3f} (conf>={bi['conf_threshold']:.2f})"
            )


if __name__ == "__main__":
    main()
