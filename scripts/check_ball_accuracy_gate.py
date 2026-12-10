"""Fail-closed 90% promotion gate for independently evaluated raw-video matches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


REQUIRED_ROLES = {"final_test", "blind_test"}


def load_gate(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for key in ("evaluations", "minimum_precision", "minimum_recall", "minimum_f1"):
        if key not in config:
            raise ValueError(f"Accuracy gate config is missing '{key}'.")
    return config


def evaluate_gate(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    minimum_precision = float(config["minimum_precision"])
    minimum_recall = float(config["minimum_recall"])
    minimum_f1 = float(config["minimum_f1"])
    minimum_per_match_f1 = float(config.get("minimum_per_match_f1", minimum_f1 - 0.05))
    minimum_frames = int(config.get("minimum_total_frames", 500))
    minimum_matches = int(config.get("minimum_matches", 3))
    stage = str(config.get("stage", "pipeline_filtered"))
    rows: list[dict[str, Any]] = []
    blockers: list[str] = []
    pooled = {"tp": 0, "fp": 0, "fn": 0, "frames": 0}

    for entry in config["evaluations"]:
        if not isinstance(entry, dict):
            blockers.append("Every evaluation entry must be an object.")
            continue
        report_path = Path(str(entry.get("report", "")))
        if not report_path.is_absolute():
            report_path = project_root / report_path
        role = str(entry.get("role", "validation")).lower()
        match_id = str(entry.get("match_id", report_path.stem))
        if role not in REQUIRED_ROLES:
            blockers.append(f"{match_id}: role '{role}' is not eligible as an unseen final test.")
        if not report_path.is_file():
            blockers.append(f"{match_id}: report is missing: {report_path}")
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        candidate = report.get("candidate", {})
        metric = candidate.get(stage, {}).get("best_center_25px")
        if not metric:
            blockers.append(f"{match_id}: report has no candidate.{stage}.best_center_25px metrics.")
            continue
        tp, fp, fn = int(metric["tp"]), int(metric["fp"]), int(metric["fn"])
        frames = int(report.get("num_frames", tp + fp + fn))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        row = {
            "match_id": match_id,
            "role": role,
            "frames": frames,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "report": str(report_path),
        }
        rows.append(row)
        if role in REQUIRED_ROLES:
            pooled["tp"] += tp
            pooled["fp"] += fp
            pooled["fn"] += fn
            pooled["frames"] += frames
        if precision < minimum_precision:
            blockers.append(f"{match_id}: precision {precision:.4f} < {minimum_precision:.4f}.")
        if recall < minimum_recall:
            blockers.append(f"{match_id}: recall {recall:.4f} < {minimum_recall:.4f}.")
        if f1 < minimum_per_match_f1:
            blockers.append(f"{match_id}: F1 {f1:.4f} < per-match floor {minimum_per_match_f1:.4f}.")

    eligible_rows = [row for row in rows if row["role"] in REQUIRED_ROLES]
    if len(eligible_rows) < minimum_matches:
        blockers.append(f"Only {len(eligible_rows)}/{minimum_matches} eligible unseen matches configured.")
    eligible_frames = sum(row["frames"] for row in eligible_rows)
    if eligible_frames < minimum_frames:
        blockers.append(f"Only {eligible_frames}/{minimum_frames} eligible unseen test frames.")

    pooled_precision = pooled["tp"] / (pooled["tp"] + pooled["fp"]) if pooled["tp"] + pooled["fp"] else 0.0
    pooled_recall = pooled["tp"] / (pooled["tp"] + pooled["fn"]) if pooled["tp"] + pooled["fn"] else 0.0
    pooled_f1 = (
        2 * pooled_precision * pooled_recall / (pooled_precision + pooled_recall)
        if pooled_precision + pooled_recall else 0.0
    )
    if pooled_precision < minimum_precision:
        blockers.append(f"Pooled precision {pooled_precision:.4f} < {minimum_precision:.4f}.")
    if pooled_recall < minimum_recall:
        blockers.append(f"Pooled recall {pooled_recall:.4f} < {minimum_recall:.4f}.")
    if pooled_f1 < minimum_f1:
        blockers.append(f"Pooled F1 {pooled_f1:.4f} < {minimum_f1:.4f}.")

    return {
        "promotion_eligible": not blockers,
        "minimums": {
            "precision": minimum_precision,
            "recall": minimum_recall,
            "f1": minimum_f1,
            "per_match_f1": minimum_per_match_f1,
            "total_frames": minimum_frames,
            "matches": minimum_matches,
        },
        "pooled": {
            "frames": pooled["frames"],
            "precision": round(pooled_precision, 4),
            "recall": round(pooled_recall, 4),
            "f1": round(pooled_f1, 4),
        },
        "matches": rows,
        "blockers": blockers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sprint3_6_ball_accuracy_gate.yaml"))
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("outputs/sprint3_6/accuracy_gate_status.json"))
    args = parser.parse_args()
    status = evaluate_gate(load_gate(args.config), args.project_root)
    output_path = args.output if args.output.is_absolute() else args.project_root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))
    if not status["promotion_eligible"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
