from __future__ import annotations

import json
from pathlib import Path

from scripts.check_ball_accuracy_gate import evaluate_gate
from scripts.kaggle_v5_accuracy_train import classify_hard_examples
from scripts.eval_sprint3_5_ball_comparison import match_predictions_to_ground_truth
from src.schemas import DetectionRecord


def _record(confidence: float, bbox: tuple[int, int, int, int]) -> DetectionRecord:
    return DetectionRecord(
        frame_number=0,
        timestamp=0.0,
        class_id=32,
        class_name="ball",
        bbox=bbox,
        confidence=confidence,
        tracking_id=None,
    )


def test_failure_matching_identifies_fp_and_miss() -> None:
    false_positives, misses = match_predictions_to_ground_truth(
        [_record(0.8, (105, 105, 115, 115)), _record(0.7, (500, 500, 510, 510))],
        [(100.0, 100.0, 120.0, 120.0), (800.0, 100.0, 820.0, 120.0)],
        0.35,
    )
    assert len(false_positives) == 1
    assert len(misses) == 1
    assert false_positives[0].bbox == (500, 500, 510, 510)


def test_kaggle_hard_example_classifier_uses_center_tolerance() -> None:
    hard_positive, hard_negative, misses, fps = classify_hard_examples(
        predicted_boxes=[(104.0, 104.0, 114.0, 114.0), (500.0, 500.0, 510.0, 510.0)],
        predicted_confidences=[0.8, 0.7],
        ground_truth_boxes=[(0.1, 0.1, 0.12, 0.12)],
        image_width=1000,
        image_height=1000,
    )
    assert hard_positive is False
    assert hard_negative is True
    assert misses == 0
    assert fps == 1


def test_accuracy_gate_rejects_validation_only(tmp_path: Path) -> None:
    report = tmp_path / "validation.json"
    report.write_text(json.dumps({
        "num_frames": 600,
        "candidate": {
            "pipeline_filtered": {
                "best_center_25px": {
                    "tp": 270, "fp": 20, "fn": 30
                }
            }
        },
    }), encoding="utf-8")
    status = evaluate_gate({
        "stage": "pipeline_filtered",
        "minimum_precision": 0.90,
        "minimum_recall": 0.90,
        "minimum_f1": 0.90,
        "minimum_per_match_f1": 0.85,
        "minimum_total_frames": 500,
        "minimum_matches": 3,
        "evaluations": [{"match_id": "validation_only", "role": "validation", "report": str(report)}],
    }, tmp_path)
    assert status["promotion_eligible"] is False
    assert any("not eligible" in blocker for blocker in status["blockers"])
    assert status["pooled"]["frames"] == 0


def test_accuracy_gate_accepts_three_strong_final_tests(tmp_path: Path) -> None:
    evaluations = []
    for index in range(3):
        report = tmp_path / f"final_{index}.json"
        report.write_text(json.dumps({
            "num_frames": 200,
            "candidate": {
                "pipeline_filtered": {
                    "best_center_25px": {"tp": 180, "fp": 10, "fn": 10}
                }
            },
        }), encoding="utf-8")
        evaluations.append({"match_id": f"final_{index}", "role": "final_test", "report": str(report)})
    status = evaluate_gate({
        "stage": "pipeline_filtered",
        "minimum_precision": 0.90,
        "minimum_recall": 0.90,
        "minimum_f1": 0.90,
        "minimum_per_match_f1": 0.85,
        "minimum_total_frames": 500,
        "minimum_matches": 3,
        "evaluations": evaluations,
    }, tmp_path)
    assert status["promotion_eligible"] is True
    assert status["pooled"]["f1"] >= 0.90
