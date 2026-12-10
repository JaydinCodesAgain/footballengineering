"""Unit tests for opt-in dedicated ball-only YOLO model support in FootballDetector."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List
import numpy as np
import torch

from src.config import DetectionConfig
from src.detection.detector import COCO_BALL_CLASS_ID, COCO_PERSON_CLASS_ID, FootballDetector


class _FakeBox:
    def __init__(self, cls_id: int, conf: float, xyxy: List[float]) -> None:
        self.cls = torch.tensor([cls_id], dtype=torch.float32)
        self.conf = torch.tensor([conf], dtype=torch.float32)
        self.xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self.id = None


class _FakeModel:
    def __init__(self, boxes: List[_FakeBox]) -> None:
        self.boxes = boxes
        self.calls: List[dict[str, Any]] = []

    def predict(self, source: Any, **kwargs: Any):
        self.calls.append(dict(kwargs))
        return [SimpleNamespace(boxes=self.boxes)]


def test_default_config_keeps_single_model_baseline() -> None:
    cfg = DetectionConfig()
    assert cfg.ball_model_name is None
    det = FootballDetector(cfg, device="cpu")
    assert det.has_dedicated_ball_model is False


def test_dedicated_ball_model_splits_player_and_ball_inference() -> None:
    cfg = DetectionConfig(
        model_name="yolo11s.pt",
        ball_model_name="outputs/sprint3_5/weights/best.pt",
        ball_model_class_id=0,
        person_conf=0.40,
        ball_conf=0.05,
        imgsz=1280,
    )
    det = FootballDetector(cfg, device="cpu")
    fake_person_model = _FakeModel(
        [
            _FakeBox(COCO_PERSON_CLASS_ID, 0.85, [100, 120, 150, 260]),
            # Even if COCO model returned a sports ball, it must be ignored when dedicated model is active
            _FakeBox(COCO_BALL_CLASS_ID, 0.90, [200, 200, 220, 220]),
        ]
    )
    fake_ball_model = _FakeModel(
        [
            _FakeBox(0, 0.08, [410, 310, 424, 324]),
            _FakeBox(0, 0.03, [500, 300, 512, 312]),  # below ball_conf=0.05
        ]
    )
    det._model = fake_person_model
    det._ball_model = fake_ball_model

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    recs = det.detect_frame(frame, frame_number=7, timestamp=0.28)

    assert len(fake_person_model.calls) == 1
    assert fake_person_model.calls[0]["classes"] == [COCO_PERSON_CLASS_ID]
    assert fake_person_model.calls[0]["conf"] == 0.40

    assert len(fake_ball_model.calls) == 1
    assert fake_ball_model.calls[0]["classes"] == [0]
    assert fake_ball_model.calls[0]["conf"] == 0.05

    players = [r for r in recs if r.class_name == "player"]
    balls = [r for r in recs if r.class_name == "ball"]
    assert len(players) == 1
    assert players[0].bbox == (100, 120, 150, 260)
    assert len(balls) == 1
    assert balls[0].class_id == COCO_BALL_CLASS_ID
    assert balls[0].bbox == (410, 310, 424, 324)
    assert balls[0].confidence == 0.08


def test_dedicated_ball_model_used_in_roi_search() -> None:
    cfg = DetectionConfig(
        model_name="yolo11s.pt",
        ball_model_name="outputs/sprint3_5/weights/best.pt",
        ball_model_class_id=0,
        roi_conf_threshold=0.05,
    )
    det = FootballDetector(cfg, device="cpu")
    fake_person_model = _FakeModel([])
    fake_ball_model = _FakeModel([_FakeBox(0, 0.12, [20, 30, 34, 44])])
    det._model = fake_person_model
    det._ball_model = fake_ball_model

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    balls = det.detect_ball_in_roi(frame, (100, 200, 420, 520), frame_number=1, timestamp=0.04)

    assert len(fake_person_model.calls) == 0
    assert len(fake_ball_model.calls) == 1
    assert fake_ball_model.calls[0]["classes"] == [0]
    assert len(balls) == 1
    assert balls[0].bbox == (120, 230, 134, 244)
    assert balls[0].class_name == "ball"
