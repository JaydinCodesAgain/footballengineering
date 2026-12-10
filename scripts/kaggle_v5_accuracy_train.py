"""Kaggle v5 ball-detector accuracy sprint: hard-example mine and fine-tune best_v4.

This run deliberately changes no production settings. It rebuilds the v4 mega-dataset,
mines v4 failures from the training pool, balances verified hard negatives, and
fine-tunes the Kaggle ``best_v4.pt`` checkpoint. The untouched 49-frame match remains
validation-only and is never mined or copied into training.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import shutil
from pathlib import Path
from typing import Sequence

import cv2
from ultralytics import YOLO

try:
    from scripts import kaggle_v4_mega_train as v4
except ImportError:
    try:
        import kaggle_v4_mega_train as v4
    except ImportError:
        helper_paths = sorted(Path("/kaggle/input").rglob("kaggle_v4_mega_train.py")) if Path("/kaggle/input").exists() else []
        if not helper_paths:
            raise FileNotFoundError(
                "Kaggle v5 requires kaggle_v4_mega_train.py. Upload/add it as an input or place it beside this script."
            )
        spec = importlib.util.spec_from_file_location("kaggle_v4_mega_train", helper_paths[0])
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load v4 helper from {helper_paths[0]}")
        v4 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v4)


RUN_NAME = "sprint3_6_yolo11s_ball_v5_hard_mining"
GDRIVE_SOCCERNET_URL = "https://drive.google.com/file/d/1hDn2x5SEOJzeSmY062vlLW1ZsvToAfSf/view?usp=sharing"
INPUT_ROOT = v4.INPUT_ROOT
WORK_ROOT = v4.WORK_ROOT
RUNS_DIR = v4.RUNS_DIR

IMGSZ = 1280
EPOCHS = 40
PATIENCE = 12
BATCH = 24
WORKERS = 8
CACHE = "disk"
SEED = 42
TARGET_NEGATIVE_FRACTION = 0.30
MINE_SAMPLE_COUNT = 4000
MINE_BATCH = 16
OPERATING_CONFIDENCE = 0.35
MINE_MIN_CONFIDENCE = 0.03
CENTER_TOLERANCE_PX = 25.0
HARD_POSITIVE_REPEATS = 3
HARD_NEGATIVE_REPEATS = 4


def _label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    image_index = max(index for index, part in enumerate(parts) if part == "images")
    return Path(*parts[:image_index], "labels", *parts[image_index + 1 :]).with_suffix(".txt")


def _read_yolo_boxes(label_path: Path) -> list[tuple[float, float, float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    if not label_path.is_file():
        return boxes
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
            values = tuple(float(value) for value in parts[1:5])
        except (TypeError, ValueError):
            continue
        if class_id == 0 and v4._valid_yolo_box(*values):
            boxes.append(values)
    return boxes


def _yolo_to_xyxy(box: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float, float, float]:
    xc, yc, bw, bh = box
    return ((xc - bw / 2) * width, (yc - bh / 2) * height, (xc + bw / 2) * width, (yc + bh / 2) * height)


def classify_hard_examples(
    predicted_boxes: Sequence[tuple[float, float, float, float]],
    predicted_confidences: Sequence[float],
    ground_truth_boxes: Sequence[tuple[float, float, float, float]],
    image_width: int,
    image_height: int,
) -> tuple[bool, bool, int, int]:
    """Return hard-positive, hard-negative, unmatched-GT, and unmatched-prediction flags."""
    used_ground_truth: set[int] = set()
    unmatched_predictions = 0
    ground_truth_xyxy = [_yolo_to_xyxy(box, image_width, image_height) for box in ground_truth_boxes]
    for pred, confidence in sorted(zip(predicted_boxes, predicted_confidences), key=lambda item: item[1], reverse=True):
        if confidence < OPERATING_CONFIDENCE:
            continue
        best_index = -1
        best_distance = float("inf")
        px, py = (pred[0] + pred[2]) / 2.0, (pred[1] + pred[3]) / 2.0
        for index, gt in enumerate(ground_truth_xyxy):
            if index in used_ground_truth:
                continue
            gx, gy = (gt[0] + gt[2]) / 2.0, (gt[1] + gt[3]) / 2.0
            distance = math.hypot(px - gx, py - gy)
            if distance <= CENTER_TOLERANCE_PX and distance < best_distance:
                best_index = index
                best_distance = distance
        if best_index >= 0:
            used_ground_truth.add(best_index)
        else:
            unmatched_predictions += 1
    unmatched_ground_truth = len(ground_truth_boxes) - len(used_ground_truth)
    return unmatched_ground_truth > 0, unmatched_predictions > 0, unmatched_ground_truth, unmatched_predictions


def _find_base_weights() -> Path:
    requested = INPUT_ROOT / "best_v4.pt"
    if requested.is_file():
        return requested.resolve()
    candidates = sorted(INPUT_ROOT.rglob("*.pt")) if INPUT_ROOT.exists() else []

    def score(path: Path) -> tuple[int, str]:
        normalized = str(path).lower().replace("-", "_")
        if path.name.lower().replace("-", "_") == "best_v4.pt":
            return (3, normalized)
        if "best_v4" in normalized:
            return (2, normalized)
        if path.name.lower() == "best.pt" and "v4" in normalized:
            return (1, normalized)
        return (-1, normalized)

    ranked = sorted(((score(path), path) for path in candidates), reverse=True)
    if ranked and ranked[0][0][0] >= 1:
        return ranked[0][1].resolve()
    local_candidates = [
        Path("outputs/sprint3_5/weights/best_v4.pt"),
        Path("/kaggle/working/outputs/sprint3_5/weights/best_v4.pt"),
    ]
    for candidate in local_candidates:
        if candidate.is_file():
            return candidate.resolve()
    available = "\n".join(str(path) for path in candidates[:30]) or "(none)"
    raise FileNotFoundError(
        "Could not identify the attached best_v4 model under /kaggle/input. "
        f"Rename its file to best_v4.pt or attach that checkpoint directly. Found:\n{available}"
    )


def _copy_training_sample(source_image: Path, train_images: Path, train_labels: Path, prefix: str, repeat: int) -> None:
    source_label = _label_path(source_image)
    stem = f"{prefix}_{source_image.stem}_r{repeat}"
    destination_image = train_images / f"{stem}{source_image.suffix.lower()}"
    shutil.copy2(source_image, destination_image)
    shutil.copy2(source_label, train_labels / f"{stem}.txt")


def mine_hard_examples(
    model: YOLO,
    train_images: Path,
    train_labels: Path,
    *,
    sample_count: int = MINE_SAMPLE_COUNT,
) -> dict[str, int]:
    """Mine missed balls and unmatched detections from a deterministic training subset."""
    images = sorted(
        path for path in train_images.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    rng = random.Random(SEED)
    rng.shuffle(images)
    candidates = images[:sample_count]
    hard_positive_images: list[Path] = []
    hard_negative_images: list[Path] = []
    misses = false_positives = 0
    for start in range(0, len(candidates), MINE_BATCH):
        batch = candidates[start : start + MINE_BATCH]
        results = model.predict(
            [str(path) for path in batch],
            imgsz=IMGSZ,
            conf=MINE_MIN_CONFIDENCE,
            classes=[0],
            device=0,
            batch=min(MINE_BATCH, len(batch)),
            verbose=False,
        )
        for image_path, result in zip(batch, results):
            height, width = result.orig_shape[:2]
            predictions = []
            confidences = []
            if result.boxes is not None and len(result.boxes):
                predictions = [tuple(map(float, values)) for values in result.boxes.xyxy.cpu().numpy()]
                confidences = [float(value) for value in result.boxes.conf.cpu().numpy()]
            ground_truth = _read_yolo_boxes(_label_path(image_path))
            hard_pos, hard_neg, miss_count, fp_count = classify_hard_examples(
                predictions, confidences, ground_truth, width, height
            )
            misses += miss_count
            false_positives += fp_count
            if hard_pos:
                hard_positive_images.append(image_path)
            if hard_neg:
                hard_negative_images.append(image_path)

    for index, source in enumerate(hard_positive_images):
        for repeat in range(HARD_POSITIVE_REPEATS):
            _copy_training_sample(source, train_images, train_labels, f"hardpos{index}", repeat)
    for index, source in enumerate(hard_negative_images):
        for repeat in range(HARD_NEGATIVE_REPEATS):
            _copy_training_sample(source, train_images, train_labels, f"hardneg{index}", repeat)
    return {
        "mined_candidate_images": len(candidates),
        "hard_positive_source_images": len(hard_positive_images),
        "hard_negative_source_images": len(hard_negative_images),
        "unmatched_ground_truth_boxes": misses,
        "unmatched_prediction_boxes": false_positives,
        "hard_positive_copies_added": len(hard_positive_images) * HARD_POSITIVE_REPEATS,
        "hard_negative_copies_added": len(hard_negative_images) * HARD_NEGATIVE_REPEATS,
    }


def balance_background_images(
    train_images: Path,
    train_labels: Path,
    target_negative_fraction: float = TARGET_NEGATIVE_FRACTION,
) -> int:
    """Duplicate verified background images to the requested dataset fraction."""
    if not 0.0 <= target_negative_fraction < 1.0:
        raise ValueError("target_negative_fraction must be in [0, 1).")
    all_images = sorted(path for path in train_images.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    backgrounds = [path for path in all_images if not _read_yolo_boxes(_label_path(path))]
    positives = len(all_images) - len(backgrounds)
    required = math.ceil(positives * target_negative_fraction / (1.0 - target_negative_fraction))
    copies_needed = max(0, required - len(backgrounds))
    if not backgrounds or not copies_needed:
        return 0
    for index in range(copies_needed):
        _copy_training_sample(backgrounds[index % len(backgrounds)], train_images, train_labels, f"balancedneg{index}", index)
    return copies_needed


def _checkpoint_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    v4.GDRIVE_SOCCERNET_URL = GDRIVE_SOCCERNET_URL
    dataset_yaml = v4.build_mega_dataset()
    train_images = WORK_ROOT / "images/train"
    train_labels = WORK_ROOT / "labels/train"
    base_weights = _find_base_weights()
    model = YOLO(str(base_weights))
    mining = mine_hard_examples(model, train_images, train_labels)
    background_copies = balance_background_images(train_images, train_labels)
    all_images = list(train_images.glob("*.jpg")) + list(train_images.glob("*.jpeg")) + list(train_images.glob("*.png"))
    positives = sum(bool(_read_yolo_boxes(_label_path(path))) for path in all_images)
    backgrounds = len(all_images) - positives
    manifest = {
        "run_name": RUN_NAME,
        "base_weights": str(base_weights),
        "base_weights_sha256": _checkpoint_hash(base_weights),
        "validation_policy": "untouched_v4_49_frame_match_not_mined_or_rebalanced",
        "mining": mining,
        "negative_rebalance_copies_added": background_copies,
        "final_train_images": len(all_images),
        "final_positive_images": positives,
        "final_negative_images": backgrounds,
        "negative_fraction": round(backgrounds / max(1, len(all_images)), 4),
        "thresholds": {"operating_confidence": OPERATING_CONFIDENCE, "center_tolerance_px": CENTER_TOLERANCE_PX},
    }
    (WORK_ROOT / "v5_training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

    model.train(
        data=str(dataset_yaml), imgsz=IMGSZ, epochs=EPOCHS, patience=PATIENCE, batch=BATCH,
        device=[0, 1], workers=WORKERS, cache=CACHE, optimizer="AdamW", lr0=0.0005,
        lrf=0.01, cos_lr=True, seed=SEED, hsv_h=0.015, hsv_s=0.55, hsv_v=0.35,
        degrees=2.0, translate=0.06, scale=0.30, fliplr=0.5, mosaic=0.30,
        close_mosaic=10, project=str(RUNS_DIR), name=RUN_NAME,
    )
    best_v5 = RUNS_DIR / RUN_NAME / "weights/best.pt"
    v4.eval_49_val(best_v5, WORK_ROOT / "images/val", WORK_ROOT / "labels/val")


if __name__ == "__main__":
    main()
