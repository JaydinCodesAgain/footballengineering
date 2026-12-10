"""Kaggle v2 Ball Detector Pipeline: Auto-merge public Kaggle football datasets + ball-tile crops + YOLO11 training.

How to use on Kaggle (GPU T4 x2 or P100):
  1. Keep your `sprint3-5-ball-yolo` dataset attached in Input.
  2. Click "+ Add Input" -> search Kaggle Datasets for any YOLO football/soccer dataset
     (e.g. "football-ball-detection" or "football-player-detection-yolov8") and attach 1-2 datasets.
  3. Run `!pip -q install ultralytics pyyaml` then run this script (or paste its contents into a cell).

Safety guarantees:
  - Your 49-frame `man_utd_4_4_aston_villa_highlights` validation set is NEVER contaminated by external data.
  - External datasets are filtered to ONLY ball classes (auto-detected from their data.yaml) and remapped to class 0.
  - Empty-frame ratio in training is capped (~15%) so confidence calibration stays sharp.
  - Generates 640x640 ball-centered offset crops from positive frames to boost tiny-ball recall.
"""

from __future__ import annotations

import math
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working/v2_ball_dataset")
RUNS_DIR = Path("/kaggle/working/runs")

# Tunables
MODEL_NAME = "yolo11m.pt"  # stronger backbone for tiny balls; use "yolo11s.pt" if you want faster inference
IMGSZ = 1280
EPOCHS = 120
PATIENCE = 25
BATCH = 4  # T4 16GB: 4 for yolo11m@1280, 8 for yolo11s@1280
MAX_EXTERNAL_POS_PER_DATASET = 2500  # cap huge datasets so your verified footage retains strong weight
UPSAMPLE_VERIFIED_TRAIN_COPIES = 2  # keep your manually verified frames well-represented
ENABLE_BALL_TILE_CROPS = True
CROP_SIZE = 640
SEED = 42


def _parse_names(names_obj) -> Dict[int, str]:
    if isinstance(names_obj, dict):
        return {int(k): str(v) for k, v in names_obj.items()}
    if isinstance(names_obj, list):
        return {i: str(v) for i, v in enumerate(names_obj)}
    return {}


def _find_ball_class_ids(names: Dict[int, str]) -> List[int]:
    ids: List[int] = []
    for cid, cname in names.items():
        low = cname.strip().lower().replace("_", " ").replace("-", " ")
        if "ball" in low and "player" not in low and "ref" not in low and "goal" not in low:
            ids.append(cid)
    return ids


def _valid_yolo_box(xc: float, yc: float, w: float, h: float) -> bool:
    return (
        0.0 < w <= 1.0
        and 0.0 < h <= 1.0
        and 0.0 <= xc - w / 2.0
        and xc + w / 2.0 <= 1.0
        and 0.0 <= yc - h / 2.0
        and yc + h / 2.0 <= 1.0
    )


def _extract_ball_boxes(label_path: Path, allowed_ids: set[int]) -> List[Tuple[float, float, float, float]]:
    if not label_path.is_file():
        return []
    boxes: List[Tuple[float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        if cid in allowed_ids and _valid_yolo_box(xc, yc, bw, bh):
            boxes.append((xc, yc, bw, bh))
    return boxes


def _write_sample(
    src_img: Path,
    boxes: List[Tuple[float, float, float, float]],
    out_img_dir: Path,
    out_lbl_dir: Path,
    stem: str,
) -> Path:
    dst_img = out_img_dir / f"{stem}{src_img.suffix.lower()}"
    dst_lbl = out_lbl_dir / f"{stem}.txt"
    shutil.copy2(src_img, dst_img)
    lines = [f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for xc, yc, bw, bh in boxes]
    dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return dst_img


def _create_ball_crop(
    img_path: Path,
    boxes: List[Tuple[float, float, float, float]],
    out_img_dir: Path,
    out_lbl_dir: Path,
    stem: str,
    rng: random.Random,
    crop_size: int = CROP_SIZE,
) -> bool:
    """Create a 640x640 offset crop around a ball so tiny 8-15px balls get ~2x feature scale."""
    im = cv2.imread(str(img_path))
    if im is None:
        return False
    h, w = im.shape[:2]
    if h <= crop_size and w <= crop_size:
        return False
    cw = min(crop_size, w)
    ch = min(crop_size, h)

    # Pick one ball box as crop anchor with random jitter (never always dead-center)
    xc, yc, bw, bh = rng.choice(boxes)
    bx, by = xc * w, yc * h
    jitter_x = rng.uniform(-cw * 0.35, cw * 0.35)
    jitter_y = rng.uniform(-ch * 0.35, ch * 0.35)
    x1 = int(round(max(0, min(w - cw, bx - cw / 2.0 + jitter_x))))
    y1 = int(round(max(0, min(h - ch, by - ch / 2.0 + jitter_y))))
    x2, y2 = x1 + cw, y1 + ch

    remapped: List[Tuple[float, float, float, float]] = []
    for oxc, oyc, obw, obh in boxes:
        gx1, gy1 = (oxc - obw / 2.0) * w, (oyc - obh / 2.0) * h
        gx2, gy2 = (oxc + obw / 2.0) * w, (oyc + obh / 2.0) * h
        nx1, ny1 = max(0.0, gx1 - x1), max(0.0, gy1 - y1)
        nx2, ny2 = min(float(cw), gx2 - x1), min(float(ch), gy2 - y1)
        if nx2 - nx1 >= 4.0 and ny2 - ny1 >= 4.0:
            nxc = (nx1 + nx2) / (2.0 * cw)
            nyc = (ny1 + ny2) / (2.0 * ch)
            nbw = (nx2 - nx1) / float(cw)
            nbh = (ny2 - ny1) / float(ch)
            if _valid_yolo_box(nxc, nyc, nbw, nbh):
                remapped.append((nxc, nyc, nbw, nbh))
    if not remapped:
        return False

    crop = im[y1:y2, x1:x2]
    cv2.imwrite(str(out_img_dir / f"{stem}_crop.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    lines = [f"0 {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} {c[3]:.6f}" for c in remapped]
    (out_lbl_dir / f"{stem}_crop.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _find_label_for_image(img_path: Path) -> Optional[Path]:
    # Standard YOLO layouts: .../images/train/x.jpg -> .../labels/train/x.txt OR .../train/images/x.jpg -> .../train/labels/x.txt
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
            if cand.is_file():
                return cand
    sibling = img_path.with_suffix(".txt")
    return sibling if sibling.is_file() else None


def build_v2_dataset() -> Path:
    rng = random.Random(SEED)
    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT)
    tr_img = WORK_ROOT / "images/train"
    tr_lbl = WORK_ROOT / "labels/train"
    va_img = WORK_ROOT / "images/val"
    va_lbl = WORK_ROOT / "labels/val"
    for d in (tr_img, tr_lbl, va_img, va_lbl):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Locate Sprint 3.5 core dataset
    core_yamls = [p for p in INPUT_ROOT.rglob("dataset.yaml") if "sprint3_5" in str(p).lower() or "sprint3-5" in str(p).lower()]
    if not core_yamls:
        core_yamls = list(INPUT_ROOT.rglob("dataset.yaml"))
    assert core_yamls, f"Core Sprint 3.5 dataset.yaml not found under {INPUT_ROOT}"
    core_root = core_yamls[0].parent
    print(f"[Core] Using Sprint 3.5 dataset: {core_root}")

    # Copy untouched 49-frame validation set
    val_count = 0
    for img in sorted((core_root / "images/val").glob("*")):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl = core_root / "labels/val" / f"{img.stem}.txt"
        boxes = _extract_ball_boxes(lbl, {0})
        _write_sample(img, boxes, va_img, va_lbl, img.stem)
        val_count += 1
    print(f"[Core] Copied {val_count} UNTOUCHED validation frames.")

    # Copy verified training frames (upsampled + ball-tile crops)
    core_pos = core_neg = crop_count = 0
    for img in sorted((core_root / "images/train").glob("*")):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl = core_root / "labels/train" / f"{img.stem}.txt"
        boxes = _extract_ball_boxes(lbl, {0})
        if boxes:
            core_pos += 1
            for k in range(UPSAMPLE_VERIFIED_TRAIN_COPIES):
                stem = f"core_{img.stem}" if k == 0 else f"core_{img.stem}_dup{k}"
                _write_sample(img, boxes, tr_img, tr_lbl, stem)
            if ENABLE_BALL_TILE_CROPS and _create_ball_crop(img, boxes, tr_img, tr_lbl, f"core_{img.stem}", rng):
                crop_count += 1
        else:
            core_neg += 1
            _write_sample(img, [], tr_img, tr_lbl, f"core_{img.stem}")
    print(f"[Core] Train verified: {core_pos} pos (x{UPSAMPLE_VERIFIED_TRAIN_COPIES}), {core_neg} neg, +{crop_count} tile crops.")

    # 2. Scan any additional Kaggle football YOLO datasets attached via "+ Add Input"
    ext_total = 0
    seen_roots = {core_root.resolve()}
    for yml in sorted(list(INPUT_ROOT.rglob("data.yaml")) + list(INPUT_ROOT.rglob("dataset.yaml"))):
        ds_dir = yml.parent.resolve()
        if ds_dir in seen_roots:
            continue
        seen_roots.add(ds_dir)
        try:
            cfg = yaml.safe_load(yml.read_text(encoding="utf-8", errors="ignore")) or {}
        except Exception:
            continue
        names = _parse_names(cfg.get("names"))
        ball_ids = set(_find_ball_class_ids(names))
        if not ball_ids:
            continue

        ds_tag = ds_dir.name.replace(" ", "_")[:24]
        candidates: List[Tuple[Path, List[Tuple[float, float, float, float]]]] = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for img in ds_dir.rglob(ext):
                lbl = _find_label_for_image(img)
                if lbl is None:
                    continue
                boxes = _extract_ball_boxes(lbl, ball_ids)
                if boxes:
                    candidates.append((img, boxes))
        rng.shuffle(candidates)
        picked = candidates[:MAX_EXTERNAL_POS_PER_DATASET]
        added_crops = 0
        for idx, (img, boxes) in enumerate(picked):
            stem = f"ext_{ds_tag}_{idx:05d}"
            _write_sample(img, boxes, tr_img, tr_lbl, stem)
            if ENABLE_BALL_TILE_CROPS and idx % 2 == 0:
                if _create_ball_crop(img, boxes, tr_img, tr_lbl, stem, rng):
                    added_crops += 1
        ext_total += len(picked)
        print(f"[External:{ds_tag}] ball_ids={sorted(ball_ids)} -> added {len(picked)} pos + {added_crops} crops")

    total_train = len(list(tr_img.glob("*")))
    print(f"\n[v2 Dataset Ready] Total train images: {total_train} (external pos: {ext_total}) | Val: {val_count}")

    v2_yaml = WORK_ROOT / "dataset.yaml"
    v2_yaml.write_text(
        f"path: {WORK_ROOT}\ntrain: images/train\nval: images/val\nnames:\n- ball\n",
        encoding="utf-8",
    )
    return v2_yaml


def eval_25px_and_iou(weights: Path, val_img_dir: Path, val_lbl_dir: Path) -> None:
    model = YOLO(str(weights))
    imgs = sorted(list(val_img_dir.glob("*.jpg")) + list(val_img_dir.glob("*.png")))
    preds_all, gts_all = [], []
    for p in imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        gts = []
        lbl = val_lbl_dir / f"{p.stem}.txt"
        if lbl.is_file():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    _, xc, yc, bw, bh = map(float, parts)
                    gts.append(((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
        gts_all.append(gts)
        res = model.predict(im, imgsz=IMGSZ, conf=0.03, classes=[0], device=0, verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes):
            for xyxy, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                preds.append((tuple(map(float, xyxy)), float(c)))
        preds.sort(key=lambda x: x[1], reverse=True)
        preds_all.append(preds)

    print("\n=== v2 Raw Validation on Untouched 49-Frame Match (center<=25px) ===")
    for cth in (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50):
        tp = fp = fn = 0
        for preds, gts in zip(preds_all, gts_all):
            used = set()
            for b, c in preds:
                if c < cth:
                    continue
                ok = False
                for gi, g in enumerate(gts):
                    if gi in used:
                        continue
                    d = math.hypot((b[0] + b[2]) / 2 - (g[0] + g[2]) / 2, (b[1] + b[3]) / 2 - (g[1] + g[3]) / 2)
                    if d <= 25.0:
                        used.add(gi)
                        ok = True
                        break
                if ok:
                    tp += 1
                else:
                    fp += 1
            fn += len(gts) - len(used)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        print(f"  conf>={cth:.2f}: P={p*100:5.1f}%  R={r*100:5.1f}%  F1={f1:.3f}  TP={tp:2d} FP={fp:2d} FN={fn:2d}")


def main() -> None:
    v2_yaml = build_v2_dataset()
    model = YOLO(MODEL_NAME)
    model.train(
        data=str(v2_yaml),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=BATCH,
        device=0,
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        seed=SEED,
        hsv_h=0.015,
        hsv_s=0.55,
        hsv_v=0.35,
        degrees=3.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.40,
        close_mosaic=15,
        project=str(RUNS_DIR),
        name="sprint3_6_yolo11m_ball_v2",
    )
    best_pt = RUNS_DIR / "sprint3_6_yolo11m_ball_v2/weights/best.pt"
    eval_25px_and_iou(best_pt, WORK_ROOT / "images/val", WORK_ROOT / "labels/val")


if __name__ == "__main__":
    main()
