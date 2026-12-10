"""Kaggle v4 Mega-Dataset Ball Detector Pipeline (SoccerNet Drive + 2k+ HF Broadcast Ball + Verified Core).

What this builds & trains on Kaggle GPU (T4 / P100):
  1. Keeps your 49-frame `man_utd_4_4_aston_villa_highlights` validation match 100% UNTOUCHED.
  2. Ingests your verified Sprint 3.5 training frames (upsampled 3x).
  3. Pulls your Google Drive SoccerNet dataset (via `gdown` OR `/kaggle/input`), auto-supporting:
       - SoccerNet Tracking / SNMOT (`gameinfo.ini` + `seqinfo.ini` + `gt/gt.txt` + `img1/*.jpg`)
       - Pre-converted YOLO datasets (`data.yaml` / `dataset.yaml` + `images/` + `labels/`)
     with temporal subsampling (`SNMOT_STRIDE = 15`) so frames are diverse, not near-duplicates.
  4. Pulls 2,000+ audited public football-ball images directly from Hugging Face:
       - `Totorotibo84/pitchlens-v002` (audited YOLO ball + verified negatives)
       - `martinjolif/football-ball-detection` (curated YOLO football ball)
  5. Trains `yolo11s.pt` at FULL native `imgsz=1280` (NO 640px upscaled crops!) and runs an
     immediate 49-frame `center <= 25px` validation sweep.

Kaggle Setup:
  Cell 1: !pip -q install ultralytics pyyaml gdown huggingface_hub datasets pillow
  Cell 2: Paste this script, optionally set `GDRIVE_SOCCERNET_URL`, and run!
"""

from __future__ import annotations

import configparser
import math
import random
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import yaml
from ultralytics import YOLO


# =============================================================================
# USER CONFIG (edit GDRIVE_SOCCERNET_URL if pulling SoccerNet from Google Drive)
# =============================================================================
# Paste a shared Google Drive file (.zip/.tar) OR folder link ("Anyone with the link -> Viewer"),
# or leave as "" if you already attached SoccerNet under /kaggle/input.
GDRIVE_SOCCERNET_URL = ""

# Hugging Face public ball datasets to pull automatically (set to [] to skip)
HF_DATASETS = [
    "Totorotibo84/pitchlens-v002",
    "martinjolif/football-ball-detection",
]

# Dataset balance & training settings
MODEL_NAME = "yolo11s.pt"     # 2.4x faster than yolo11m, sharper on broadcast footballs
IMGSZ = 1280
EPOCHS = 80
PATIENCE = 20
BATCH = 16                    # 8 images per T4 GPU in 2-GPU DDP mode
WORKERS = 4                   # 4 workers per DDP process avoids CPU thrashing on Kaggle
CACHE = "disk"                # persistent .npy cache; safer than RAM for this dataset
SEED = 42

SNMOT_STRIDE = 15             # 1 frame every 15 frames (~0.6s at 25fps) to avoid duplicate frames
MAX_SNMOT_POS = 3500          # cap SoccerNet frames so training finishes fast on Kaggle
MAX_HF_POS_PER_DS = 2000      # cap each HF dataset (positive ball frames)
MAX_HF_NEG_PER_DS = 250       # keep ~10-12% negatives for sharp confidence calibration
UPSAMPLE_VERIFIED_CORE = 3    # keep your verified highlight footage well-represented

INPUT_ROOT = Path("/kaggle/input")
DOWNLOAD_ROOT = Path("/kaggle/working/downloads")
WORK_ROOT = Path("/kaggle/working/v4_mega_ball_dataset")
RUNS_DIR = Path("/kaggle/working/runs")


def _valid_yolo_box(xc: float, yc: float, w: float, h: float) -> bool:
    return (
        0.0 < w <= 1.0
        and 0.0 < h <= 1.0
        and 0.0 <= xc - w / 2.0
        and xc + w / 2.0 <= 1.0
        and 0.0 <= yc - h / 2.0
        and yc + h / 2.0 <= 1.0
    )


def _parse_names(names_obj) -> Dict[int, str]:
    if isinstance(names_obj, dict):
        return {int(k): str(v) for k, v in names_obj.items()}
    if isinstance(names_obj, list):
        return {i: str(v) for i, v in enumerate(names_obj)}
    return {}


def _find_ball_class_ids(names: Dict[int, str]) -> List[int]:
    if len(names) == 1:
        only_id, only_name = next(iter(names.items()))
        if "ball" in only_name.lower() or only_name.strip() == "0":
            return [only_id]
    ids: List[int] = []
    for cid, cname in names.items():
        low = cname.strip().lower().replace("_", " ").replace("-", " ")
        if "ball" in low and "player" not in low and "ref" not in low and "goal" not in low:
            ids.append(cid)
    return ids


def _extract_yolo_ball_boxes(label_path: Path, allowed_ids: set[int]) -> List[Tuple[float, float, float, float]]:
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
) -> None:
    ext = src_img.suffix.lower() if src_img.suffix.lower() in {".jpg", ".jpeg", ".png"} else ".jpg"
    dst_img = out_img_dir / f"{stem}{ext}"
    dst_lbl = out_lbl_dir / f"{stem}.txt"
    shutil.copy2(src_img, dst_img)
    lines = [f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for xc, yc, bw, bh in boxes]
    dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _find_label_for_image(img_path: Path) -> Optional[Path]:
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
            if cand.is_file():
                return cand
    sibling = img_path.with_suffix(".txt")
    return sibling if sibling.is_file() else None


# -----------------------------------------------------------------------------
# 1. Google Drive SoccerNet puller + SNMOT / YOLO auto-ingestor
# -----------------------------------------------------------------------------
def download_gdrive_soccernet(url: str, dest_dir: Path) -> Optional[Path]:
    if not url.strip():
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[GDrive] Pulling SoccerNet from: {url}")
    cmd = ["gdown", "--fuzzy", url, "-O", str(dest_dir) + "/"]
    if "/folders/" in url:
        cmd = ["gdown", "--folder", "--remaining-ok", url, "-O", str(dest_dir)]
    subprocess.run(cmd, check=False)

    # Auto-unzip any downloaded zip archives
    for zf_path in list(dest_dir.rglob("*.zip")):
        out_dir = zf_path.with_suffix("")
        if not out_dir.exists():
            print(f"[GDrive] Unzipping {zf_path.name} ...")
            with zipfile.ZipFile(zf_path, "r") as zf:
                zf.extractall(out_dir)
    return dest_dir


def ingest_snmot_roots(
    search_roots: List[Path],
    tr_img: Path,
    tr_lbl: Path,
    rng: random.Random,
    stride: int = SNMOT_STRIDE,
    max_pos: int = MAX_SNMOT_POS,
) -> int:
    """Find SoccerNet Tracking (SNMOT) clips (`gameinfo.ini` + `gt/gt.txt` + `img1/`) and extract ball frames."""
    candidates: List[Tuple[Path, List[Tuple[float, float, float, float]], str]] = []
    seen_clips: set[Path] = set()

    for root in search_roots:
        if not root.exists():
            continue
        for gt_file in root.rglob("gt.txt"):
            clip_dir = gt_file.parent.parent if gt_file.parent.name.lower() == "gt" else gt_file.parent
            clip_res = clip_dir.resolve()
            if clip_res in seen_clips:
                continue
            img_dir = clip_dir / "img1"
            if not img_dir.is_dir():
                continue
            seen_clips.add(clip_res)

            # Parse ball tracklet IDs from gameinfo.ini
            ball_track_ids: set[int] = set()
            gameinfo = clip_dir / "gameinfo.ini"
            if gameinfo.is_file():
                cp = configparser.ConfigParser()
                cp.read(gameinfo, encoding="utf-8")
                for sec in cp.sections():
                    for k, v in cp.items(sec):
                        if k.lower().startswith("trackletid_") and "ball" in v.lower():
                            try:
                                ball_track_ids.add(int(k.split("_")[-1]))
                            except ValueError:
                                pass

            # Image dimensions from seqinfo.ini or first image
            im_w = im_h = 0
            seqinfo = clip_dir / "seqinfo.ini"
            if seqinfo.is_file():
                cp = configparser.ConfigParser()
                cp.read(seqinfo, encoding="utf-8")
                if cp.has_section("Sequence"):
                    im_w = cp.getint("Sequence", "imWidth", fallback=0)
                    im_h = cp.getint("Sequence", "imHeight", fallback=0)

            # Group ball boxes by frame number
            frame_boxes: Dict[int, List[Tuple[float, float, float, float]]] = {}
            for line in gt_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) < 6:
                    continue
                try:
                    fno = int(float(parts[0]))
                    tid = int(float(parts[1]))
                    x, y, bw, bh = map(float, parts[2:6])
                except ValueError:
                    continue
                if ball_track_ids and tid not in ball_track_ids:
                    continue
                if not ball_track_ids:
                    # Without gameinfo.ini, skip unless box size looks like a ball (< 80px)
                    if bw > 80 or bh > 80:
                        continue
                if bw <= 2 or bh <= 2:
                    continue
                frame_boxes.setdefault(fno, []).append((x, y, bw, bh))

            if not frame_boxes:
                continue

            # Subsample frames by stride for diversity
            clip_tag = clip_dir.name.replace(" ", "_")[:24]
            for fno in sorted(frame_boxes.keys())[::stride]:
                img_path = img_dir / f"{fno:06d}.jpg"
                if not img_path.is_file():
                    img_path = img_dir / f"{fno:06d}.png"
                if not img_path.is_file():
                    continue
                if im_w <= 0 or im_h <= 0:
                    im = cv2.imread(str(img_path))
                    if im is None:
                        continue
                    im_h, im_w = im.shape[:2]

                yolo_boxes: List[Tuple[float, float, float, float]] = []
                for x, y, bw, bh in frame_boxes[fno]:
                    x1, y1 = max(0.0, x), max(0.0, y)
                    x2, y2 = min(float(im_w), x + bw), min(float(im_h), y + bh)
                    if x2 - x1 < 3.0 or y2 - y1 < 3.0:
                        continue
                    xc = (x1 + x2) / (2.0 * im_w)
                    yc = (y1 + y2) / (2.0 * im_h)
                    nw = (x2 - x1) / float(im_w)
                    nh = (y2 - y1) / float(im_h)
                    if _valid_yolo_box(xc, yc, nw, nh):
                        yolo_boxes.append((xc, yc, nw, nh))
                if yolo_boxes:
                    candidates.append((img_path, yolo_boxes, f"snmot_{clip_tag}_f{fno:06d}"))

    if not candidates:
        return 0
    rng.shuffle(candidates)
    picked = candidates[:max_pos]
    for img_path, boxes, stem in picked:
        _write_sample(img_path, boxes, tr_img, tr_lbl, stem)
    print(f"[SoccerNet SNMOT] Found {len(candidates)} strided frames across {len(seen_clips)} clips -> added {len(picked)}")
    return len(picked)


# -----------------------------------------------------------------------------
# 2. Hugging Face public YOLO/Parquet ball dataset puller
# -----------------------------------------------------------------------------
def download_and_ingest_hf(
    repo_ids: List[str],
    tr_img: Path,
    tr_lbl: Path,
    rng: random.Random,
) -> Tuple[int, int]:
    from huggingface_hub import snapshot_download

    total_pos = total_neg = 0
    for repo_id in repo_ids:
        tag = repo_id.replace("/", "_").replace("-", "_")[:28]
        local_dir = DOWNLOAD_ROOT / f"hf_{tag}"
        print(f"[HF] Downloading {repo_id} ...")
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(local_dir),
                ignore_patterns=["*.md", "*.git*"],
            )
        except Exception as exc:
            print(f"[HF:{repo_id}] Skipping (download error: {exc})")
            continue

        # Unzip any nested zips inside HF repo
        for zf_path in list(local_dir.rglob("*.zip")):
            out_dir = zf_path.with_suffix("")
            if not out_dir.exists():
                try:
                    with zipfile.ZipFile(zf_path, "r") as zf:
                        zf.extractall(out_dir)
                except Exception:
                    pass

        # Case A: Standard YOLO image + txt files
        pos_cands: List[Tuple[Path, List[Tuple[float, float, float, float]]]] = []
        neg_cands: List[Path] = []
        allowed_ids = {0}
        for yml in list(local_dir.rglob("data.yaml")) + list(local_dir.rglob("dataset.yaml")):
            try:
                cfg = yaml.safe_load(yml.read_text(encoding="utf-8", errors="ignore")) or {}
                found = _find_ball_class_ids(_parse_names(cfg.get("names")))
                if found:
                    allowed_ids = set(found)
                    break
            except Exception:
                pass

        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for img in local_dir.rglob(ext):
                lbl = _find_label_for_image(img)
                if lbl is None:
                    continue
                boxes = _extract_yolo_ball_boxes(lbl, allowed_ids)
                if boxes:
                    pos_cands.append((img, boxes))
                else:
                    neg_cands.append(img)

        if pos_cands:
            rng.shuffle(pos_cands)
            rng.shuffle(neg_cands)
            p_pick = pos_cands[:MAX_HF_POS_PER_DS]
            n_pick = neg_cands[:MAX_HF_NEG_PER_DS]
            for i, (img, boxes) in enumerate(p_pick):
                _write_sample(img, boxes, tr_img, tr_lbl, f"hf_{tag}_p{i:05d}")
            for i, img in enumerate(n_pick):
                _write_sample(img, [], tr_img, tr_lbl, f"hf_{tag}_n{i:05d}")
            total_pos += len(p_pick)
            total_neg += len(n_pick)
            print(f"[HF:{repo_id}] YOLO format -> added {len(p_pick)} pos, {len(n_pick)} neg (ball_ids={sorted(allowed_ids)})")
            continue

        # Case B: Hugging Face Parquet dataset (`datasets.load_dataset`)
        try:
            from datasets import load_dataset

            ds_dict = load_dataset(str(local_dir))
            p_added = n_added = 0
            for split_name, split_ds in ds_dict.items():
                indices = list(range(len(split_ds)))
                rng.shuffle(indices)
                for idx in indices:
                    if p_added >= MAX_HF_POS_PER_DS and n_added >= MAX_HF_NEG_PER_DS:
                        break
                    row = split_ds[idx]
                    pil_img = row.get("image")
                    if pil_img is None:
                        continue
                    w, h = pil_img.size
                    objs = row.get("objects") or {}
                    bboxes = objs.get("bbox") or []
                    yolo_boxes: List[Tuple[float, float, float, float]] = []
                    for bb in bboxes:
                        if len(bb) != 4:
                            continue
                        x, y, bw, bh = map(float, bb)
                        # COCO xywh in pixels
                        xc = (x + bw / 2.0) / w
                        yc = (y + bh / 2.0) / h
                        nw, nh = bw / w, bh / h
                        if _valid_yolo_box(xc, yc, nw, nh):
                            yolo_boxes.append((xc, yc, nw, nh))
                    if yolo_boxes and p_added < MAX_HF_POS_PER_DS:
                        stem = f"hf_{tag}_{split_name}_p{p_added:05d}"
                        pil_img.convert("RGB").save(tr_img / f"{stem}.jpg", quality=94)
                        lines = [f"0 {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} {c[3]:.6f}" for c in yolo_boxes]
                        (tr_lbl / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                        p_added += 1
                    elif not yolo_boxes and n_added < MAX_HF_NEG_PER_DS:
                        stem = f"hf_{tag}_{split_name}_n{n_added:05d}"
                        pil_img.convert("RGB").save(tr_img / f"{stem}.jpg", quality=94)
                        (tr_lbl / f"{stem}.txt").write_text("", encoding="utf-8")
                        n_added += 1
            total_pos += p_added
            total_neg += n_added
            print(f"[HF:{repo_id}] Parquet format -> added {p_added} pos, {n_added} neg")
        except Exception as exc:
            print(f"[HF:{repo_id}] Could not parse parquet/YOLO layout: {exc}")

    return total_pos, total_neg


def ingest_extra_kaggle_yolo(
    search_roots: List[Path],
    exclude_roots: set[Path],
    tr_img: Path,
    tr_lbl: Path,
    rng: random.Random,
) -> int:
    added = 0
    seen = set(exclude_roots)
    for root in search_roots:
        if not root.exists():
            continue
        for yml in sorted(list(root.rglob("data.yaml")) + list(root.rglob("dataset.yaml"))):
            ds_dir = yml.parent.resolve()
            if ds_dir in seen:
                continue
            seen.add(ds_dir)
            try:
                cfg = yaml.safe_load(yml.read_text(encoding="utf-8", errors="ignore")) or {}
            except Exception:
                continue
            ball_ids = set(_find_ball_class_ids(_parse_names(cfg.get("names"))))
            if not ball_ids:
                continue
            tag = ds_dir.name.replace(" ", "_")[:24]
            cands = []
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                for img in ds_dir.rglob(ext):
                    lbl = _find_label_for_image(img)
                    if lbl is None:
                        continue
                    boxes = _extract_yolo_ball_boxes(lbl, ball_ids)
                    if boxes:
                        cands.append((img, boxes))
            rng.shuffle(cands)
            picked = cands[:MAX_HF_POS_PER_DS]
            for i, (img, boxes) in enumerate(picked):
                _write_sample(img, boxes, tr_img, tr_lbl, f"kag_{tag}_{i:05d}")
            added += len(picked)
            print(f"[Kaggle/Drive YOLO:{tag}] ball_ids={sorted(ball_ids)} -> added {len(picked)} pos")
    return added


def build_mega_dataset() -> Path:
    rng = random.Random(SEED)
    if WORK_ROOT.exists():
        shutil.rmtree(WORK_ROOT)
    tr_img = WORK_ROOT / "images/train"
    tr_lbl = WORK_ROOT / "labels/train"
    va_img = WORK_ROOT / "images/val"
    va_lbl = WORK_ROOT / "labels/val"
    for d in (tr_img, tr_lbl, va_img, va_lbl):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Core Sprint 3.5 dataset (validation STRICTLY untouched!)
    core_yamls = [p for p in INPUT_ROOT.rglob("dataset.yaml") if "sprint3" in str(p).lower()]
    if not core_yamls:
        core_yamls = list(INPUT_ROOT.rglob("dataset.yaml"))
    assert core_yamls, f"Core Sprint 3.5 dataset.yaml not found under {INPUT_ROOT}"
    core_root = core_yamls[0].parent.resolve()

    val_n = 0
    for img in sorted((core_root / "images/val").glob("*")):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        boxes = _extract_yolo_ball_boxes(core_root / "labels/val" / f"{img.stem}.txt", {0})
        _write_sample(img, boxes, va_img, va_lbl, img.stem)
        val_n += 1

    core_pos = core_neg = 0
    for img in sorted((core_root / "images/train").glob("*")):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        boxes = _extract_yolo_ball_boxes(core_root / "labels/train" / f"{img.stem}.txt", {0})
        if boxes:
            core_pos += 1
            for k in range(UPSAMPLE_VERIFIED_CORE):
                stem = f"core_{img.stem}" if k == 0 else f"core_{img.stem}_u{k}"
                _write_sample(img, boxes, tr_img, tr_lbl, stem)
        else:
            core_neg += 1
            _write_sample(img, [], tr_img, tr_lbl, f"core_{img.stem}")
    print(f"[Core] Val={val_n} (UNTOUCHED) | Train={core_pos} pos (x{UPSAMPLE_VERIFIED_CORE}), {core_neg} neg")

    # 2. Optional Google Drive SoccerNet pull + SNMOT + extra Kaggle YOLO datasets
    gdrive_dir = download_gdrive_soccernet(GDRIVE_SOCCERNET_URL, DOWNLOAD_ROOT / "gdrive_soccernet")
    search_roots = [INPUT_ROOT] + ([gdrive_dir] if gdrive_dir is not None else [])

    snmot_added = ingest_snmot_roots(search_roots, tr_img, tr_lbl, rng)
    kag_added = ingest_extra_kaggle_yolo(search_roots, {core_root}, tr_img, tr_lbl, rng)

    # 3. Public Hugging Face 2,000+ ball datasets
    hf_pos, hf_neg = download_and_ingest_hf(HF_DATASETS, tr_img, tr_lbl, rng)

    total_train = len(list(tr_img.glob("*")))
    print(
        f"\n================ v4 MEGA DATASET READY ================\n"
        f"  Verified core:  {core_pos * UPSAMPLE_VERIFIED_CORE} pos + {core_neg} neg\n"
        f"  SoccerNet MOT:  {snmot_added} pos\n"
        f"  Kaggle/Drive:   {kag_added} pos\n"
        f"  Hugging Face:   {hf_pos} pos + {hf_neg} neg\n"
        f"  TOTAL TRAIN:    {total_train} images\n"
        f"  UNTOUCHED VAL:  {val_n} images (man_utd_4_4_aston_villa_highlights)\n"
        f"======================================================="
    )

    v4_yaml = WORK_ROOT / "dataset.yaml"
    v4_yaml.write_text(
        f"path: {WORK_ROOT}\ntrain: images/train\nval: images/val\nnames:\n- ball\n",
        encoding="utf-8",
    )
    return v4_yaml


def eval_49_val(weights: Path, val_img_dir: Path, val_lbl_dir: Path) -> None:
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
        preds = (
            [(tuple(map(float, b)), float(c)) for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]
            if res.boxes is not None and len(res.boxes)
            else []
        )
        preds.sort(key=lambda x: x[1], reverse=True)
        preds_all.append(preds)

    print("\n=== v4 Mega-Dataset Raw Validation (49 frames, center<=25px) ===")
    for cth in (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50):
        tp = fp = fn = 0
        for preds, gts in zip(preds_all, gts_all):
            used = set()
            for b, c in preds:
                if c < cth:
                    continue
                hit = False
                for gi, g in enumerate(gts):
                    if gi in used:
                        continue
                    if math.hypot((b[0] + b[2]) / 2 - (g[0] + g[2]) / 2, (b[1] + b[3]) / 2 - (g[1] + g[3]) / 2) <= 25.0:
                        used.add(gi)
                        hit = True
                        break
                if hit:
                    tp += 1
                else:
                    fp += 1
            fn += len(gts) - len(used)
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        print(f"  conf>={cth:.2f}: P={pr*100:5.1f}%  R={rc*100:5.1f}%  F1={f1:.3f}  TP={tp:2d} FP={fp:2d} FN={fn:2d}")


def main() -> None:
    v4_yaml = build_mega_dataset()
    model = YOLO(MODEL_NAME)
    model.train(
        data=str(v4_yaml),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=BATCH,
        device=[0, 1],
        workers=WORKERS,
        cache=CACHE,
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        seed=SEED,
        hsv_h=0.015,
        hsv_s=0.55,
        hsv_v=0.35,
        degrees=2.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.40,
        close_mosaic=15,
        project=str(RUNS_DIR),
        name="sprint3_6_yolo11s_ball_v4_mega",
    )
    best_v4 = RUNS_DIR / "sprint3_6_yolo11s_ball_v4_mega/weights/best.pt"
    eval_49_val(best_v4, WORK_ROOT / "images/val", WORK_ROOT / "labels/val")


if __name__ == "__main__":
    main()
