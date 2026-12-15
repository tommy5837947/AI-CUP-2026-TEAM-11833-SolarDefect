"""Prepare brightness-matched detrended col=True IR images and ext4 1.8x expanded-context patch caches."""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .ir_context_patch import extract_frame_context_patches
from .ir_fullframe_detrend import detrend_col_true_frame

PROJECT_DIR = Path("/mnt/d/AI/AI cup/solar")
TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")


def _compute_panel_thermal_stats(patch_u8: np.ndarray) -> tuple[float, float]:
    """Compute unsupervised (local_hp_max, nb_rel_mean) inside target mask for train-only hard-negative mining."""
    gray = patch_u8[0].astype(np.float32)
    tgt = patch_u8[1] > 127
    fg = (patch_u8[2] > 127) | tgt
    nb = fg & (~tgt)

    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=9.0)
    hp = gray - blur
    local_hp_max = float(hp[tgt].max()) if tgt.any() else 0.0

    if int(nb.sum()) >= 64 and tgt.any():
        nb_vals = gray[nb]
        med_nb = float(np.median(nb_vals))
        q75, q25 = np.percentile(nb_vals, [75.0, 25.0])
        iqr_nb = max(float(q75 - q25), 10.0)
        nb_rel_mean = float(np.mean((gray[tgt] - med_nb) / iqr_nb))
    else:
        nb_rel_mean = 0.0
    return local_hp_max, nb_rel_mean


def prepare_detrended_col_true_g165() -> dict:
    t0 = time.time()
    s1_panels = json.loads((PROJECT_DIR / "outputs/predictions/stage3_full_fixed/stage1_ir_test_panels.json").read_text(encoding="utf-8"))
    v3_rows = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_v3_hybrid/ir_test_scores.csv").open(encoding="utf-8-sig")))
    ct_fids = sorted({r["frame_id"] for r in v3_rows if int(r["is_pseudo_color"]) == 1})
    ct_set = set(ct_fids)

    by_frame_ct: dict[str, list[dict]] = defaultdict(list)
    for p in s1_panels:
        if p["frame_id"] in ct_set:
            by_frame_ct[p["frame_id"]].append(p)

    out_dir = TMP_ROOT / "stage3_test_detrended_col_true_g165/IR"
    out_dir.mkdir(parents=True, exist_ok=True)

    means, p50s, p95s = [], [], []
    for fid in ct_fids:
        raw_path = PROJECT_DIR / "data/raw/9_30_test_set/test/IR/image" / f"{fid}.jpg"
        img_bgr = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(raw_path)
        det_bgr = detrend_col_true_frame(img_bgr, by_frame_ct[fid], base_gray=165.0, clip_gain=1.6)
        det_path = out_dir / f"{fid}.jpg"
        cv2.imwrite(str(det_path), det_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        gray = det_bgr[:, :, 0]
        fg = gray[gray > 20]
        if fg.size > 0:
            means.append(float(fg.mean()))
            p50s.append(float(np.percentile(fg, 50.0)))
            p95s.append(float(np.percentile(fg, 95.0)))

    stats = {
        "n_frames": len(ct_fids),
        "fg_mean": round(float(np.mean(means)), 2),
        "fg_p50": round(float(np.mean(p50s)), 2),
        "fg_p95": round(float(np.mean(p95s)), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[wave2/detrend_g165] {stats}", flush=True)
    return stats


def prepare_oof_patch_cache(cache_dir: Path) -> dict:
    t0 = time.time()
    oof_panels = json.loads((PROJECT_DIR / "outputs/evaluations/stage1_module_seg/selected_ir_oof_panels.json").read_text(encoding="utf-8"))
    v2_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/evaluations/stage2_ir_hotspot_v2/oof_scores.csv").open(encoding="utf-8-sig"))
    }
    assert len(oof_panels) == 24883 and len(v2_by_tok) == 24883

    by_fid: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for idx, p in enumerate(oof_panels):
        by_fid[p["frame_id"]].append((idx, p))

    patches_all = np.zeros((len(oof_panels), 3, 192, 128), dtype=np.uint8)
    meta_all: list[dict | None] = [None] * len(oof_panels)

    cached_img_dir = TMP_ROOT / "stage1_module_seg_folds/_raw_images/IR"
    raw_img_dir = PROJECT_DIR / "data/raw/9_16_train_set/train/IR/image"

    pos_by_fold = defaultdict(int)
    for fid in sorted(by_fid):
        img_path = cached_img_dir / f"{fid}.jpg"
        if not img_path.is_file():
            img_path = raw_img_dir / f"{fid}.jpg"
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(img_path)

        indexed_panels = by_fid[fid]
        frame_panels = [p for _, p in indexed_panels]
        frame_patches, f_med, f_iqr = extract_frame_context_patches(gray, frame_panels)

        for local_i, (global_i, p) in enumerate(indexed_panels):
            tok = p["panel_token"]
            patch = frame_patches[local_i]
            patches_all[global_i] = patch
            lbl = v2_by_tok[tok]["matched_gt_label"]
            y = 1 if lbl == "hotspot" else 0
            if y == 1:
                pos_by_fold[p["fold"]] += 1
            hp_max, nb_rel = _compute_panel_thermal_stats(patch)
            meta_all[global_i] = {
                "panel_token": tok,
                "frame_id": fid,
                "fold": p["fold"],
                "y": y,
                "matched_gt_label": lbl,
                "frame_med": round(f_med, 3),
                "frame_iqr": round(f_iqr, 3),
                "local_hp_max": round(hp_max, 3),
                "nb_rel_mean": round(nb_rel, 4),
            }

    total_pos = sum(pos_by_fold.values())
    assert total_pos == 430, f"Expected 430 total OOF hotspots, got {total_pos} ({dict(pos_by_fold)})"
    assert pos_by_fold["F0"] == 216 and pos_by_fold["F1"] == 38 and pos_by_fold["F2"] == 176

    np.save(cache_dir / "oof_patches.npy", patches_all)
    (cache_dir / "oof_meta.json").write_text(json.dumps(meta_all), encoding="utf-8")
    report = {
        "shape": list(patches_all.shape),
        "total_pos": total_pos,
        "pos_by_fold": dict(sorted(pos_by_fold.items())),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[wave2/oof_cache] {report}", flush=True)
    return report


def prepare_test_patch_cache(cache_dir: Path) -> dict:
    t0 = time.time()
    test_panels = json.loads((PROJECT_DIR / "outputs/predictions/stage3_full_fixed/stage1_ir_test_panels.json").read_text(encoding="utf-8"))
    v3_rows = list(csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_v3_hybrid/ir_test_scores.csv").open(encoding="utf-8-sig")))
    is_pc_by_fid = {r["frame_id"]: int(r["is_pseudo_color"]) for r in v3_rows}
    assert len(test_panels) == 27640

    by_fid: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for idx, p in enumerate(test_panels):
        by_fid[p["frame_id"]].append((idx, p))

    patches_all = np.zeros((len(test_panels), 3, 192, 128), dtype=np.uint8)
    meta_all: list[dict | None] = [None] * len(test_panels)

    raw_gray_dir = TMP_ROOT / "stage3_test_raw_gray/IR"
    det_g165_dir = TMP_ROOT / "stage3_test_detrended_col_true_g165/IR"

    for fid in sorted(by_fid):
        is_pc = is_pc_by_fid[fid]
        img_path = (det_g165_dir if is_pc == 1 else raw_gray_dir) / f"{fid}.jpg"
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(img_path)

        indexed_panels = by_fid[fid]
        frame_panels = [p for _, p in indexed_panels]
        frame_patches, f_med, f_iqr = extract_frame_context_patches(gray, frame_panels)

        for local_i, (global_i, p) in enumerate(indexed_panels):
            patches_all[global_i] = frame_patches[local_i]
            meta_all[global_i] = {
                "panel_token": p["panel_token"],
                "frame_id": fid,
                "is_pseudo_color": is_pc,
                "frame_med": round(f_med, 3),
                "frame_iqr": round(f_iqr, 3),
            }

    np.save(cache_dir / "test_patches.npy", patches_all)
    (cache_dir / "test_meta.json").write_text(json.dumps(meta_all), encoding="utf-8")
    report = {
        "shape": list(patches_all.shape),
        "col_true_panels": sum(1 for m in meta_all if m and m["is_pseudo_color"] == 1),
        "col_false_panels": sum(1 for m in meta_all if m and m["is_pseudo_color"] == 0),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[wave2/test_cache] {report}", flush=True)
    return report


def main() -> None:
    cache_dir = TMP_ROOT / "wave2_ir_context"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rep_det = prepare_detrended_col_true_g165()
    rep_oof = prepare_oof_patch_cache(cache_dir)
    rep_test = prepare_test_patch_cache(cache_dir)

    out_dir = PROJECT_DIR / "outputs/evaluations/wave2_ir_context"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prepare_report.json").write_text(
        json.dumps({"detrend_g165": rep_det, "oof_cache": rep_oof, "test_cache": rep_test}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
