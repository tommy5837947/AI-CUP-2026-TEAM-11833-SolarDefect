"""Cache ext4 1.8x expanded-context 5-plane uint8 EO patches (OOF 27,134 + Test 36,752)."""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .eo_context_patch import extract_eo_frame_context_patches

cv2.setNumThreads(0)

PROJECT_DIR = Path("/mnt/d/AI/AI cup/solar")
TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")


def prepare_oof_eo_cache(cache_dir: Path) -> dict:
    t0 = time.time()
    oof_panels = json.loads((PROJECT_DIR / "outputs/evaluations/stage1_module_seg/selected_eo_oof_panels.json").read_text(encoding="utf-8"))
    v2_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/evaluations/stage2_eo_crack_v2/oof_scores.csv").open(encoding="utf-8-sig"))
    }
    assert len(oof_panels) == 27134, f"Expected 27134 OOF panels, got {len(oof_panels)}"
    assert len(v2_by_tok) == 27134, f"Expected 27134 OOF CSV rows, got {len(v2_by_tok)}"
    assert all(p["panel_token"] in v2_by_tok for p in oof_panels), "Missing OOF panel_token in oof_scores.csv"

    by_fid: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for idx, p in enumerate(oof_panels):
        by_fid[p["frame_id"]].append((idx, p))

    npy_path = cache_dir / "oof_eo_patches.npy"
    mm = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.uint8, shape=(len(oof_panels), 5, 256, 160))
    meta_all: list[dict | None] = [None] * len(oof_panels)

    cached_img_dir = TMP_ROOT / "stage1_module_seg_folds/_raw_images/EO"
    raw_img_dir = PROJECT_DIR / "data/raw/9_16_train_set/train/EO/image"

    pos_by_fold: dict[str, int] = defaultdict(int)
    for f_i, fid in enumerate(sorted(by_fid), 1):
        img_path = cached_img_dir / f"{fid}.jpg"
        if not img_path.is_file():
            img_path = raw_img_dir / f"{fid}.jpg"
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(img_path)

        indexed_panels = by_fid[fid]
        frame_panels = [p for _, p in indexed_panels]
        frame_patches, f_med, f_iqr = extract_eo_frame_context_patches(img_bgr, frame_panels)

        for local_i, (global_i, p) in enumerate(indexed_panels):
            tok = p["panel_token"]
            v2r = v2_by_tok[tok]
            y = 1 if p["matched_gt_label"] == "crack" else 0
            if y == 1:
                pos_by_fold[p["fold"]] += 1
            mm[global_i] = frame_patches[local_i]
            meta_all[global_i] = {
                "idx": global_i,
                "panel_token": tok,
                "frame_id": fid,
                "fold": p["fold"],
                "y": y,
                "matched_gt_label": p["matched_gt_label"],
                "tier": v2r["tier"],
                "frame_med": round(f_med, 3),
                "frame_iqr": round(f_iqr, 3),
                "p_eo_v11_v1": float(v2r["p_eo_v11_v1"]),
                "p_hr_v11": float(v2r["p_hr_v11"]),
                "p_wf_pc": float(v2r["p_wf_pc"]),
                "p_fus_v11": float(v2r["p_fus_v11"]),
            }

        if f_i % 250 == 0 or f_i == len(by_fid):
            print(f"[wave4/prepare_oof] {f_i}/{len(by_fid)} frames ({time.time() - t0:.1f}s)", flush=True)

    mm.flush()
    del mm
    assert all(m is not None for m in meta_all)

    # Sanity check non-zero patches
    mm_chk = np.load(npy_path, mmap_mode="r")
    assert mm_chk.shape == (27134, 5, 256, 160)
    assert int(mm_chk[0, 3].sum()) > 0 and int(mm_chk[-1, 3].sum()) > 0
    del mm_chk

    (cache_dir / "oof_eo_meta.json").write_text(json.dumps(meta_all, ensure_ascii=False), encoding="utf-8")
    stats = {
        "n_oof": len(oof_panels),
        "n_frames": len(by_fid),
        "pos_by_fold": dict(sorted(pos_by_fold.items())),
        "total_pos": sum(pos_by_fold.values()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[wave4/prepare_oof] DONE: {stats}", flush=True)
    return stats


def prepare_test_eo_cache(cache_dir: Path) -> dict:
    t0 = time.time()
    test_panels = json.loads((PROJECT_DIR / "outputs/predictions/stage3_full/stage1_eo_test_panels.json").read_text(encoding="utf-8"))
    te_by_tok = {
        r["panel_token"]: r
        for r in csv.DictReader((PROJECT_DIR / "outputs/predictions/stage3_full_fixed/eo_test_scores.csv").open(encoding="utf-8-sig"))
    }
    assert len(test_panels) == 36752, f"Expected 36752 Test EO panels, got {len(test_panels)}"
    assert len(te_by_tok) == 36752, f"Expected 36752 Test EO CSV rows, got {len(te_by_tok)}"
    assert all(p["panel_token"] in te_by_tok for p in test_panels), "Missing Test panel_token in eo_test_scores.csv"

    by_fid: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for idx, p in enumerate(test_panels):
        by_fid[p["frame_id"]].append((idx, p))

    npy_path = cache_dir / "test_eo_patches.npy"
    mm = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.uint8, shape=(len(test_panels), 5, 256, 160))
    meta_all: list[dict | None] = [None] * len(test_panels)

    test_img_dir = TMP_ROOT / "stage3_test_raw/EO"
    raw_test_dir = PROJECT_DIR / "data/raw/9_30_test_set/test/EO/image"

    for f_i, fid in enumerate(sorted(by_fid), 1):
        img_path = test_img_dir / f"{fid}.jpg"
        if not img_path.is_file():
            img_path = raw_test_dir / f"{fid}.jpg"
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(img_path)

        indexed_panels = by_fid[fid]
        frame_panels = [p for _, p in indexed_panels]
        frame_patches, f_med, f_iqr = extract_eo_frame_context_patches(img_bgr, frame_panels)

        for local_i, (global_i, p) in enumerate(indexed_panels):
            tok = p["panel_token"]
            tr = te_by_tok[tok]
            mm[global_i] = frame_patches[local_i]
            meta_all[global_i] = {
                "idx": global_i,
                "panel_token": tok,
                "frame_id": fid,
                "tier": tr["tier"],
                "rect_width": float(tr["rect_width"]),
                "rect_height": float(tr["rect_height"]),
                "frame_med": round(f_med, 3),
                "frame_iqr": round(f_iqr, 3),
                "score_eo": float(tr["score_eo"]),
                "p_eo_v11_full": float(tr["p_eo_v11_full"]),
                "p_hr_v11_full": float(tr["p_hr_v11_full"]),
                "p_eo_v11_oof3": float(tr["p_eo_v11_oof3"]),
                "p_hr_v11_oof3": float(tr["p_hr_v11_oof3"]),
            }

        if f_i % 200 == 0 or f_i == len(by_fid):
            print(f"[wave4/prepare_test] {f_i}/{len(by_fid)} frames ({time.time() - t0:.1f}s)", flush=True)

    mm.flush()
    del mm
    assert all(m is not None for m in meta_all)

    mm_chk = np.load(npy_path, mmap_mode="r")
    assert mm_chk.shape == (36752, 5, 256, 160)
    assert int(mm_chk[0, 3].sum()) > 0 and int(mm_chk[-1, 3].sum()) > 0
    del mm_chk

    (cache_dir / "test_eo_meta.json").write_text(json.dumps(meta_all, ensure_ascii=False), encoding="utf-8")
    stats = {
        "n_test": len(test_panels),
        "n_frames": len(by_fid),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[wave4/prepare_test] DONE: {stats}", flush=True)
    return stats


def main() -> int:
    cache_dir = TMP_ROOT / "wave4_eo_context"
    cache_dir.mkdir(parents=True, exist_ok=True)
    oof_stats = prepare_oof_eo_cache(cache_dir)
    test_stats = prepare_test_eo_cache(cache_dir)
    report = {"oof": oof_stats, "test": test_stats}
    (cache_dir / "prepare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[wave4/prepare] COMPLETE:", json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
