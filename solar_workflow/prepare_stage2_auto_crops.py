"""Extract perspective-rectified crops and tiered metadata for Stage 1 winning OOF panels on WSL ext4."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from .build_cell_box_gallery import _detect_cells
from .build_step03a_tiered_routing import (
    MIN_VIRTUAL_SIDE,
    TIER_A_CONFIDENCE,
    VIRTUAL_OVERLAP,
    virtual_grid_shape,
)
from .rectify_panel_gallery import (
    _border_edges,
    _edge_angle_length,
    _fallback_quad,
    _ordered,
    _prepare_quad,
    _rectify,
)

TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")


def _build_ir_context_3ch(
    gray_crop: np.ndarray,
    alpha: np.ndarray,
    frame_med: float,
    frame_mad: float,
) -> np.ndarray:
    """Create 3-channel IR context image: (raw_gray, within_panel_z, within_frame_z)."""
    valid = alpha > 0
    if not valid.any():
        return np.zeros((224, 160, 3), dtype=np.uint8)
    vals = gray_crop[valid].astype(np.float32)
    p_med = float(np.median(vals))
    p_mad = float(np.median(np.abs(vals - p_med)))
    p_scale = 1.4826 * p_mad + 2.0
    f_scale = 1.4826 * frame_mad + 2.0

    g_f = gray_crop.astype(np.float32)
    ch0 = g_f.copy()
    ch0[~valid] = p_med

    pz = np.clip((g_f - p_med) / p_scale, -3.0, 6.0)
    ch1 = (pz + 3.0) / 9.0 * 255.0
    ch1[~valid] = 85.0

    fz = np.clip((g_f - frame_med) / f_scale, -3.0, 6.0)
    ch2 = (fz + 3.0) / 9.0 * 255.0
    ch2[~valid] = 85.0

    stacked = np.stack([ch0, ch1, ch2], axis=-1).clip(0, 255).astype(np.uint8)
    interp = cv2.INTER_AREA if min(stacked.shape[:2]) > 224 else cv2.INTER_LINEAR
    return cv2.resize(stacked, (160, 224), interpolation=interp)


def _safe_rectify(
    image: np.ndarray,
    poly: np.ndarray,
    width: int,
    height: int,
    ref_edges: list,
) -> tuple[np.ndarray, int, int, float, str]:
    try:
        quad, method, _ = _prepare_quad(poly, width, height, ref_edges, [])
        if not np.isfinite(quad).all() or not cv2.isContourConvex(np.rint(quad).astype(np.int32).reshape(-1, 1, 2)):
            quad, method = _fallback_quad(_ordered(poly))
        bgra, w, h, _, blank_frac = _rectify(image, quad)
        if max(w, h) > max(width, height) * 1.5:
            raise ValueError(f"oversized quad {w}x{h}")
    except Exception:
        quad, method = _fallback_quad(poly)
        bgra, w, h, _, blank_frac = _rectify(image, quad)
    return bgra, w, h, blank_frac, method


def _process_eo_frame(
    frame_id: str,
    panels: list[dict],
    raw_img_path: Path,
    out_root: Path,
) -> list[dict]:
    rgb = cv2.imread(str(raw_img_path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise FileNotFoundError(raw_img_path)
    height, width = rgb.shape[:2]

    polys = [np.asarray(p["points"], dtype=np.float32).reshape(-1, 2) for p in panels]
    ref_edges = []
    for poly in polys:
        try:
            ord_p = _ordered(poly)
        except ValueError:
            continue
        if len(ord_p) == 4 and not _border_edges(ord_p, width, height):
            for a, b in zip(ord_p, np.roll(ord_p, -1, axis=0)):
                ang, length = _edge_angle_length(a, b)
                mid = (a + b) * 0.5
                ref_edges.append((ang, length, float(mid[0]), float(mid[1])))

    results = []
    for p, poly in zip(panels, polys):
        bgra, w, h, blank_frac, method = _safe_rectify(rgb, poly, width, height, ref_edges)
        if h < w:
            bgra = cv2.rotate(bgra, cv2.ROTATE_90_CLOCKWISE)
        rh, rw = bgra.shape[:2]

        # Standardized whole-panel RGB for YOLO-cls (160x224)
        valid = bgra[:, :, 3] > 0
        color = bgra[:, :, :3].copy()
        if valid.any():
            color[~valid] = np.median(color[valid], axis=0).astype(np.uint8)
        dh, dw = max(0, round(rh * 0.02)), max(0, round(rw * 0.02))
        trimmed = color[dh : max(dh + 2, rh - dh), dw : max(dw + 2, rw - dw)]
        interp = cv2.INTER_AREA if trimmed.shape[0] > 224 else cv2.INTER_LINEAR
        whole_bgr = cv2.resize(trimmed, (160, 224), interpolation=interp)

        # Tier A / B / C routing
        x_lines, y_lines, _, _, conf_x, conf_y = _detect_cells(bgra)
        if (
            x_lines
            and y_lines
            and min(conf_x, conf_y) >= TIER_A_CONFIDENCE
            and 3 <= len(y_lines) - 1 <= 24
            and 3 <= len(x_lines) - 1 <= 24
        ):
            tier = "Tier A"
            grid_rows, grid_cols = len(y_lines) - 1, len(x_lines) - 1
        elif min(rw, rh) >= MIN_VIRTUAL_SIDE:
            tier = "Tier B"
            grid_rows, grid_cols = virtual_grid_shape(rw, rh)
            x_lines = [int(round(rw * c / grid_cols)) for c in range(grid_cols + 1)]
            y_lines = [int(round(rh * r / grid_rows)) for r in range(grid_rows + 1)]
        else:
            tier = "Tier C"
            grid_rows, grid_cols = 0, 0
            x_lines, y_lines = [], []

        fold = p["fold"]
        token = p["panel_token"]
        rect_rel = Path("EO/rectified") / fold / f"{token}.png"
        whole_rel = Path("EO/whole_rgb") / fold / f"{token}.png"
        (out_root / rect_rel).parent.mkdir(parents=True, exist_ok=True)
        (out_root / whole_rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_root / rect_rel), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(out_root / whole_rel), whole_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        results.append({
            **p,
            "quad_method": method,
            "rect_width": int(rw),
            "rect_height": int(rh),
            "blank_fraction": round(float(blank_frac), 4),
            "tier": tier,
            "grid_rows": int(grid_rows),
            "grid_cols": int(grid_cols),
            "x_lines": [int(v) for v in x_lines],
            "y_lines": [int(v) for v in y_lines],
            "rect_path": str(out_root / rect_rel),
            "whole_rgb_path": str(out_root / whole_rel),
        })
    return results


def _process_ir_frame(
    frame_id: str,
    panels: list[dict],
    raw_img_path: Path,
    out_root: Path,
) -> list[dict]:
    bgr = cv2.imread(str(raw_img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(raw_img_path)
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray_full.shape[:2]

    polys = [np.asarray(p["points"], dtype=np.float32).reshape(-1, 2) for p in panels]
    ref_edges = []
    frame_pix = []
    for poly in polys:
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [np.rint(poly).astype(np.int32)], 1)
        vals = gray_full[mask > 0]
        if vals.size:
            frame_pix.append(vals)
        try:
            ord_p = _ordered(poly)
        except ValueError:
            continue
        if len(ord_p) == 4 and not _border_edges(ord_p, width, height):
            for a, b in zip(ord_p, np.roll(ord_p, -1, axis=0)):
                ang, length = _edge_angle_length(a, b)
                mid = (a + b) * 0.5
                ref_edges.append((ang, length, float(mid[0]), float(mid[1])))

    if frame_pix:
        all_vals = np.concatenate(frame_pix).astype(np.float32)
        frame_med = float(np.median(all_vals))
        frame_mad = float(np.median(np.abs(all_vals - frame_med)))
    else:
        frame_med = float(np.median(gray_full))
        frame_mad = float(np.median(np.abs(gray_full.astype(np.float32) - frame_med)))

    results = []
    for p, poly in zip(panels, polys):
        bgra, w, h, blank_frac, method = _safe_rectify(bgr, poly, width, height, ref_edges)
        if h < w:
            bgra = cv2.rotate(bgra, cv2.ROTATE_90_CLOCKWISE)
        rh, rw = bgra.shape[:2]
        gray_crop = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2GRAY)
        alpha = bgra[:, :, 3]
        context_3ch = _build_ir_context_3ch(gray_crop, alpha, frame_med, frame_mad)

        x_lines, y_lines, _, _, conf_x, conf_y = _detect_cells(bgra)
        if (
            x_lines
            and y_lines
            and min(conf_x, conf_y) >= TIER_A_CONFIDENCE
            and 3 <= len(y_lines) - 1 <= 24
            and 3 <= len(x_lines) - 1 <= 24
        ):
            tier = "Tier A"
        elif min(rw, rh) >= MIN_VIRTUAL_SIDE:
            tier = "Tier B"
        else:
            tier = "Tier C"

        fold = p["fold"]
        token = p["panel_token"]
        rect_rel = Path("IR/rectified") / fold / f"{token}.png"
        ctx_rel = Path("IR/context_3ch") / fold / f"{token}.png"
        (out_root / rect_rel).parent.mkdir(parents=True, exist_ok=True)
        (out_root / ctx_rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_root / rect_rel), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(out_root / ctx_rel), context_3ch, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        results.append({
            **p,
            "quad_method": method,
            "rect_width": int(rw),
            "rect_height": int(rh),
            "blank_fraction": round(float(blank_frac), 4),
            "tier": tier,
            "frame_med": round(frame_med, 3),
            "frame_mad": round(frame_mad, 3),
            "rect_path": str(out_root / rect_rel),
            "context_3ch_path": str(out_root / ctx_rel),
        })
    return results


def prepare_crops(project: Path, out_root: Path = TMP_ROOT / "stage2_crops", workers: int = 8) -> dict:
    eval_dir = project / "outputs/evaluations/stage1_module_seg"
    raw_cache = TMP_ROOT / "stage1_module_seg_folds/_raw_images"
    raw_fallback = project / "data/raw/9_16_train_set/train"
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {}
    for modality in ("EO", "IR"):
        panels = json.loads((eval_dir / f"selected_{modality.lower()}_oof_panels.json").read_text(encoding="utf-8"))
        by_frame = defaultdict(list)
        for p in panels:
            by_frame[p["frame_id"]].append(p)

        fn = _process_eo_frame if modality == "EO" else _process_ir_frame
        all_rows = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            for fid in sorted(by_frame):
                img_path = raw_cache / modality / f"{fid}.jpg"
                if not img_path.is_file():
                    img_path = raw_fallback / modality / "image" / f"{fid}.jpg"
                futures.append(pool.submit(fn, fid, by_frame[fid], img_path, out_root))
            for idx, fut in enumerate(as_completed(futures), 1):
                all_rows.extend(fut.result())
                if idx % 200 == 0 or idx == len(futures):
                    print(f"[stage2_crops/{modality}] frames {idx}/{len(futures)}", flush=True)

        all_rows.sort(key=lambda r: (r["fold"], r["frame_id"], r["panel_idx"]))
        assert len(all_rows) == len(panels)
        manifest_path = out_root / f"manifest_{modality.lower()}.json"
        manifest_path.write_text(json.dumps(all_rows, ensure_ascii=False) + "\n", encoding="utf-8")

        tier_counts = Counter(r["tier"] for r in all_rows)
        defect_label = "crack" if modality == "EO" else "hotspot"
        defect_tiers = Counter(r["tier"] for r in all_rows if r["matched_gt_label"] == defect_label)
        fold_tiers = {
            f: dict(Counter(r["tier"] for r in all_rows if r["fold"] == f))
            for f in ("F0", "F1", "F2")
        }
        summary[modality] = {
            "total_panels": len(all_rows),
            "tier_counts": dict(tier_counts),
            "defect_label": defect_label,
            "defect_matched_panels": sum(defect_tiers.values()),
            "defect_tier_counts": dict(defect_tiers),
            "fold_tier_counts": fold_tiers,
            "manifest_path": str(manifest_path),
        }

    sum_path = project / "outputs/evaluations/stage2_crops_summary.json"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    summary = prepare_crops(project, workers=args.workers)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
