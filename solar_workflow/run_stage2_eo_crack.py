"""Stage 2-EO Crack dual-track comparison: Full 3-fold PatchCore vs Supervised YOLO-cls (v11 vs v26) + Fusion."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18
from ultralytics import YOLO

from .build_step03a_tiered_routing import VIRTUAL_OVERLAP
from .dataset import load_ground_truth
from .fast_scoring import fast_score_tiou as score_tiou
from .run_stage2_ir_hotspot import _logit, fit_l2_logreg, predict_l2_logreg
from .scoring import polygon_from_points
from .splits import build_manifest

TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")
FOLDS = ("F0", "F1", "F2")
IMAGE_SIZE = 224
FEATURE_GRID = 4
MIN_VALID_FRACTION = 0.70
PATCH_VALID_FRACTION = 0.98
CELL_BANK_SIZE = 8192
WHOLE_BANK_SIZE = 4096
MEAN = np.asarray((123.675, 116.280, 103.530), dtype=np.float32)
STD = np.asarray((58.395, 57.120, 57.375), dtype=np.float32)


def _cell_boxes_with_overlap(panel: dict) -> list[tuple[int, int, int, int]]:
    xs = panel["x_lines"]
    ys = panel["y_lines"]
    w = panel["rect_width"]
    h = panel["rect_height"]
    if len(xs) < 2 or len(ys) < 2:
        return []
    overlap_ratio = 0.12 if panel["tier"] == "Tier A" else VIRTUAL_OVERLAP
    pad_frac = overlap_ratio * 0.5
    boxes = []
    for y0, y1 in zip(ys, ys[1:]):
        dy = max(1, int(round((y1 - y0) * pad_frac)))
        cy0, cy1 = max(0, y0 - dy), min(h, y1 + dy)
        for x0, x1 in zip(xs, xs[1:]):
            dx = max(1, int(round((x1 - x0) * pad_frac)))
            cx0, cx1 = max(0, x0 - dx), min(w, x1 + dx)
            if cx1 - cx0 >= 4 and cy1 - cy0 >= 4:
                boxes.append((cx0, cy0, cx1, cy1))
    return boxes


def _prep_patchcore_tensor(crop_bgra: np.ndarray) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    if crop_bgra.ndim == 3 and crop_bgra.shape[2] == 4:
        bgr, valid = crop_bgra[:, :, :3], crop_bgra[:, :, 3] > 0
    elif crop_bgra.ndim == 2:
        bgr, valid = cv2.cvtColor(crop_bgra, cv2.COLOR_GRAY2BGR), np.ones(crop_bgra.shape, dtype=bool)
    else:
        bgr, valid = crop_bgra[:, :, :3], np.ones(crop_bgra.shape[:2], dtype=bool)
    if float(valid.mean()) < MIN_VALID_FRACTION:
        return None, None
    rgb = bgr[:, :, ::-1].copy()
    fill = rgb[valid].mean(axis=0)
    rgb[~valid] = np.clip(fill, 0, 255).astype(np.uint8)

    h, w = rgb.shape[:2]
    scale = min(IMAGE_SIZE / w, IMAGE_SIZE / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.empty((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    canvas[:] = MEAN
    valid_canvas = np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    ox, oy = (IMAGE_SIZE - nw) // 2, (IMAGE_SIZE - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    valid_canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(
        valid.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA
    )
    valid_grid = cv2.resize(valid_canvas, (FEATURE_GRID, FEATURE_GRID), interpolation=cv2.INTER_AREA)
    if int((valid_grid >= PATCH_VALID_FRACTION).sum()) < 3:
        return None, None
    tensor = ((canvas - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)
    return tensor, valid_grid


def _make_resnet18(device: torch.device):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _embed_resnet18(model, batch: torch.Tensor) -> torch.Tensor:
    x = model.maxpool(model.relu(model.bn1(model.conv1(batch))))
    x = model.layer1(x)
    x = model.layer2(x)
    shallow = F.normalize(x, dim=1)
    deep = F.normalize(model.layer3(x), dim=1)
    deep = F.interpolate(deep, size=shallow.shape[-2:], mode="bilinear", align_corners=False)
    fused = F.normalize(torch.cat((shallow, deep), dim=1), dim=1)
    pooled = F.adaptive_avg_pool2d(fused, (FEATURE_GRID, FEATURE_GRID))
    return F.normalize(pooled.flatten(2).transpose(1, 2), dim=-1)


def _run_patchcore_oof(panels: list[dict], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Full 3-fold OOF PatchCore (Tier A+B cell bank + Tier C whole-panel bank)."""
    model = _make_resnet18(device)
    rng = random.Random(20261126)

    # Output feature matrix per panel: [cell_max, cell_top3_mean, cell_p95, cell_std, whole_score, valid_cell_frac]
    pc_raw = np.zeros((len(panels), 6), dtype=np.float32)

    for val_fold in FOLDS:
        t_fold = time.time()
        # 1. Sample normal cells & whole panels strictly from train folds
        train_cell_panels = [
            i for i, p in enumerate(panels)
            if p["fold"] != val_fold
            and p["matched_gt_label"] == "normal"
            and float(p["best_defect_iou"]) < 0.1
            and p["tier"] in ("Tier A", "Tier B")
        ]
        train_whole_panels = [
            i for i, p in enumerate(panels)
            if p["fold"] != val_fold
            and p["matched_gt_label"] == "normal"
            and float(p["best_defect_iou"]) < 0.1
        ]
        rng.shuffle(train_cell_panels)
        rng.shuffle(train_whole_panels)
        sampled_cell_panels = train_cell_panels[:1600]
        sampled_whole_panels = train_whole_panels[:2400]

        cell_vecs = []
        batch_t, batch_g = [], []
        for pi in sampled_cell_panels:
            p = panels[pi]
            img = cv2.imread(p["rect_path"], cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            boxes = _cell_boxes_with_overlap(p)
            rng.shuffle(boxes)
            for (x0, y0, x1, y1) in boxes[:8]:
                t, vg = _prep_patchcore_tensor(img[y0:y1, x0:x1])
                if t is not None:
                    batch_t.append(t)
                    batch_g.append(vg)
                    if len(batch_t) >= 256:
                        with torch.inference_mode():
                            feat = _embed_resnet18(model, torch.from_numpy(np.stack(batch_t)).to(device)).cpu()
                        mask = torch.from_numpy((np.stack(batch_g) >= PATCH_VALID_FRACTION).reshape(-1))
                        cell_vecs.append(feat.reshape(-1, 384)[mask])
                        batch_t, batch_g = [], []
        if batch_t:
            with torch.inference_mode():
                feat = _embed_resnet18(model, torch.from_numpy(np.stack(batch_t)).to(device)).cpu()
            mask = torch.from_numpy((np.stack(batch_g) >= PATCH_VALID_FRACTION).reshape(-1))
            cell_vecs.append(feat.reshape(-1, 384)[mask])

        cell_desc = torch.cat(cell_vecs, dim=0)
        if len(cell_desc) > CELL_BANK_SIZE:
            idx_keep = rng.sample(range(len(cell_desc)), CELL_BANK_SIZE)
            cell_bank = cell_desc[idx_keep].contiguous().to(device)
        else:
            cell_bank = cell_desc.contiguous().to(device)

        whole_vecs = []
        batch_t, batch_g = [], []
        for pi in sampled_whole_panels:
            img = cv2.imread(panels[pi]["rect_path"], cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            t, vg = _prep_patchcore_tensor(img)
            if t is not None:
                batch_t.append(t)
                batch_g.append(vg)
                if len(batch_t) >= 256:
                    with torch.inference_mode():
                        feat = _embed_resnet18(model, torch.from_numpy(np.stack(batch_t)).to(device)).cpu()
                    mask = torch.from_numpy((np.stack(batch_g) >= PATCH_VALID_FRACTION).reshape(-1))
                    whole_vecs.append(feat.reshape(-1, 384)[mask])
                    batch_t, batch_g = [], []
        if batch_t:
            with torch.inference_mode():
                feat = _embed_resnet18(model, torch.from_numpy(np.stack(batch_t)).to(device)).cpu()
            mask = torch.from_numpy((np.stack(batch_g) >= PATCH_VALID_FRACTION).reshape(-1))
            whole_vecs.append(feat.reshape(-1, 384)[mask])

        whole_desc = torch.cat(whole_vecs, dim=0)
        if len(whole_desc) > WHOLE_BANK_SIZE:
            idx_keep = rng.sample(range(len(whole_desc)), WHOLE_BANK_SIZE)
            whole_bank = whole_desc[idx_keep].contiguous().to(device)
        else:
            whole_bank = whole_desc.contiguous().to(device)

        print(f"[stage2_eo/patchcore/{val_fold}] banks built: cell={len(cell_bank)}, whole={len(whole_bank)}", flush=True)

        # 2. Score all val_fold panels
        val_indices = [i for i, p in enumerate(panels) if p["fold"] == val_fold]

        # Whole-panel scoring for all val panels
        w_batch_t, w_batch_g, w_batch_pi = [], [], []

        def flush_whole():
            if not w_batch_t:
                return
            with torch.inference_mode():
                feat = _embed_resnet18(model, torch.from_numpy(np.stack(w_batch_t)).to(device))
                qmask = torch.from_numpy((np.stack(w_batch_g) >= PATCH_VALID_FRACTION).reshape(-1)).to(device)
                q = feat.reshape(-1, 384)[qmask]
                sim = whole_bank @ q.T
                dist = (1.0 - sim.max(dim=0).values).clamp_min_(0).cpu().numpy()
            sflat = np.full(len(w_batch_t) * 16, np.nan, dtype=np.float32)
            sflat[qmask.cpu().numpy()] = dist
            smap = sflat.reshape(len(w_batch_t), 16)
            for k, pi in enumerate(w_batch_pi):
                vals = smap[k][np.isfinite(smap[k])]
                if vals.size:
                    top = np.partition(vals, -min(3, len(vals)))[-min(3, len(vals)) :]
                    pc_raw[pi, 4] = float(top.mean())
            w_batch_t.clear()
            w_batch_g.clear()
            w_batch_pi.clear()

        # Cell-level scoring for Tier A/B val panels
        c_batch_t, c_batch_g, c_batch_pi = [], [], []
        cell_scores_by_panel = defaultdict(list)
        total_cells_by_panel = {}

        def flush_cells():
            if not c_batch_t:
                return
            with torch.inference_mode():
                feat = _embed_resnet18(model, torch.from_numpy(np.stack(c_batch_t)).to(device))
                qmask = torch.from_numpy((np.stack(c_batch_g) >= PATCH_VALID_FRACTION).reshape(-1)).to(device)
                q = feat.reshape(-1, 384)[qmask]
                dists = []
                for s in range(0, len(q), 2048):
                    sim = cell_bank @ q[s : s + 2048].T
                    dists.append((1.0 - sim.max(dim=0).values).clamp_min_(0).cpu())
                dist = torch.cat(dists).numpy()
            sflat = np.full(len(c_batch_t) * 16, np.nan, dtype=np.float32)
            sflat[qmask.cpu().numpy()] = dist
            smap = sflat.reshape(len(c_batch_t), 16)
            for k, pi in enumerate(c_batch_pi):
                vals = smap[k][np.isfinite(smap[k])]
                if vals.size >= 3:
                    top = np.partition(vals, -3)[-3:]
                    cell_scores_by_panel[pi].append(float(top.mean()))
            c_batch_t.clear()
            c_batch_g.clear()
            c_batch_pi.clear()

        for cnt, pi in enumerate(val_indices, 1):
            p = panels[pi]
            img = cv2.imread(p["rect_path"], cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            wt, wg = _prep_patchcore_tensor(img)
            if wt is not None:
                w_batch_t.append(wt)
                w_batch_g.append(wg)
                w_batch_pi.append(pi)
                if len(w_batch_t) >= 256:
                    flush_whole()

            if p["tier"] in ("Tier A", "Tier B"):
                boxes = _cell_boxes_with_overlap(p)
                total_cells_by_panel[pi] = len(boxes)
                for (x0, y0, x1, y1) in boxes:
                    ct, cg = _prep_patchcore_tensor(img[y0:y1, x0:x1])
                    if ct is not None:
                        c_batch_t.append(ct)
                        c_batch_g.append(cg)
                        c_batch_pi.append(pi)
                        if len(c_batch_t) >= 256:
                            flush_cells()
            if cnt % 2000 == 0:
                print(f"[stage2_eo/patchcore/{val_fold}] scored {cnt}/{len(val_indices)} panels", flush=True)

        flush_whole()
        flush_cells()

        for pi in val_indices:
            cs = cell_scores_by_panel.get(pi, [])
            if cs:
                arr = np.asarray(cs, dtype=np.float32)
                top3 = np.partition(arr, -min(3, len(arr)))[-min(3, len(arr)) :]
                pc_raw[pi, 0] = float(arr.max())
                pc_raw[pi, 1] = float(top3.mean())
                pc_raw[pi, 2] = float(np.quantile(arr, 0.95))
                pc_raw[pi, 3] = float(arr.std())
                pc_raw[pi, 5] = float(len(arr) / max(1, total_cells_by_panel.get(pi, len(arr))))
            else:
                # Tier C fallback uses whole-panel PatchCore score
                ws = pc_raw[pi, 4]
                pc_raw[pi, 0] = ws
                pc_raw[pi, 1] = ws
                pc_raw[pi, 2] = ws
                pc_raw[pi, 3] = 0.0
                pc_raw[pi, 5] = 0.0

        print(f"[stage2_eo/patchcore/{val_fold}] finished {len(val_indices)} panels in {time.time() - t_fold:.1f}s", flush=True)

    # Compute frame-relative Z-score & rank + fit fold-safe logistic probability
    by_frame = defaultdict(list)
    for i, p in enumerate(panels):
        by_frame[p["frame_id"]].append(i)
    rel_z = np.zeros((len(panels), 3), dtype=np.float32)
    rel_rank = np.zeros((len(panels), 3), dtype=np.float32)
    for idxs in by_frame.values():
        a = pc_raw[idxs][:, [0, 1, 4]]
        med = np.median(a, axis=0)
        mad = np.median(np.abs(a - med), axis=0)
        rel_z[idxs] = (a - med) / (1.4826 * mad + 0.005)
        if len(idxs) > 1:
            for c in range(3):
                rel_rank[idxs, c] = np.argsort(np.argsort(a[:, c])) / float(len(idxs) - 1)

    tier_feats = np.asarray([
        [
            1.0 if p["tier"] == "Tier A" else 0.0,
            1.0 if p["tier"] == "Tier B" else 0.0,
            1.0 if p["tier"] == "Tier C" else 0.0,
            math.log1p(p["rect_width"] * p["rect_height"]),
            float(p["det_score"]),
        ]
        for p in panels
    ], dtype=np.float32)
    X_pc = np.nan_to_num(np.hstack([pc_raw, rel_z, rel_rank, tier_feats]), nan=0.0)

    y_all = np.asarray([1 if p["matched_gt_label"] == "crack" else 0 for p in panels], dtype=np.int64)
    clean_mask = np.asarray(
        [(p["matched_gt_label"] == "crack") or (float(p["best_defect_iou"]) < 0.1) for p in panels],
        dtype=bool,
    )
    p_pc = np.zeros(len(panels), dtype=np.float32)
    for val_fold in FOLDS:
        tr = np.asarray([p["fold"] != val_fold for p in panels], dtype=bool) & clean_mask
        va = np.asarray([p["fold"] == val_fold for p in panels], dtype=bool)
        lr = fit_l2_logreg(X_pc[tr], y_all[tr], c_reg=0.2)
        p_pc[va] = predict_l2_logreg(lr, X_pc[va])
    return p_pc, pc_raw


def _train_predict_eo_yolo_cls(
    panels: list[dict],
    arch: str,
    project: Path,
    *,
    epochs: int = 25,
    patience: int = 8,
    batch: int = 64,
    device: str = "0",
) -> np.ndarray:
    weight_path = TMP_ROOT / "weights" / f"{arch}.pt"
    if not weight_path.is_file():
        model = YOLO(f"{arch}.pt")
        ckpt = Path(getattr(model, "ckpt_path", f"{arch}.pt"))
        weight_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt, weight_path)

    oof_probs = np.zeros(len(panels), dtype=np.float32)
    idx_by_fold = defaultdict(list)
    for idx, p in enumerate(panels):
        idx_by_fold[p["fold"]].append(idx)

    for val_fold in FOLDS:
        final_best = project / "outputs/training/stage2_eo_cls" / arch / val_fold / "weights/best.pt"
        ds_dir = TMP_ROOT / "stage2_eo_cls_folds" / arch / val_fold
        if not final_best.is_file():
            if ds_dir.exists():
                shutil.rmtree(ds_dir)
            for split in ("train", "val"):
                for cls_name in ("normal", "crack"):
                    (ds_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

            train_pos = [i for i, p in enumerate(panels) if p["fold"] != val_fold and p["matched_gt_label"] == "crack"]
            train_neg = [i for i, p in enumerate(panels) if p["fold"] != val_fold and float(p["best_defect_iou"]) < 0.1]
            #Note: F0 has 310 cracks, F1 has 34, F2 has 8 -> when testing F0, F1+F2 train only has 42 cracks!
            target_pos = max(len(train_pos), min(4500, max(1200, len(train_neg) // 5)))
            rep = max(1, target_pos // max(1, len(train_pos)))

            for ni in train_neg:
                src = Path(panels[ni]["whole_rgb_path"])
                dst = ds_dir / "train/normal" / src.name
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
            for r in range(rep):
                for pi in train_pos:
                    src = Path(panels[pi]["whole_rgb_path"])
                    dst = ds_dir / "train/crack" / f"r{r:03d}_{src.name}"
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

            for vi in idx_by_fold[val_fold]:
                p = panels[vi]
                if p["matched_gt_label"] == "crack":
                    cls_name = "crack"
                elif float(p["best_defect_iou"]) < 0.1:
                    cls_name = "normal"
                else:
                    continue
                src = Path(p["whole_rgb_path"])
                dst = ds_dir / "val" / cls_name / src.name
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

            run_parent = TMP_ROOT / "stage2_eo_cls_runs" / arch / val_fold
            if (run_parent / "run").exists():
                shutil.rmtree(run_parent / "run")

            model = YOLO(str(weight_path))
            model.train(
                data=str(ds_dir),
                epochs=epochs,
                imgsz=224,
                batch=batch,
                workers=6,
                device=device,
                project=str(run_parent),
                name="run",
                exist_ok=True,
                pretrained=True,
                optimizer="AdamW",
                lr0=0.001,
                lrf=0.01,
                patience=patience,
                hsv_h=0.01,
                hsv_s=0.15,
                hsv_v=0.20,
                degrees=10.0,
                flipud=0.5,
                fliplr=0.5,
                erasing=0.1,
                amp=True,
                seed=42,
                plots=False,
                verbose=False,
            )
            best_pt = run_parent / "run/weights/best.pt"
            if not best_pt.is_file():
                best_pt = run_parent / "run/weights/last.pt"
            final_best.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_pt, final_best)
            res_csv = run_parent / "run/results.csv"
            if res_csv.is_file():
                shutil.copy2(res_csv, final_best.parents[1] / "results.csv")
            shutil.rmtree(ds_dir, ignore_errors=True)

        cls_model = YOLO(str(final_best))
        val_indices = idx_by_fold[val_fold]
        val_paths = [panels[i]["whole_rgb_path"] for i in val_indices]
        for s in range(0, len(val_paths), 256):
            chunk_paths = val_paths[s : s + 256]
            chunk_idxs = val_indices[s : s + 256]
            results = cls_model.predict(
                source=chunk_paths,
                imgsz=224,
                batch=128,
                device=device,
                verbose=False,
                save=False,
            )
            for gi, res in zip(chunk_idxs, results):
                names = res.names
                crack_cls = [k for k, v in names.items() if v == "crack"][0]
                oof_probs[gi] = float(res.probs.data[crack_cls].item())
        print(f"[stage2_eo/{arch}] {val_fold} scored {len(val_indices)} panels", flush=True)
    return oof_probs


def _evaluate_eo_scores(
    panels: list[dict],
    scores: np.ndarray,
    gt_eo: list[dict],
    fold_by_frame: dict[str, str],
) -> dict:
    gt_eo_geom = [{**g, "_geom": polygon_from_points(g["points"])} for g in gt_eo]
    gt_by_fold = {f: [g for g in gt_eo_geom if fold_by_frame[g["frame_id"]] == f] for f in FOLDS}
    panel_geoms = [polygon_from_points(p["points"]) for p in panels]
    grid = [round(float(t), 3) for t in np.linspace(0.10, 0.96, 44)]

    def build_preds(indices: list[int], thr: float) -> list[dict]:
        out = []
        for i in indices:
            p = panels[i]
            lbl = "crack" if float(scores[i]) >= thr else "solar_panel"
            out.append({
                "image_id": p["image_id"],
                "frame_id": p["frame_id"],
                "modality": "EO",
                "label": lbl,
                "points": p["points"],
                "_geom": panel_geoms[i],
                "score": float(scores[i]),
            })
        return out

    all_idx = list(range(len(panels)))
    pooled_sweep = []
    for thr in grid:
        preds = build_preds(all_idx, thr)
        m = score_tiou(gt_eo_geom, preds)
        pooled_sweep.append({
            "threshold": thr,
            "tiou_crack": float(m["per_class"]["crack"]["f1"]),
            "crack_recall": float(m["per_class"]["crack"]["recall"]),
            "crack_precision": float(m["per_class"]["crack"]["precision"]),
            "tiou_solar_panel": float(m["per_class"]["solar_panel"]["f1"]),
            "eo_mean_tiou": float(m["F1_TIoU"]),
            "crack_preds": int(m["per_class"]["crack"]["prediction_count"]),
        })
    best_pooled = max(pooled_sweep, key=lambda r: (r["tiou_crack"], r["tiou_solar_panel"]))

    pooled_by_fold = {}
    for fold in FOLDS:
        f_idx = [i for i, p in enumerate(panels) if p["fold"] == fold]
        fm = score_tiou(gt_by_fold[fold], build_preds(f_idx, best_pooled["threshold"]))
        pooled_by_fold[fold] = {
            "tiou_crack": float(fm["per_class"]["crack"]["f1"]),
            "crack_recall": float(fm["per_class"]["crack"]["recall"]),
            "crack_precision": float(fm["per_class"]["crack"]["precision"]),
            "tiou_solar_panel": float(fm["per_class"]["solar_panel"]["f1"]),
            "crack_preds": int(fm["per_class"]["crack"]["prediction_count"]),
        }

    nested_preds = []
    nested_thrs = {}
    nested_by_fold = {}
    for val_fold in FOLDS:
        tr_idx = [i for i, p in enumerate(panels) if p["fold"] != val_fold]
        va_idx = [i for i, p in enumerate(panels) if p["fold"] == val_fold]
        tr_gt = [g for g in gt_eo_geom if fold_by_frame[g["frame_id"]] != val_fold]
        best_tr_thr = 0.5
        best_tr_f1 = -1.0
        for thr in grid:
            tm = score_tiou(tr_gt, build_preds(tr_idx, thr))
            f1 = float(tm["per_class"]["crack"]["f1"])
            if f1 > best_tr_f1:
                best_tr_f1 = f1
                best_tr_thr = thr
        nested_thrs[val_fold] = best_tr_thr
        f_preds = build_preds(va_idx, best_tr_thr)
        nested_preds.extend(f_preds)
        fm = score_tiou(gt_by_fold[val_fold], f_preds)
        nested_by_fold[val_fold] = {
            "threshold": best_tr_thr,
            "tiou_crack": float(fm["per_class"]["crack"]["f1"]),
            "crack_recall": float(fm["per_class"]["crack"]["recall"]),
            "crack_precision": float(fm["per_class"]["crack"]["precision"]),
            "tiou_solar_panel": float(fm["per_class"]["solar_panel"]["f1"]),
            "crack_preds": int(fm["per_class"]["crack"]["prediction_count"]),
        }
    nested_pooled = score_tiou(gt_eo_geom, nested_preds)

    return {
        "nested_oof": {
            "tiou_crack": float(nested_pooled["per_class"]["crack"]["f1"]),
            "crack_recall": float(nested_pooled["per_class"]["crack"]["recall"]),
            "crack_precision": float(nested_pooled["per_class"]["crack"]["precision"]),
            "tiou_solar_panel": float(nested_pooled["per_class"]["solar_panel"]["f1"]),
            "crack_preds": int(nested_pooled["per_class"]["crack"]["prediction_count"]),
            "thresholds_by_fold": nested_thrs,
            "by_fold": nested_by_fold,
        },
        "pooled_calibrated": {
            **best_pooled,
            "by_fold": pooled_by_fold,
        },
    }


def run_stage2_eo(project: Path, device: str = "0") -> dict:
    t0 = time.time()
    manifest_path = TMP_ROOT / "stage2_crops/manifest_eo.json"
    panels = json.loads(manifest_path.read_text(encoding="utf-8"))

    with (project / "docs/train_groups.csv").open(newline="", encoding="utf-8-sig") as stream:
        split_manifest = build_manifest(csv.DictReader(stream))
    fold_by_frame = {row["frame_id"]: row["fold"] for row in split_manifest}
    gt_eo = [g for g in load_ground_truth(project / "data/raw/9_16_train_set/train") if g["modality"] == "EO"]

    dev = torch.device(f"cuda:{device}" if torch.cuda.is_available() else "cpu")

    # Track EO-1: Full 3-fold OOF PatchCore
    p_pc, pc_raw = _run_patchcore_oof(panels, dev)

    # Track EO-2: Supervised classifiers yolo11s-cls vs yolo26s-cls
    p_v11 = _train_predict_eo_yolo_cls(panels, "yolo11s-cls", project, device=device)
    p_v26 = _train_predict_eo_yolo_cls(panels, "yolo26s-cls", project, device=device)

    # Track EO-3: Dual-track fusion (PatchCore local + YOLO global + frame context)
    y_all = np.asarray([1 if p["matched_gt_label"] == "crack" else 0 for p in panels], dtype=np.int64)
    clean_mask = np.asarray(
        [(p["matched_gt_label"] == "crack") or (float(p["best_defect_iou"]) < 0.1) for p in panels],
        dtype=bool,
    )

    def build_stack(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
        by_frame = defaultdict(list)
        for i, p in enumerate(panels):
            by_frame[p["frame_id"]].append(i)
        la, lb = _logit(p_a), _logit(p_b)
        za = np.zeros(len(panels), dtype=np.float32)
        zb = np.zeros(len(panels), dtype=np.float32)
        ra = np.zeros(len(panels), dtype=np.float32)
        rb = np.zeros(len(panels), dtype=np.float32)
        for idxs in by_frame.values():
            va, vb = la[idxs], lb[idxs]
            ma, mada = float(np.median(va)), float(np.median(np.abs(va - np.median(va))))
            mb, madb = float(np.median(vb)), float(np.median(np.abs(vb - np.median(vb))))
            za[idxs] = (va - ma) / (1.4826 * mada + 0.5)
            zb[idxs] = (vb - mb) / (1.4826 * madb + 0.5)
            if len(idxs) > 1:
                ra[idxs] = np.argsort(np.argsort(va)) / float(len(idxs) - 1)
                rb[idxs] = np.argsort(np.argsort(vb)) / float(len(idxs) - 1)
        area_feat = np.asarray([math.log1p(p["rect_width"] * p["rect_height"]) for p in panels], dtype=np.float32)
        det_feat = np.asarray([float(p["det_score"]) for p in panels], dtype=np.float32)
        return np.column_stack([la, lb, za, zb, ra, rb, pc_raw[:, 0], pc_raw[:, 1], pc_raw[:, 4], area_feat, det_feat])

    def run_stack(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
        Xs = build_stack(p_a, p_b)
        out = np.zeros(len(panels), dtype=np.float32)
        for val_fold in FOLDS:
            tr = np.asarray([p["fold"] != val_fold for p in panels], dtype=bool) & clean_mask
            va = np.asarray([p["fold"] == val_fold for p in panels], dtype=bool)
            lr = fit_l2_logreg(Xs[tr], y_all[tr], c_reg=0.25)
            out[va] = predict_l2_logreg(lr, Xs[va])
        return out

    p_fusion_v11 = run_stack(p_pc, p_v11)
    p_fusion_v26 = run_stack(p_pc, p_v26)
    p_fusion_all = run_stack(p_pc, 0.5 * p_v11 + 0.5 * p_v26)

    tracks = {
        "patchcore_3fold": p_pc,
        "yolo11s-cls": p_v11,
        "yolo26s-cls": p_v26,
        "fusion_pc_v11": p_fusion_v11,
        "fusion_pc_v26": p_fusion_v26,
        "fusion_pc_v11_v26": p_fusion_all,
    }
    evaluations = {name: _evaluate_eo_scores(panels, arr, gt_eo, fold_by_frame) for name, arr in tracks.items()}

    best_name = max(
        evaluations,
        key=lambda k: (evaluations[k]["nested_oof"]["tiou_crack"], evaluations[k]["pooled_calibrated"]["tiou_crack"]),
    )
    out_dir = project / "outputs/evaluations/stage2_eo_crack"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "oof_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        fieldnames = [
            "fold", "frame_id", "panel_token", "tier", "matched_gt_label", "best_gt_iou",
            "best_defect_iou", "det_score", "pc_cell_max", "pc_cell_top3", "pc_whole",
            "p_patchcore", "p_eo_v11", "p_eo_v26", "p_fusion_v11", "p_fusion_v26", "p_fusion_all",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for i, p in enumerate(panels):
            writer.writerow({
                "fold": p["fold"],
                "frame_id": p["frame_id"],
                "panel_token": p["panel_token"],
                "tier": p["tier"],
                "matched_gt_label": p["matched_gt_label"],
                "best_gt_iou": p["best_gt_iou"],
                "best_defect_iou": p["best_defect_iou"],
                "det_score": p["det_score"],
                "pc_cell_max": round(float(pc_raw[i, 0]), 6),
                "pc_cell_top3": round(float(pc_raw[i, 1]), 6),
                "pc_whole": round(float(pc_raw[i, 4]), 6),
                "p_patchcore": round(float(p_pc[i]), 6),
                "p_eo_v11": round(float(p_v11[i]), 6),
                "p_eo_v26": round(float(p_v26[i]), 6),
                "p_fusion_v11": round(float(p_fusion_v11[i]), 6),
                "p_fusion_v26": round(float(p_fusion_v26[i]), 6),
                "p_fusion_all": round(float(p_fusion_all[i]), 6),
            })

    best_scores = tracks[best_name]
    nested_thrs = evaluations[best_name]["nested_oof"]["thresholds_by_fold"]
    pooled_thr = evaluations[best_name]["pooled_calibrated"]["threshold"]
    best_nested_preds = []
    best_pooled_preds = []
    for i, p in enumerate(panels):
        sc = float(best_scores[i])
        base_obj = {
            "image_id": p["image_id"],
            "frame_id": p["frame_id"],
            "modality": "EO",
            "points": p["points"],
            "score": sc,
        }
        best_nested_preds.append({**base_obj, "label": "crack" if sc >= nested_thrs[p["fold"]] else "solar_panel"})
        best_pooled_preds.append({**base_obj, "label": "crack" if sc >= pooled_thr else "solar_panel"})

    (out_dir / "best_eo_nested_oof_predictions.json").write_text(
        json.dumps(best_nested_preds, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "best_eo_pooled_oof_predictions.json").write_text(
        json.dumps(best_pooled_preds, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summary = {
        "best_track": best_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "total_panels": len(panels),
        "positive_matched_panels": int(y_all.sum()),
        "evaluations": evaluations,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[stage2_eo] DONE best={best_name} nested_tiou_crack={evaluations[best_name]['nested_oof']['tiou_crack']:.4f} pooled={evaluations[best_name]['pooled_calibrated']['tiou_crack']:.4f}", flush=True)
    return summary


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    run_stage2_eo(project, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
