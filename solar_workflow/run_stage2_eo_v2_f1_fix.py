"""Stage 2-EO v2: Fix F1 weak fold via within-frame self-reference PatchCore + high-res localized-aug YOLO-cls + frame-normalized fusion."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .dataset import load_ground_truth
from .fast_scoring import BinaryThresholdEvaluator
from .fast_scoring import fast_score_tiou as score_tiou
from .run_stage2_eo_crack import (
    PATCH_VALID_FRACTION,
    _cell_boxes_with_overlap,
    _embed_resnet18,
    _make_resnet18,
    _prep_patchcore_tensor,
)
from .run_stage2_ir_hotspot import _logit, _sigmoid
from .run_stage2_ir_v2_size_routed import (
    FINE_GRID,
    _group_balanced_weights,
    fit_weighted_l2_logreg,
    predict_weighted_l2_logreg,
)
from .scoring import polygon_from_points
from .splits import build_manifest

TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")
FOLDS = ("F0", "F1", "F2")


def _compute_within_frame_patchcore(panels: list[dict], groups: list[str], device: torch.device) -> np.ndarray:
    """Compute leave-one-panel-out within-frame cell & whole-panel PatchCore distances."""
    t0 = time.time()
    model = _make_resnet18(device)
    rng = random.Random(20261127)
    by_frame = defaultdict(list)
    for i, p in enumerate(panels):
        by_frame[p["frame_id"]].append(i)

    # Output cols: [wf_cell_max, wf_cell_top3, wf_cell_p95, wf_cell_gap, wf_whole_dist]
    wf_feats = np.zeros((len(panels), 5), dtype=np.float32)

    for f_idx, (frame_id, p_indices) in enumerate(sorted(by_frame.items()), 1):
        # Extract whole-panel & cell descriptors for every panel in this frame
        whole_descs: dict[int, torch.Tensor] = {}
        cell_descs: dict[int, list[torch.Tensor]] = {}  # panel_idx -> list of (K_valid, 384) per cell

        w_tensors, w_grids, w_pids = [], [], []
        c_tensors, c_grids, c_pids = [], [], []
        for pi in p_indices:
            p = panels[pi]
            img = cv2.imread(p["rect_path"], cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            wt, wg = _prep_patchcore_tensor(img)
            if wt is not None:
                w_tensors.append(wt)
                w_grids.append(wg)
                w_pids.append(pi)
            if p["tier"] in ("Tier A", "Tier B"):
                for (x0, y0, x1, y1) in _cell_boxes_with_overlap(p):
                    ct, cg = _prep_patchcore_tensor(img[y0:y1, x0:x1])
                    if ct is not None:
                        c_tensors.append(ct)
                        c_grids.append(cg)
                        c_pids.append(pi)

        if w_tensors:
            with torch.inference_mode():
                for s in range(0, len(w_tensors), 256):
                    bt = torch.from_numpy(np.stack(w_tensors[s : s + 256])).to(device)
                    bg = np.stack(w_grids[s : s + 256]) >= PATCH_VALID_FRACTION
                    feat = _embed_resnet18(model, bt)
                    for k, pi in enumerate(w_pids[s : s + 256]):
                        m = torch.from_numpy(bg[k].reshape(-1)).to(device)
                        if m.any():
                            whole_descs[pi] = feat[k][m]

        if c_tensors:
            with torch.inference_mode():
                for s in range(0, len(c_tensors), 256):
                    bt = torch.from_numpy(np.stack(c_tensors[s : s + 256])).to(device)
                    bg = np.stack(c_grids[s : s + 256]) >= PATCH_VALID_FRACTION
                    feat = _embed_resnet18(model, bt)
                    for k, pi in enumerate(c_pids[s : s + 256]):
                        m = torch.from_numpy(bg[k].reshape(-1)).to(device)
                        if int(m.sum()) >= 3:
                            cell_descs.setdefault(pi, []).append(feat[k][m])

        if len(p_indices) >= 2:
            raw_cmax = {}
            for pi in p_indices:
                # Whole-panel leave-one-out distance
                other_w = [whole_descs[pj] for pj in p_indices if pj != pi and pj in whole_descs]
                if pi in whole_descs and other_w:
                    bank_w = torch.cat(other_w, dim=0)
                    sim_w = bank_w @ whole_descs[pi].T
                    d_w = (1.0 - sim_w.max(dim=0).values).clamp_min_(0)
                    top_k = min(3, len(d_w))
                    wf_feats[pi, 4] = float(torch.topk(d_w, top_k).values.mean().item())

                # Cell-level leave-one-out distance
                other_c_list = [
                    vec
                    for pj in p_indices
                    if pj != pi and pj in cell_descs
                    for vec in cell_descs[pj]
                ]
                if pi in cell_descs and other_c_list:
                    bank_c = torch.cat(other_c_list, dim=0)
                    if len(bank_c) > 4096:
                        perm = torch.randperm(len(bank_c), device=device)[:4096]
                        bank_c = bank_c[perm]
                    q_cells = cell_descs[pi]
                    q_all = torch.cat(q_cells, dim=0)
                    sims = []
                    for s in range(0, len(q_all), 2048):
                        sims.append((bank_c @ q_all[s : s + 2048].T).max(dim=0).values)
                    d_all = (1.0 - torch.cat(sims)).clamp_min_(0).cpu().numpy()
                    # Split back per cell
                    pos = 0
                    c_scores = []
                    for c_vec in q_cells:
                        n_v = len(c_vec)
                        cd = d_all[pos : pos + n_v]
                        pos += n_v
                        top3 = np.partition(cd, -3)[-3:]
                        c_scores.append(float(top3.mean()))
                    arr = np.asarray(c_scores, dtype=np.float32)
                    top3_p = np.partition(arr, -min(3, len(arr)))[-min(3, len(arr)) :]
                    wf_feats[pi, 0] = float(arr.max())
                    wf_feats[pi, 1] = float(top3_p.mean())
                    wf_feats[pi, 2] = float(np.quantile(arr, 0.95))
                    raw_cmax[pi] = float(arr.max())

            # Compute gap relative to other panels' wf_cell_max in same frame
            for pi in p_indices:
                others = [v for pj, v in raw_cmax.items() if pj != pi]
                if pi in raw_cmax and others:
                    wf_feats[pi, 3] = raw_cmax[pi] - float(np.median(others))

        if f_idx % 200 == 0 or f_idx == len(by_frame):
            print(f"[stage2_eo_v2/wf_patchcore] frames {f_idx}/{len(by_frame)} ({time.time() - t0:.1f}s)", flush=True)

    # Diagnostic check on G01 (F1) top-1 ranking
    g01_frames = defaultdict(list)
    for i, p in enumerate(panels):
        if groups[i] == "G01":
            g01_frames[p["frame_id"]].append((i, p))
    hits, total = 0, 0
    for fid, items in g01_frames.items():
        if any(p["matched_gt_label"] == "crack" for _, p in items):
            total += 1
            best_i = max(items, key=lambda x: wf_feats[x[0], 0])[0]
            if panels[best_i]["matched_gt_label"] == "crack":
                hits += 1
    print(f"[stage2_eo_v2/wf_patchcore] G01 within-frame top-1 hit by wf_cell_max: {hits}/{total}", flush=True)
    return wf_feats


def _prepare_highres_crops(panels: list[dict], out_dir: Path, workers: int = 12) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [""] * len(panels)

    def make_one(idx: int) -> tuple[int, str]:
        p = panels[idx]
        dst = out_dir / p["fold"] / f"{p['panel_token']}.png"
        if dst.is_file():
            return idx, str(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(p["rect_path"], cv2.IMREAD_UNCHANGED)
        if img is None:
            shutil.copy2(p["whole_rgb_path"], dst)
            return idx, str(dst)
        if img.ndim == 2:
            color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            valid = np.ones(img.shape, dtype=bool)
        elif img.shape[2] == 4:
            color = img[:, :, :3].copy()
            valid = img[:, :, 3] > 0
        else:
            color = img[:, :, :3].copy()
            valid = np.ones(img.shape[:2], dtype=bool)
        if valid.any():
            color[~valid] = np.median(color[valid], axis=0).astype(np.uint8)
        rh, rw = color.shape[:2]
        dh, dw = max(0, round(rh * 0.02)), max(0, round(rw * 0.02))
        trimmed = color[dh : max(dh + 2, rh - dh), dw : max(dw + 2, rw - dw)]
        interp = cv2.INTER_AREA if trimmed.shape[0] > 384 else cv2.INTER_LINEAR
        resized = cv2.resize(trimmed, (256, 384), interpolation=interp)
        cv2.imwrite(str(dst), resized, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        return idx, str(dst)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(make_one, i) for i in range(len(panels))]
        for k, fut in enumerate(as_completed(futs), 1):
            idx, path_str = fut.result()
            paths[idx] = path_str
            if k % 5000 == 0 or k == len(futs):
                print(f"[stage2_eo_v2/highres] {k}/{len(futs)}", flush=True)
    return paths


def _create_localized_crack_cutmix(
    crack_paths: list[str],
    normal_paths: list[str],
    out_dir: Path,
    count: int,
    seed: int,
) -> int:
    """Create localized surface-crack CutMix samples strictly from train-fold panels."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not crack_paths or not normal_paths:
        return 0
    crack_imgs = [cv2.imread(p, cv2.IMREAD_COLOR) for p in crack_paths]
    crack_imgs = [im for im in crack_imgs if im is not None]
    if not crack_imgs:
        return 0

    # Precompute high-gradient focal center for each crack image
    crack_centers = []
    for im in crack_imgs:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.GaussianBlur(np.hypot(gx, gy), (31, 31), 0)
        h, w = mag.shape
        margin_y, margin_x = max(16, h // 8), max(16, w // 8)
        sub = mag[margin_y : h - margin_y, margin_x : w - margin_x]
        cy, cx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        crack_centers.append((cx + margin_x, cy + margin_y))

    created = 0
    for k in range(count):
        ci = rng.randrange(len(crack_imgs))
        src_im = crack_imgs[ci]
        dst_im = cv2.imread(normal_paths[rng.randrange(len(normal_paths))], cv2.IMREAD_COLOR)
        if dst_im is None:
            continue
        h, w = dst_im.shape[:2]
        if src_im.shape[:2] != (h, w):
            src_im = cv2.resize(src_im, (w, h), interpolation=cv2.INTER_LINEAR)

        pw = rng.randint(int(w * 0.16), int(w * 0.38))
        ph = rng.randint(int(h * 0.14), int(h * 0.34))
        fx, fy = crack_centers[ci]
        # Half the time focus around peak gradient, half random crop on crack panel
        if rng.random() < 0.7:
            sx0 = max(0, min(w - pw, fx - pw // 2 + rng.randint(-20, 20)))
            sy0 = max(0, min(h - ph, fy - ph // 2 + rng.randint(-20, 20)))
        else:
            sx0 = rng.randint(0, max(0, w - pw))
            sy0 = rng.randint(0, max(0, h - ph))

        dx0 = rng.randint(0, max(0, w - pw))
        dy0 = rng.randint(0, max(0, h - ph))
        patch = src_im[sy0 : sy0 + ph, sx0 : sx0 + pw].astype(np.float32)

        # Feather alpha mask + slight local illumination match
        mask = np.ones((ph, pw), dtype=np.float32)
        b = max(4, min(pw, ph) // 6)
        mask[:b, :] *= np.linspace(0, 1, b)[:, None]
        mask[-b:, :] *= np.linspace(1, 0, b)[:, None]
        mask[:, :b] *= np.linspace(0, 1, b)[None, :]
        mask[:, -b:] *= np.linspace(1, 0, b)[None, :]
        mask3 = mask[:, :, None]

        target_roi = dst_im[dy0 : dy0 + ph, dx0 : dx0 + pw].astype(np.float32)
        # Match mean brightness mildly so pasting doesn't create an artificial brightness square
        patch_adj = np.clip(patch + 0.5 * (target_roi.mean(axis=(0, 1)) - patch.mean(axis=(0, 1))), 0, 255)
        blended = np.clip(target_roi * (1.0 - mask3) + patch_adj * mask3, 0, 255).astype(np.uint8)
        out_im = dst_im.copy()
        out_im[dy0 : dy0 + ph, dx0 : dx0 + pw] = blended
        cv2.imwrite(str(out_dir / f"cutmix_{k:04d}.png"), out_im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        created += 1
    return created


def _train_predict_eo_hr_cls(
    panels: list[dict],
    groups: list[str],
    highres_paths: list[str],
    arch: str,
    project: Path,
    *,
    epochs: int = 18,
    patience: int = 6,
    batch: int = 64,
    device: str = "0",
) -> np.ndarray:
    weight_path = TMP_ROOT / "weights" / f"{arch}.pt"
    oof_probs = np.zeros(len(panels), dtype=np.float32)
    idx_by_fold = defaultdict(list)
    for idx, p in enumerate(panels):
        idx_by_fold[p["fold"]].append(idx)

    rng = random.Random(20261127)
    for val_fold in FOLDS:
        final_best = project / "outputs/training/stage2_eo_hr_cls" / arch / val_fold / "weights/best.pt"
        ds_dir = TMP_ROOT / "stage2_eo_v2_cls_folds" / arch / val_fold
        if not final_best.is_file():
            if ds_dir.exists():
                shutil.rmtree(ds_dir)
            for split in ("train", "val"):
                for cls_name in ("normal", "crack"):
                    (ds_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

            train_pos_by_g = defaultdict(list)
            train_neg_by_g = defaultdict(list)
            for i, p in enumerate(panels):
                if p["fold"] == val_fold:
                    continue
                if p["matched_gt_label"] == "crack":
                    train_pos_by_g[groups[i]].append(i)
                elif float(p["best_defect_iou"]) < 0.1:
                    train_neg_by_g[groups[i]].append(i)

            # Stratified normal sampling up to ~12,000 across train groups
            selected_neg = []
            per_g_cap = max(1200, 12000 // max(1, len(train_neg_by_g)))
            for g, idxs in sorted(train_neg_by_g.items()):
                sub = list(idxs)
                rng.shuffle(sub)
                selected_neg.extend(sub[:per_g_cap])
            for ni in selected_neg:
                src = Path(highres_paths[ni])
                dst = ds_dir / "train/normal" / src.name
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

            # Group-balanced real cracks (so G07 8 cracks aren't drowned 39:1 by G04 309 cracks)
            real_pos_paths = []
            per_pos_g_target = 1200
            for g, g_idxs in sorted(train_pos_by_g.items()):
                rep = max(1, per_pos_g_target // max(1, len(g_idxs)))
                for r in range(rep):
                    for pi in g_idxs:
                        src = Path(highres_paths[pi])
                        if r == 0:
                            real_pos_paths.append(str(src))
                        dst = ds_dir / "train/crack" / f"{g}_r{r:03d}_{src.name}"
                        try:
                            os.link(src, dst)
                        except OSError:
                            shutil.copy2(src, dst)

            # Localized Crack CutMix augmentation strictly from train-fold panels
            neg_paths_sample = [highres_paths[ni] for ni in selected_neg[:2500]]
            n_cm = _create_localized_crack_cutmix(
                real_pos_paths, neg_paths_sample, ds_dir / "train/crack", count=1200, seed=42
            )
            print(f"[stage2_eo_v2/{arch}/{val_fold}] train neg={len(selected_neg)}, real_pos_groups={ {g: len(v) for g, v in train_pos_by_g.items()} }, cutmix={n_cm}", flush=True)

            for vi in idx_by_fold[val_fold]:
                p = panels[vi]
                if p["matched_gt_label"] == "crack":
                    cls_name = "crack"
                elif float(p["best_defect_iou"]) < 0.1:
                    cls_name = "normal"
                else:
                    continue
                src = Path(highres_paths[vi])
                dst = ds_dir / "val" / cls_name / src.name
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

            run_parent = TMP_ROOT / "stage2_eo_v2_cls_runs" / arch / val_fold
            if (run_parent / "run").exists():
                shutil.rmtree(run_parent / "run")

            model = YOLO(str(weight_path))
            model.train(
                data=str(ds_dir),
                epochs=epochs,
                imgsz=320,
                batch=batch,
                workers=6,
                device=device,
                project=str(run_parent),
                name="run",
                exist_ok=True,
                pretrained=True,
                optimizer="AdamW",
                lr0=0.0008,
                lrf=0.01,
                dropout=0.15,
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
        val_paths = [highres_paths[i] for i in val_indices]
        for s in range(0, len(val_paths), 256):
            chunk_paths = val_paths[s : s + 256]
            chunk_idxs = val_indices[s : s + 256]
            results = cls_model.predict(
                source=chunk_paths,
                imgsz=320,
                batch=64,
                device=device,
                verbose=False,
                save=False,
            )
            for gi, res in zip(chunk_idxs, results):
                crack_cls = [k for k, v in res.names.items() if v == "crack"][0]
                oof_probs[gi] = float(res.probs.data[crack_cls].item())
        print(f"[stage2_eo_v2/hr_{arch}] {val_fold} scored {len(val_indices)} panels", flush=True)
    return oof_probs


def _evaluate_eo_fine(
    panels: list[dict],
    scores: np.ndarray,
    evaluator: BinaryThresholdEvaluator,
) -> dict:
    pooled_sweep = []
    for thr in FINE_GRID:
        m = evaluator.evaluate((scores >= thr).tolist())
        pooled_sweep.append({
            "threshold": thr,
            "tiou_crack": float(m["per_class"]["crack"]["f1"]),
            "crack_recall": float(m["per_class"]["crack"]["recall"]),
            "crack_precision": float(m["per_class"]["crack"]["precision"]),
            "tiou_solar_panel": float(m["per_class"]["solar_panel"]["f1"]),
            "crack_preds": int(m["per_class"]["crack"]["prediction_count"]),
        })
    best_pooled = max(pooled_sweep, key=lambda r: (r["tiou_crack"], r["tiou_solar_panel"]))

    pooled_mask = (scores >= best_pooled["threshold"]).tolist()
    pooled_by_fold = {}
    for fold in FOLDS:
        fm = evaluator.evaluate(pooled_mask, allowed_folds={fold})
        pooled_by_fold[fold] = {
            "tiou_crack": float(fm["per_class"]["crack"]["f1"]),
            "crack_recall": float(fm["per_class"]["crack"]["recall"]),
            "crack_precision": float(fm["per_class"]["crack"]["precision"]),
            "tiou_solar_panel": float(fm["per_class"]["solar_panel"]["f1"]),
            "crack_preds": int(fm["per_class"]["crack"]["prediction_count"]),
        }

    nested_mask = [False] * len(panels)
    nested_thrs = {}
    nested_by_fold = {}
    for val_fold in FOLDS:
        train_folds = {f for f in FOLDS if f != val_fold}
        best_tr_thr = 0.5
        best_tr_f1 = -1.0
        for thr in FINE_GRID:
            tm = evaluator.evaluate((scores >= thr).tolist(), allowed_folds=train_folds)
            f1 = float(tm["per_class"]["crack"]["f1"])
            if f1 > best_tr_f1:
                best_tr_f1 = f1
                best_tr_thr = thr
        nested_thrs[val_fold] = best_tr_thr
        for i, p in enumerate(panels):
            if p["fold"] == val_fold:
                nested_mask[i] = bool(float(scores[i]) >= best_tr_thr)
        fm = evaluator.evaluate(nested_mask, allowed_folds={val_fold})
        nested_by_fold[val_fold] = {
            "threshold": best_tr_thr,
            "tiou_crack": float(fm["per_class"]["crack"]["f1"]),
            "crack_recall": float(fm["per_class"]["crack"]["recall"]),
            "crack_precision": float(fm["per_class"]["crack"]["precision"]),
            "tiou_solar_panel": float(fm["per_class"]["solar_panel"]["f1"]),
            "crack_preds": int(fm["per_class"]["crack"]["prediction_count"]),
        }
    nested_pooled = evaluator.evaluate(nested_mask)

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
        "pooled_calibrated": {**best_pooled, "by_fold": pooled_by_fold},
    }


def run_stage2_eo_v2(project: Path, device: str = "0") -> dict:
    t0 = time.time()
    panels = json.loads((TMP_ROOT / "stage2_crops/manifest_eo.json").read_text(encoding="utf-8"))
    v1_rows = {
        r["panel_token"]: r
        for r in csv.DictReader((project / "outputs/evaluations/stage2_eo_crack/oof_scores.csv").open(encoding="utf-8-sig"))
    }
    assert len(v1_rows) == len(panels)

    with (project / "docs/train_groups.csv").open(newline="", encoding="utf-8-sig") as stream:
        split_manifest = build_manifest(csv.DictReader(stream))
    fold_by_frame = {row["frame_id"]: row["fold"] for row in split_manifest}
    group_by_frame = {row["frame_id"]: row["group"] for row in split_manifest}
    groups = [group_by_frame[p["frame_id"]] for p in panels]

    pc_cell_max = np.asarray([float(v1_rows[p["panel_token"]]["pc_cell_max"]) for p in panels], dtype=np.float32)
    pc_cell_top3 = np.asarray([float(v1_rows[p["panel_token"]]["pc_cell_top3"]) for p in panels], dtype=np.float32)
    p_eo_v11_v1 = np.asarray([float(v1_rows[p["panel_token"]]["p_eo_v11"]) for p in panels], dtype=np.float32)
    p_eo_v26_v1 = np.asarray([float(v1_rows[p["panel_token"]]["p_eo_v26"]) for p in panels], dtype=np.float32)

    dev = torch.device(f"cuda:{device}" if torch.cuda.is_available() else "cpu")

    # Component 1: Within-frame self-reference PatchCore
    wf_feats = _compute_within_frame_patchcore(panels, groups, dev)

    # Component 2: High-res 256x384 + Localized CutMix YOLO-cls (v11 & v26)
    highres_paths = _prepare_highres_crops(panels, TMP_ROOT / "stage2_eo_highres", workers=12)
    p_hr_v11 = _train_predict_eo_hr_cls(panels, groups, highres_paths, "yolo11s-cls", project, device=device)
    p_hr_v26 = _train_predict_eo_hr_cls(panels, groups, highres_paths, "yolo26s-cls", project, device=device)

    # Component 3: Frame-normalized calibration & fusion
    by_frame = defaultdict(list)
    for i, p in enumerate(panels):
        by_frame[p["frame_id"]].append(i)

    def frame_ctx(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lg = _logit(probs)
        ex = np.zeros(len(panels), dtype=np.float32)
        rk = np.zeros(len(panels), dtype=np.float32)
        for idxs in by_frame.values():
            v = lg[idxs]
            ex[idxs] = v - float(np.median(v))
            if len(idxs) > 1:
                rk[idxs] = np.argsort(np.argsort(v)) / float(len(idxs) - 1)
        return lg, ex, rk

    pc_frame_z = np.zeros(len(panels), dtype=np.float32)
    for idxs in by_frame.values():
        v = pc_cell_max[idxs]
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        pc_frame_z[idxs] = (v - med) / (1.4826 * mad + 0.005)

    y_all = np.asarray([1 if p["matched_gt_label"] == "crack" else 0 for p in panels], dtype=np.int64)
    clean_mask = np.asarray(
        [(p["matched_gt_label"] == "crack") or (float(p["best_defect_iou"]) < 0.1) for p in panels],
        dtype=bool,
    )
    area_feat = np.asarray([math.log1p(p["rect_width"] * p["rect_height"]) for p in panels], dtype=np.float32)
    det_feat = np.asarray([float(p["det_score"]) for p in panels], dtype=np.float32)

    def fit_oof_logreg(X: np.ndarray, c_reg: float = 0.25) -> np.ndarray:
        out = np.zeros(len(panels), dtype=np.float32)
        for val_fold in FOLDS:
            tr = np.asarray([p["fold"] != val_fold for p in panels], dtype=bool) & clean_mask
            va = np.asarray([p["fold"] == val_fold for p in panels], dtype=bool)
            tr_groups = [groups[i] for i in np.flatnonzero(tr)]
            sw = _group_balanced_weights(y_all[tr], tr_groups, max_group_boost=4.0)
            lr = fit_weighted_l2_logreg(X[tr], y_all[tr], sample_weights=sw, c_reg=c_reg)
            out[va] = predict_weighted_l2_logreg(lr, X[va])
        return out

    X_wf = np.column_stack([wf_feats, pc_cell_max, pc_cell_top3, pc_frame_z, area_feat, det_feat])
    p_wf_pc = fit_oof_logreg(X_wf, c_reg=0.2)

    lg_hr11, ex_hr11, rk_hr11 = frame_ctx(p_hr_v11)
    lg_hr26, ex_hr26, rk_hr26 = frame_ctx(p_hr_v26)
    lg_v11, ex_v11, rk_v11 = frame_ctx(p_eo_v11_v1)
    lg_v26, ex_v26, rk_v26 = frame_ctx(p_eo_v26_v1)

    # Frame-excess calibrated single models (help F1 overcome logit scale shift)
    p_norm_v11 = fit_oof_logreg(np.column_stack([lg_hr11, ex_hr11, rk_hr11, lg_v11, ex_v11, rk_v11, area_feat]), c_reg=0.25)
    p_norm_v26 = fit_oof_logreg(np.column_stack([lg_hr26, ex_hr26, rk_hr26, lg_v26, ex_v26, rk_v26, area_feat]), c_reg=0.25)

    p_fus_v11 = fit_oof_logreg(np.column_stack([lg_hr11, ex_hr11, rk_hr11, lg_v11, ex_v11, wf_feats, pc_cell_max, pc_frame_z, area_feat, det_feat]), c_reg=0.25)
    p_fus_v26 = fit_oof_logreg(np.column_stack([lg_hr26, ex_hr26, rk_hr26, lg_v26, ex_v26, wf_feats, pc_cell_max, pc_frame_z, area_feat, det_feat]), c_reg=0.25)
    p_fus_all = fit_oof_logreg(np.column_stack([lg_hr11, ex_hr11, rk_hr11, lg_hr26, ex_hr26, rk_hr26, lg_v11, ex_v11, lg_v26, ex_v26, wf_feats, pc_cell_max, pc_frame_z, area_feat, det_feat]), c_reg=0.25)

    tracks = {
        "v1_eo_v26_rethresh": p_eo_v26_v1,
        "v1_eo_v11_rethresh": p_eo_v11_v1,
        "wf_patchcore_only": p_wf_pc,
        "eo_hr_v11": p_hr_v11,
        "eo_hr_v26": p_hr_v26,
        "eo_norm_v11": p_norm_v11,
        "eo_norm_v26": p_norm_v26,
        "eo_v2_fusion_v11": p_fus_v11,
        "eo_v2_fusion_v26": p_fus_v26,
        "eo_v2_fusion_all": p_fus_all,
    }

    gt_eo = [g for g in load_ground_truth(project / "data/raw/9_16_train_set/train") if g["modality"] == "EO"]
    gt_eo_geom = [{**g, "_geom": polygon_from_points(g["points"])} for g in gt_eo]
    panel_geoms = [polygon_from_points(p["points"]) for p in panels]
    evaluator = BinaryThresholdEvaluator(gt_eo_geom, panels, panel_geoms, "crack", fold_by_frame)

    evaluations = {
        name: _evaluate_eo_fine(panels, arr, evaluator)
        for name, arr in tracks.items()
    }

    best_name = max(
        evaluations,
        key=lambda k: (evaluations[k]["nested_oof"]["tiou_crack"], evaluations[k]["pooled_calibrated"]["tiou_crack"]),
    )

    out_dir = project / "outputs/evaluations/stage2_eo_crack_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "oof_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        fieldnames = [
            "fold", "frame_id", "panel_token", "tier", "matched_gt_label", "best_gt_iou", "best_defect_iou",
            "wf_cell_max", "wf_cell_top3", "wf_cell_gap", "wf_whole_dist", "pc_cell_max",
            "p_eo_v11_v1", "p_eo_v26_v1", "p_hr_v11", "p_hr_v26", "p_wf_pc",
            "p_norm_v11", "p_norm_v26", "p_fus_v11", "p_fus_v26", "p_fus_all",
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
                "wf_cell_max": round(float(wf_feats[i, 0]), 6),
                "wf_cell_top3": round(float(wf_feats[i, 1]), 6),
                "wf_cell_gap": round(float(wf_feats[i, 3]), 6),
                "wf_whole_dist": round(float(wf_feats[i, 4]), 6),
                "pc_cell_max": round(float(pc_cell_max[i]), 6),
                "p_eo_v11_v1": round(float(p_eo_v11_v1[i]), 6),
                "p_eo_v26_v1": round(float(p_eo_v26_v1[i]), 6),
                "p_hr_v11": round(float(p_hr_v11[i]), 6),
                "p_hr_v26": round(float(p_hr_v26[i]), 6),
                "p_wf_pc": round(float(p_wf_pc[i]), 6),
                "p_norm_v11": round(float(p_norm_v11[i]), 6),
                "p_norm_v26": round(float(p_norm_v26[i]), 6),
                "p_fus_v11": round(float(p_fus_v11[i]), 6),
                "p_fus_v26": round(float(p_fus_v26[i]), 6),
                "p_fus_all": round(float(p_fus_all[i]), 6),
            })

    best_scores = tracks[best_name]
    nested_thrs = evaluations[best_name]["nested_oof"]["thresholds_by_fold"]
    pooled_thr = evaluations[best_name]["pooled_calibrated"]["threshold"]
    best_nested_preds, best_pooled_preds = [], []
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
        "evaluations": evaluations,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for k, ev in evaluations.items():
        n = ev["nested_oof"]
        bf = n["by_fold"]
        print(
            f"[EO v2] {k:24s} | nested={n['tiou_crack']:.4f} "
            f"(F0={bf['F0']['tiou_crack']:.4f}, F1={bf['F1']['tiou_crack']:.4f}, F2={bf['F2']['tiou_crack']:.4f}) "
            f"| pooled={ev['pooled_calibrated']['tiou_crack']:.4f}@{ev['pooled_calibrated']['threshold']}",
            flush=True,
        )
    return summary


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    run_stage2_eo_v2(project, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
