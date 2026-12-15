"""Stage 2-IR Hot Spot classification: Relative Thermal + Visual YOLO-cls (v11 vs v26) + Fusion."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from ultralytics import YOLO

from .dataset import load_ground_truth
from .fast_scoring import fast_score_tiou as score_tiou
from .scoring import polygon_from_points
from .splits import build_manifest

TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")
FOLDS = ("F0", "F1", "F2")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def fit_l2_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    c_reg: float = 0.2,
    pos_boost: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mean = X_train.mean(axis=0)
    std = np.maximum(X_train.std(axis=0), 1e-5)
    Xs = np.clip((X_train - mean) / std, -8.0, 8.0)

    n_pos = max(1.0, float((y_train == 1).sum()))
    n_neg = max(1.0, float((y_train == 0).sum()))
    w_pos = (len(y_train) / (2.0 * n_pos)) * pos_boost
    w_neg = len(y_train) / (2.0 * n_neg)
    sw = np.where(y_train == 1, w_pos, w_neg).astype(np.float64)
    sw /= sw.mean()

    d = Xs.shape[1]
    l2 = 1.0 / max(c_reg, 1e-5)

    def loss_grad(params: np.ndarray):
        w = params[:d]
        b = params[d]
        z = Xs @ w + b
        p = _sigmoid(z)
        eps = 1e-12
        loss = -np.mean(sw * (y_train * np.log(p + eps) + (1.0 - y_train) * np.log(1.0 - p + eps)))
        loss += 0.5 * (l2 / len(y_train)) * float(np.dot(w, w))
        diff = sw * (p - y_train) / len(y_train)
        grad_w = Xs.T @ diff + (l2 / len(y_train)) * w
        grad_b = float(diff.sum())
        return float(loss), np.concatenate([grad_w, [grad_b]])

    res = minimize(loss_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return mean, std, res.x[:d], float(res.x[d])


def predict_l2_logreg(model_tuple, X: np.ndarray) -> np.ndarray:
    mean, std, w, b = model_tuple
    Xs = np.clip((X - mean) / std, -8.0, 8.0)
    return _sigmoid(Xs @ w + b).astype(np.float32)


def fit_mlp_binary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 35,
    device: str = "cuda:0",
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = X_train.mean(axis=0)
    std = np.maximum(X_train.std(axis=0), 1e-5)
    Xtr = np.clip((X_train - mean) / std, -8.0, 8.0).astype(np.float32)
    Xev = np.clip((X_eval - mean) / std, -8.0, 8.0).astype(np.float32)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    d = Xtr.shape[1]
    net = nn.Sequential(
        nn.Linear(d, 64),
        nn.LayerNorm(64),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(64, 32),
        nn.LayerNorm(32),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(32, 1),
    ).to(dev)

    n_pos = max(1.0, float((y_train == 1).sum()))
    n_neg = max(1.0, float((y_train == 0).sum()))
    pos_weight = torch.tensor([min(25.0, n_neg / n_pos)], device=dev, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_t = torch.from_numpy(Xtr).to(dev)
    y_t = torch.from_numpy(y_train.astype(np.float32)).to(dev)
    bs = 512
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x_t), device=dev)
        for s in range(0, len(x_t), bs):
            idx = perm[s : s + bs]
            opt.zero_grad(set_to_none=True)
            logits = net(x_t[idx]).squeeze(-1)
            loss = criterion(logits, y_t[idx])
            loss.backward()
            opt.step()
        sched.step()

    net.eval()
    with torch.inference_mode():
        logits = net(torch.from_numpy(Xev).to(dev)).squeeze(-1).cpu().numpy()
    return _sigmoid(logits).astype(np.float32)


def extract_ir_thermal_features(panels: list[dict], raw_img_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Compute within-panel, sub-block, connected-hotspot, frame-relative, and spatial-neighbor features."""
    by_frame = defaultdict(list)
    for idx, p in enumerate(panels):
        by_frame[p["frame_id"]].append((idx, p))

    raw_feats = np.zeros((len(panels), 22), dtype=np.float32)
    centroids = np.zeros((len(panels), 2), dtype=np.float32)
    meta_feats = np.zeros((len(panels), 7), dtype=np.float32)

    for frame_id, items in sorted(by_frame.items()):
        img_path = raw_img_root / f"{frame_id}.jpg"
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(img_path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        for idx, p in items:
            pts = np.asarray(p["points"], dtype=np.float32).reshape(-1, 2)
            centroids[idx] = pts.mean(axis=0)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1)
            pix = gray[mask > 0].astype(np.float32)
            if pix.size < 8:
                pix = np.asarray([float(p.get("frame_med", 128.0))], dtype=np.float32)

            q10, q25, q50, q75, q90, q95, q99 = np.quantile(pix, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
            pmax = float(pix.max())
            pmean = float(pix.mean())
            pstd = float(pix.std())
            mad = float(np.median(np.abs(pix - q50)))
            scale = 1.4826 * mad + 2.0
            skew = float(np.mean(((pix - pmean) / max(pstd, 1.0)) ** 3)) if pstd > 1e-3 else 0.0
            hot2 = float(np.mean(pix > q50 + 2.0 * scale))
            hot3 = float(np.mean(pix > q50 + 3.0 * scale))
            hot4 = float(np.mean(pix > q50 + 4.0 * scale))

            # Sub-block & connected hot component features from rectified crop
            rect = cv2.imread(p["rect_path"], cv2.IMREAD_UNCHANGED)
            sub_max_diff, sub_mean_diff, comp_frac, comp_max_z = 0.0, 0.0, 0.0, 0.0
            if rect is not None and rect.ndim == 3:
                rg = cv2.cvtColor(rect[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
                val_mask = (rect[:, :, 3] > 0) if rect.shape[2] == 4 else np.ones(rg.shape, dtype=bool)
                rh, rw = rg.shape
                if val_mask.sum() >= 16:
                    rq50 = float(np.median(rg[val_mask]))
                    rmad = float(np.median(np.abs(rg[val_mask] - rq50)))
                    rscale = 1.4826 * rmad + 2.0
                    hot_bin = ((rg > rq50 + 3.0 * rscale) & val_mask).astype(np.uint8)
                    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(hot_bin, connectivity=8)
                    if n_lbl > 1:
                        areas = stats[1:, cv2.CC_STAT_AREA]
                        best_c = int(np.argmax(areas)) + 1
                        comp_frac = float(areas[best_c - 1] / max(1, int(val_mask.sum())))
                        comp_max_z = float((rg[lbls == best_c].max() - rq50) / rscale)

                    # 3x5 sub-blocks
                    grid_r = 5 if rh >= 30 else 3
                    grid_c = 3 if rw >= 18 else 2
                    b_means, b_p95s = [], []
                    for ri in range(grid_r):
                        y0, y1 = int(ri * rh / grid_r), int((ri + 1) * rh / grid_r)
                        for ci in range(grid_c):
                            x0, x1 = int(ci * rw / grid_c), int((ci + 1) * rw / grid_c)
                            m_blk = val_mask[y0:y1, x0:x1]
                            if m_blk.sum() >= 4:
                                bvals = rg[y0:y1, x0:x1][m_blk]
                                b_means.append(float(bvals.mean()))
                                b_p95s.append(float(np.quantile(bvals, 0.95)))
                    if b_means:
                        sub_mean_diff = max(b_means) - rq50
                        sub_max_diff = max(b_p95s) - rq50

            raw_feats[idx] = np.asarray([
                q10, q25, q50, q75, q90, q95, q99, pmax, pmean, pstd,
                q99 - q50, q95 - q50, pmax - q50, q99 - q90, q95 - q75,
                skew, hot2, hot3, hot4, sub_max_diff, sub_mean_diff, comp_frac,
            ], dtype=np.float32)

            area = float(pix.size)
            meta_feats[idx] = np.asarray([
                math.log1p(area),
                float(p["det_score"]),
                float(p["blank_fraction"]),
                1.0 if p["tier"] == "Tier A" else 0.0,
                1.0 if p["tier"] == "Tier B" else 0.0,
                1.0 if p["tier"] == "Tier C" else 0.0,
                math.log1p(len(items)),
            ], dtype=np.float32)

    # Frame-relative Z-scores, percentile ranks, and 6-NN spatial contrast
    n_raw = raw_feats.shape[1]
    rel_z = np.zeros_like(raw_feats)
    rel_rank = np.zeros_like(raw_feats)
    knn_contrast = np.zeros((len(panels), 8), dtype=np.float32)
    key_cols = [2, 6, 7, 10, 11, 12, 17, 19]  # q50, q99, max, q99-q50, q95-q50, max-q50, hot3, sub_max_diff

    for items in by_frame.values():
        idxs = [idx for idx, _ in items]
        a = raw_feats[idxs]
        med = np.median(a, axis=0)
        mad = np.median(np.abs(a - med), axis=0)
        rel_z[idxs] = (a - med) / (1.4826 * mad + 1.0)
        if len(idxs) > 1:
            for c in range(n_raw):
                order = np.argsort(np.argsort(a[:, c]))
                rel_rank[idxs, c] = order / float(len(idxs) - 1)
            pts_f = centroids[idxs]
            dists = np.linalg.norm(pts_f[:, None, :] - pts_f[None, :, :], axis=-1)
            for local_i, global_i in enumerate(idxs):
                nn_order = np.argsort(dists[local_i])
                nbrs = [j for j in nn_order if j != local_i][:6]
                if nbrs:
                    nbr_med = np.median(a[nbrs][:, key_cols], axis=0)
                    knn_contrast[global_i] = a[local_i, key_cols] - nbr_med

    X = np.nan_to_num(np.hstack([raw_feats, rel_z, rel_rank, knn_contrast, meta_feats]), nan=0.0, posinf=0.0, neginf=0.0)
    return X, centroids


def _train_predict_yolo_cls(
    panels: list[dict],
    arch: str,
    project: Path,
    *,
    epochs: int = 20,
    patience: int = 7,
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
        final_best = project / "outputs/training/stage2_ir_cls" / arch / val_fold / "weights/best.pt"
        ds_dir = TMP_ROOT / "stage2_ir_cls_folds" / arch / val_fold
        if not final_best.is_file():
            if ds_dir.exists():
                shutil.rmtree(ds_dir)
            for split in ("train", "val"):
                for cls_name in ("normal", "hotspot"):
                    (ds_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

            train_pos = [i for i, p in enumerate(panels) if p["fold"] != val_fold and p["matched_gt_label"] == "hotspot"]
            train_neg = [i for i, p in enumerate(panels) if p["fold"] != val_fold and float(p["best_defect_iou"]) < 0.1]
            # Balance positive hotspots ~ 1:3 against normals inside train fold only
            target_pos = max(len(train_pos), min(4500, max(1200, len(train_neg) // 4)))
            rep = max(1, target_pos // max(1, len(train_pos)))

            for ni in train_neg:
                src = Path(panels[ni]["context_3ch_path"])
                dst = ds_dir / "train/normal" / src.name
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
            for r in range(rep):
                for pi in train_pos:
                    src = Path(panels[pi]["context_3ch_path"])
                    dst = ds_dir / "train/hotspot" / f"r{r:02d}_{src.name}"
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

            for vi in idx_by_fold[val_fold]:
                p = panels[vi]
                if p["matched_gt_label"] == "hotspot":
                    cls_name = "hotspot"
                elif float(p["best_defect_iou"]) < 0.1:
                    cls_name = "normal"
                else:
                    continue
                src = Path(p["context_3ch_path"])
                dst = ds_dir / "val" / cls_name / src.name
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

            run_parent = TMP_ROOT / "stage2_ir_cls_runs" / arch / val_fold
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
                hsv_h=0.0,
                hsv_s=0.0,
                hsv_v=0.15,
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

        # Inference on all val_fold panels
        cls_model = YOLO(str(final_best))
        val_indices = idx_by_fold[val_fold]
        val_paths = [panels[i]["context_3ch_path"] for i in val_indices]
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
                hotspot_cls = [k for k, v in names.items() if v == "hotspot"][0]
                oof_probs[gi] = float(res.probs.data[hotspot_cls].item())
        print(f"[stage2_ir/{arch}] {val_fold} scored {len(val_indices)} panels", flush=True)
    return oof_probs


def _evaluate_ir_scores(
    panels: list[dict],
    scores: np.ndarray,
    gt_ir: list[dict],
    fold_by_frame: dict[str, str],
) -> dict:
    gt_ir_geom = [{**g, "_geom": polygon_from_points(g["points"])} for g in gt_ir]
    gt_by_fold = {f: [g for g in gt_ir_geom if fold_by_frame[g["frame_id"]] == f] for f in FOLDS}
    panel_geoms = [polygon_from_points(p["points"]) for p in panels]
    grid = [round(float(t), 3) for t in np.linspace(0.10, 0.96, 44)]

    def build_preds(indices: list[int], thr: float) -> list[dict]:
        out = []
        for i in indices:
            p = panels[i]
            lbl = "hotspot" if float(scores[i]) >= thr else "solar_panel"
            out.append({
                "image_id": p["image_id"],
                "frame_id": p["frame_id"],
                "modality": "IR",
                "label": lbl,
                "points": p["points"],
                "_geom": panel_geoms[i],
                "score": float(scores[i]),
            })
        return out

    # Pooled threshold sweep
    all_idx = list(range(len(panels)))
    pooled_sweep = []
    for thr in grid:
        preds = build_preds(all_idx, thr)
        m = score_tiou(gt_ir_geom, preds)
        pooled_sweep.append({
            "threshold": thr,
            "tiou_hotspot": float(m["per_class"]["hotspot"]["f1"]),
            "hotspot_recall": float(m["per_class"]["hotspot"]["recall"]),
            "hotspot_precision": float(m["per_class"]["hotspot"]["precision"]),
            "tiou_solar_panel": float(m["per_class"]["solar_panel"]["f1"]),
            "ir_mean_tiou": float(m["F1_TIoU"]),
            "hotspot_preds": int(m["per_class"]["hotspot"]["prediction_count"]),
        })
    best_pooled = max(pooled_sweep, key=lambda r: (r["tiou_hotspot"], r["tiou_solar_panel"]))

    # Per-fold at pooled best threshold
    pooled_by_fold = {}
    for fold in FOLDS:
        f_idx = [i for i, p in enumerate(panels) if p["fold"] == fold]
        fm = score_tiou(gt_by_fold[fold], build_preds(f_idx, best_pooled["threshold"]))
        pooled_by_fold[fold] = {
            "tiou_hotspot": float(fm["per_class"]["hotspot"]["f1"]),
            "hotspot_recall": float(fm["per_class"]["hotspot"]["recall"]),
            "hotspot_precision": float(fm["per_class"]["hotspot"]["precision"]),
            "tiou_solar_panel": float(fm["per_class"]["solar_panel"]["f1"]),
            "hotspot_preds": int(fm["per_class"]["hotspot"]["prediction_count"]),
        }

    # Strict nested OOF: choose threshold on the 2 train folds, apply to val_fold
    nested_preds = []
    nested_thrs = {}
    nested_by_fold = {}
    for val_fold in FOLDS:
        tr_idx = [i for i, p in enumerate(panels) if p["fold"] != val_fold]
        va_idx = [i for i, p in enumerate(panels) if p["fold"] == val_fold]
        tr_gt = [g for g in gt_ir_geom if fold_by_frame[g["frame_id"]] != val_fold]
        best_tr_thr = 0.5
        best_tr_f1 = -1.0
        for thr in grid:
            tm = score_tiou(tr_gt, build_preds(tr_idx, thr))
            f1 = float(tm["per_class"]["hotspot"]["f1"])
            if f1 > best_tr_f1:
                best_tr_f1 = f1
                best_tr_thr = thr
        nested_thrs[val_fold] = best_tr_thr
        f_preds = build_preds(va_idx, best_tr_thr)
        nested_preds.extend(f_preds)
        fm = score_tiou(gt_by_fold[val_fold], f_preds)
        nested_by_fold[val_fold] = {
            "threshold": best_tr_thr,
            "tiou_hotspot": float(fm["per_class"]["hotspot"]["f1"]),
            "hotspot_recall": float(fm["per_class"]["hotspot"]["recall"]),
            "hotspot_precision": float(fm["per_class"]["hotspot"]["precision"]),
            "tiou_solar_panel": float(fm["per_class"]["solar_panel"]["f1"]),
            "hotspot_preds": int(fm["per_class"]["hotspot"]["prediction_count"]),
        }
    nested_pooled = score_tiou(gt_ir_geom, nested_preds)

    return {
        "nested_oof": {
            "tiou_hotspot": float(nested_pooled["per_class"]["hotspot"]["f1"]),
            "hotspot_recall": float(nested_pooled["per_class"]["hotspot"]["recall"]),
            "hotspot_precision": float(nested_pooled["per_class"]["hotspot"]["precision"]),
            "tiou_solar_panel": float(nested_pooled["per_class"]["solar_panel"]["f1"]),
            "hotspot_preds": int(nested_pooled["per_class"]["hotspot"]["prediction_count"]),
            "thresholds_by_fold": nested_thrs,
            "by_fold": nested_by_fold,
        },
        "pooled_calibrated": {
            **best_pooled,
            "by_fold": pooled_by_fold,
        },
    }


def run_stage2_ir(project: Path, device: str = "0") -> dict:
    t0 = time.time()
    manifest_path = TMP_ROOT / "stage2_crops/manifest_ir.json"
    panels = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_img_root = TMP_ROOT / "stage1_module_seg_folds/_raw_images/IR"
    if not raw_img_root.is_dir():
        raw_img_root = project / "data/raw/9_16_train_set/train/IR/image"

    with (project / "docs/train_groups.csv").open(newline="", encoding="utf-8-sig") as stream:
        split_manifest = build_manifest(csv.DictReader(stream))
    fold_by_frame = {row["frame_id"]: row["fold"] for row in split_manifest}
    gt_ir = [g for g in load_ground_truth(project / "data/raw/9_16_train_set/train") if g["modality"] == "IR"]

    # Track IR-1: Relative thermal features + LogReg + MLP
    X_therm, _ = extract_ir_thermal_features(panels, raw_img_root)
    y_all = np.asarray([1 if p["matched_gt_label"] == "hotspot" else 0 for p in panels], dtype=np.int64)
    clean_mask = np.asarray(
        [(p["matched_gt_label"] == "hotspot") or (float(p["best_defect_iou"]) < 0.1) for p in panels],
        dtype=bool,
    )

    p_therm_lr = np.zeros(len(panels), dtype=np.float32)
    p_therm_mlp = np.zeros(len(panels), dtype=np.float32)
    for val_fold in FOLDS:
        tr = np.asarray([p["fold"] != val_fold for p in panels], dtype=bool) & clean_mask
        va = np.asarray([p["fold"] == val_fold for p in panels], dtype=bool)
        lr = fit_l2_logreg(X_therm[tr], y_all[tr], c_reg=0.15)
        p_therm_lr[va] = predict_l2_logreg(lr, X_therm[va])
        p_therm_mlp[va] = fit_mlp_binary(X_therm[tr], y_all[tr], X_therm[va], seed=42, device=f"cuda:{device}")
    p_thermal = 0.5 * p_therm_lr + 0.5 * p_therm_mlp
    print("[stage2_ir] Track IR-1 thermal OOF complete", flush=True)

    # Track IR-2: Visual classifiers yolo11s-cls vs yolo26s-cls
    p_v11 = _train_predict_yolo_cls(panels, "yolo11s-cls", project, device=device)
    p_v26 = _train_predict_yolo_cls(panels, "yolo26s-cls", project, device=device)

    # Track IR-3: Fold-safe stacking fusion
    def build_stack_feats(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
        by_frame = defaultdict(list)
        for i, p in enumerate(panels):
            by_frame[p["frame_id"]].append(i)
        la, lb = _logit(p_a), _logit(p_b)
        za = np.zeros(len(panels), dtype=np.float32)
        zb = np.zeros(len(panels), dtype=np.float32)
        ra = np.zeros(len(panels), dtype=np.float32)
        rb = np.zeros(len(panels), dtype=np.float32)
        max_a = np.zeros(len(panels), dtype=np.float32)
        for idxs in by_frame.values():
            va, vb = la[idxs], lb[idxs]
            ma, mada = float(np.median(va)), float(np.median(np.abs(va - np.median(va))))
            mb, madb = float(np.median(vb)), float(np.median(np.abs(vb - np.median(vb))))
            za[idxs] = (va - ma) / (1.4826 * mada + 0.5)
            zb[idxs] = (vb - mb) / (1.4826 * madb + 0.5)
            max_a[idxs] = float(va.max())
            if len(idxs) > 1:
                ra[idxs] = np.argsort(np.argsort(va)) / float(len(idxs) - 1)
                rb[idxs] = np.argsort(np.argsort(vb)) / float(len(idxs) - 1)
        area_feat = np.asarray([math.log1p(p["rect_width"] * p["rect_height"]) for p in panels], dtype=np.float32)
        det_feat = np.asarray([float(p["det_score"]) for p in panels], dtype=np.float32)
        return np.column_stack([la, lb, za, zb, ra, rb, max_a, area_feat, det_feat])

    def run_stack(p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
        Xs = build_stack_feats(p_a, p_b)
        out = np.zeros(len(panels), dtype=np.float32)
        for val_fold in FOLDS:
            tr = np.asarray([p["fold"] != val_fold for p in panels], dtype=bool) & clean_mask
            va = np.asarray([p["fold"] == val_fold for p in panels], dtype=bool)
            lr = fit_l2_logreg(Xs[tr], y_all[tr], c_reg=0.25)
            out[va] = predict_l2_logreg(lr, Xs[va])
        return out

    p_fusion_v11 = run_stack(p_thermal, p_v11)
    p_fusion_v26 = run_stack(p_thermal, p_v26)
    p_fusion_all = run_stack(p_thermal, 0.5 * p_v11 + 0.5 * p_v26)

    tracks = {
        "thermal_relative": p_thermal,
        "yolo11s-cls": p_v11,
        "yolo26s-cls": p_v26,
        "fusion_thermal_v11": p_fusion_v11,
        "fusion_thermal_v26": p_fusion_v26,
        "fusion_thermal_v11_v26": p_fusion_all,
    }
    evaluations = {name: _evaluate_ir_scores(panels, arr, gt_ir, fold_by_frame) for name, arr in tracks.items()}

    best_name = max(
        evaluations,
        key=lambda k: (evaluations[k]["nested_oof"]["tiou_hotspot"], evaluations[k]["pooled_calibrated"]["tiou_hotspot"]),
    )
    out_dir = project / "outputs/evaluations/stage2_ir_hotspot"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save OOF scores CSV
    csv_path = out_dir / "oof_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        fieldnames = [
            "fold", "frame_id", "panel_token", "tier", "matched_gt_label", "best_gt_iou",
            "best_defect_iou", "det_score", "p_thermal_lr", "p_thermal_mlp", "p_thermal",
            "p_ir_v11", "p_ir_v26", "p_fusion_v11", "p_fusion_v26", "p_fusion_all",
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
                "p_thermal_lr": round(float(p_therm_lr[i]), 6),
                "p_thermal_mlp": round(float(p_therm_mlp[i]), 6),
                "p_thermal": round(float(p_thermal[i]), 6),
                "p_ir_v11": round(float(p_v11[i]), 6),
                "p_ir_v26": round(float(p_v26[i]), 6),
                "p_fusion_v11": round(float(p_fusion_v11[i]), 6),
                "p_fusion_v26": round(float(p_fusion_v26[i]), 6),
                "p_fusion_all": round(float(p_fusion_all[i]), 6),
            })

    # Export best OOF predictions (both nested and pooled)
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
            "modality": "IR",
            "points": p["points"],
            "score": sc,
        }
        best_nested_preds.append({**base_obj, "label": "hotspot" if sc >= nested_thrs[p["fold"]] else "solar_panel"})
        best_pooled_preds.append({**base_obj, "label": "hotspot" if sc >= pooled_thr else "solar_panel"})

    (out_dir / "best_ir_nested_oof_predictions.json").write_text(
        json.dumps(best_nested_preds, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "best_ir_pooled_oof_predictions.json").write_text(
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
    print(f"[stage2_ir] DONE best={best_name} nested_tiou_hotspot={evaluations[best_name]['nested_oof']['tiou_hotspot']:.4f} pooled={evaluations[best_name]['pooled_calibrated']['tiou_hotspot']:.4f}", flush=True)
    return summary


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    run_stage2_ir(project, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
