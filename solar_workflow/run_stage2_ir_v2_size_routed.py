"""Stage 2-IR v2: Size-routed fusion (min_side < 48 thermal vs >= 48 visual+thermal) and fine log-spaced thresholds."""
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
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from ultralytics import YOLO

from .dataset import load_ground_truth
from .fast_scoring import BinaryThresholdEvaluator
from .fast_scoring import fast_score_tiou as score_tiou
from .run_stage2_ir_hotspot import _logit, _sigmoid, extract_ir_thermal_features
from .scoring import polygon_from_points
from .splits import build_manifest

TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")
FOLDS = ("F0", "F1", "F2")
SIZE_SPLIT_PX = 48
FINE_GRID = sorted({
    round(float(x), 5)
    for x in np.concatenate([
        np.geomspace(0.001, 0.15, 26),
        np.linspace(0.16, 0.80, 22),
        1.0 - np.geomspace(0.005, 0.19, 22),
    ])
})


def _group_balanced_weights(y: np.ndarray, groups: list[str], max_group_boost: float = 5.0) -> np.ndarray:
    n_pos = max(1.0, float((y == 1).sum()))
    n_neg = max(1.0, float((y == 0).sum()))
    pos_group_counts = Counter(g for yi, g in zip(y, groups) if yi == 1)
    max_pos_g = max(pos_group_counts.values()) if pos_group_counts else 1
    sw = np.zeros(len(y), dtype=np.float64)
    base_pos = len(y) / (2.0 * n_pos)
    base_neg = len(y) / (2.0 * n_neg)
    for i, (yi, g) in enumerate(zip(y, groups)):
        if yi == 1:
            boost = min(max_group_boost, math.sqrt(max_pos_g / max(1, pos_group_counts[g])))
            sw[i] = base_pos * boost
        else:
            sw[i] = base_neg
    sw /= sw.mean()
    return sw


def fit_weighted_l2_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray | None = None,
    *,
    c_reg: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mean = X_train.mean(axis=0)
    std = np.maximum(X_train.std(axis=0), 1e-5)
    Xs = np.clip((X_train - mean) / std, -8.0, 8.0)

    if sample_weights is None:
        n_pos = max(1.0, float((y_train == 1).sum()))
        n_neg = max(1.0, float((y_train == 0).sum()))
        sw = np.where(y_train == 1, len(y_train) / (2.0 * n_pos), len(y_train) / (2.0 * n_neg)).astype(np.float64)
        sw /= sw.mean()
    else:
        sw = sample_weights.astype(np.float64)
        sw = sw / sw.mean()

    d = Xs.shape[1]
    l2 = 1.0 / max(c_reg, 1e-5)

    def loss_grad(params: np.ndarray):
        w, b = params[:d], params[d]
        p = _sigmoid(Xs @ w + b)
        eps = 1e-12
        loss = -np.mean(sw * (y_train * np.log(p + eps) + (1.0 - y_train) * np.log(1.0 - p + eps)))
        loss += 0.5 * (l2 / len(y_train)) * float(np.dot(w, w))
        diff = sw * (p - y_train) / len(y_train)
        return float(loss), np.concatenate([Xs.T @ diff + (l2 / len(y_train)) * w, [float(diff.sum())]])

    res = minimize(loss_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 350})
    return mean, std, res.x[:d], float(res.x[d])


def predict_weighted_l2_logreg(model_tuple, X: np.ndarray) -> np.ndarray:
    mean, std, w, b = model_tuple
    Xs = np.clip((X - mean) / std, -8.0, 8.0)
    return _sigmoid(Xs @ w + b).astype(np.float32)


def fit_mlp_weighted(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 40,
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
            loss = criterion(net(x_t[idx]).squeeze(-1), y_t[idx])
            loss.backward()
            opt.step()
        sched.step()

    net.eval()
    with torch.inference_mode():
        logits = net(torch.from_numpy(Xev).to(dev)).squeeze(-1).cpu().numpy()
    return _sigmoid(logits).astype(np.float32)


def _train_predict_large_ir_cls(
    panels: list[dict],
    groups: list[str],
    min_sides: np.ndarray,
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
        if min_sides[idx] >= SIZE_SPLIT_PX:
            idx_by_fold[p["fold"]].append(idx)

    rng = random.Random(20261127)
    for val_fold in FOLDS:
        final_best = project / "outputs/training/stage2_ir_large_cls" / arch / val_fold / "weights/best.pt"
        ds_dir = TMP_ROOT / "stage2_ir_large_cls_folds" / arch / val_fold
        if not final_best.is_file():
            if ds_dir.exists():
                shutil.rmtree(ds_dir)
            for split in ("train", "val"):
                for cls_name in ("normal", "hotspot"):
                    (ds_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

            train_pos_by_g = defaultdict(list)
            train_neg = []
            for i, p in enumerate(panels):
                if p["fold"] == val_fold or min_sides[i] < SIZE_SPLIT_PX:
                    continue
                if p["matched_gt_label"] == "hotspot":
                    train_pos_by_g[groups[i]].append(i)
                elif float(p["best_defect_iou"]) < 0.1:
                    train_neg.append(i)

            # Group-balanced positive sampling inside large-panel train fold
            per_group_target = max(400, min(900, len(train_neg) // max(3, 3 * len(train_pos_by_g))))
            for ni in train_neg:
                src = Path(panels[ni]["context_3ch_path"])
                dst = ds_dir / "train/normal" / src.name
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

            for g, g_idxs in sorted(train_pos_by_g.items()):
                rep = max(1, per_group_target // max(1, len(g_idxs)))
                for r in range(rep):
                    for pi in g_idxs:
                        src = Path(panels[pi]["context_3ch_path"])
                        dst = ds_dir / "train/hotspot" / f"{g}_r{r:02d}_{src.name}"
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

            run_parent = TMP_ROOT / "stage2_ir_large_cls_runs" / arch / val_fold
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
                lr0=0.0008,
                lrf=0.01,
                dropout=0.1,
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
                hotspot_cls = [k for k, v in res.names.items() if v == "hotspot"][0]
                oof_probs[gi] = float(res.probs.data[hotspot_cls].item())
        print(f"[stage2_ir_v2/large_{arch}] {val_fold} scored {len(val_indices)} large panels", flush=True)
    return oof_probs


def _evaluate_ir_fine(
    panels: list[dict],
    scores: np.ndarray,
    evaluator: BinaryThresholdEvaluator,
) -> dict:
    pooled_sweep = []
    for thr in FINE_GRID:
        mask = (scores >= thr).tolist()
        m = evaluator.evaluate(mask)
        pooled_sweep.append({
            "threshold": thr,
            "tiou_hotspot": float(m["per_class"]["hotspot"]["f1"]),
            "hotspot_recall": float(m["per_class"]["hotspot"]["recall"]),
            "hotspot_precision": float(m["per_class"]["hotspot"]["precision"]),
            "tiou_solar_panel": float(m["per_class"]["solar_panel"]["f1"]),
            "hotspot_preds": int(m["per_class"]["hotspot"]["prediction_count"]),
        })
    best_pooled = max(pooled_sweep, key=lambda r: (r["tiou_hotspot"], r["tiou_solar_panel"]))

    pooled_mask = (scores >= best_pooled["threshold"]).tolist()
    pooled_by_fold = {}
    for fold in FOLDS:
        fm = evaluator.evaluate(pooled_mask, allowed_folds={fold})
        pooled_by_fold[fold] = {
            "tiou_hotspot": float(fm["per_class"]["hotspot"]["f1"]),
            "hotspot_recall": float(fm["per_class"]["hotspot"]["recall"]),
            "hotspot_precision": float(fm["per_class"]["hotspot"]["precision"]),
            "tiou_solar_panel": float(fm["per_class"]["solar_panel"]["f1"]),
            "hotspot_preds": int(fm["per_class"]["hotspot"]["prediction_count"]),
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
            f1 = float(tm["per_class"]["hotspot"]["f1"])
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
            "tiou_hotspot": float(fm["per_class"]["hotspot"]["f1"]),
            "hotspot_recall": float(fm["per_class"]["hotspot"]["recall"]),
            "hotspot_precision": float(fm["per_class"]["hotspot"]["precision"]),
            "tiou_solar_panel": float(fm["per_class"]["solar_panel"]["f1"]),
            "hotspot_preds": int(fm["per_class"]["hotspot"]["prediction_count"]),
        }
    nested_pooled = evaluator.evaluate(nested_mask)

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
        "pooled_calibrated": {**best_pooled, "by_fold": pooled_by_fold},
    }


def run_stage2_ir_v2(project: Path, device: str = "0") -> dict:
    t0 = time.time()
    panels = json.loads((TMP_ROOT / "stage2_crops/manifest_ir.json").read_text(encoding="utf-8"))
    v1_rows = {
        r["panel_token"]: r
        for r in csv.DictReader((project / "outputs/evaluations/stage2_ir_hotspot/oof_scores.csv").open(encoding="utf-8-sig"))
    }
    assert len(v1_rows) == len(panels)

    with (project / "docs/train_groups.csv").open(newline="", encoding="utf-8-sig") as stream:
        split_manifest = build_manifest(csv.DictReader(stream))
    fold_by_frame = {row["frame_id"]: row["fold"] for row in split_manifest}
    group_by_frame = {row["frame_id"]: row["group"] for row in split_manifest}
    groups = [group_by_frame[p["frame_id"]] for p in panels]
    min_sides = np.asarray([min(int(p["rect_width"]), int(p["rect_height"])) for p in panels], dtype=np.int32)
    is_large = (min_sides >= SIZE_SPLIT_PX).astype(np.float32)

    p_therm_lr_v1 = np.asarray([float(v1_rows[p["panel_token"]]["p_thermal_lr"]) for p in panels], dtype=np.float32)
    p_therm_mlp_v1 = np.asarray([float(v1_rows[p["panel_token"]]["p_thermal_mlp"]) for p in panels], dtype=np.float32)
    p_therm_v1 = np.asarray([float(v1_rows[p["panel_token"]]["p_thermal"]) for p in panels], dtype=np.float32)
    p_ir_v11_v1 = np.asarray([float(v1_rows[p["panel_token"]]["p_ir_v11"]) for p in panels], dtype=np.float32)
    p_ir_v26_v1 = np.asarray([float(v1_rows[p["panel_token"]]["p_ir_v26"]) for p in panels], dtype=np.float32)
    p_therm_logit_v1 = _sigmoid(0.5 * _logit(p_therm_lr_v1) + 0.5 * _logit(p_therm_mlp_v1)).astype(np.float32)

    # Re-train group-balanced thermal model (v2) with additional frame-gap features
    raw_img_root = TMP_ROOT / "stage1_module_seg_folds/_raw_images/IR"
    if not raw_img_root.is_dir():
        raw_img_root = project / "data/raw/9_16_train_set/train/IR/image"
    X_therm_base, _ = extract_ir_thermal_features(panels, raw_img_root)

    by_frame = defaultdict(list)
    for i, p in enumerate(panels):
        by_frame[p["frame_id"]].append(i)
    # Add gap-to-frame-top1 and gap-to-frame-2nd-max on key excess columns (cols 10, 11, 12, 17, 19)
    extra_gaps = np.zeros((len(panels), 10), dtype=np.float32)
    for idxs in by_frame.values():
        sub = X_therm_base[idxs][:, [10, 11, 12, 17, 19]]
        f_max = sub.max(axis=0)
        extra_gaps[idxs, :5] = sub - f_max
        if len(idxs) > 1:
            part = np.partition(sub, -2, axis=0)[-2]
            extra_gaps[idxs, 5:] = sub - part
    X_therm_v2 = np.hstack([X_therm_base, extra_gaps])

    y_all = np.asarray([1 if p["matched_gt_label"] == "hotspot" else 0 for p in panels], dtype=np.int64)
    clean_mask = np.asarray(
        [(p["matched_gt_label"] == "hotspot") or (float(p["best_defect_iou"]) < 0.1) for p in panels],
        dtype=bool,
    )

    p_therm_lr_v2 = np.zeros(len(panels), dtype=np.float32)
    p_therm_mlp_v2 = np.zeros(len(panels), dtype=np.float32)
    for val_fold in FOLDS:
        tr = np.asarray([p["fold"] != val_fold for p in panels], dtype=bool) & clean_mask
        va = np.asarray([p["fold"] == val_fold for p in panels], dtype=bool)
        tr_groups = [groups[i] for i in np.flatnonzero(tr)]
        sw = _group_balanced_weights(y_all[tr], tr_groups, max_group_boost=4.0)
        lr = fit_weighted_l2_logreg(X_therm_v2[tr], y_all[tr], sample_weights=sw, c_reg=0.15)
        p_therm_lr_v2[va] = predict_weighted_l2_logreg(lr, X_therm_v2[va])
        p_therm_mlp_v2[va] = fit_mlp_weighted(X_therm_v2[tr], y_all[tr], X_therm_v2[va], seed=42, device=f"cuda:{device}")
    p_therm_v2 = _sigmoid(0.5 * _logit(p_therm_lr_v2) + 0.5 * _logit(p_therm_mlp_v2)).astype(np.float32)
    print("[stage2_ir_v2] group-balanced thermal v2 complete", flush=True)

    # Train clean min_side >= 48 visual classifiers
    p_large_v11 = _train_predict_large_ir_cls(panels, groups, min_sides, "yolo11s-cls", project, device=device)
    p_large_v26 = _train_predict_large_ir_cls(panels, groups, min_sides, "yolo26s-cls", project, device=device)

    # Build unified-scale size-routed fusion
    def build_routed_score(p_t_base: np.ndarray, p_vis_large: np.ndarray, p_vis_v1: np.ndarray) -> np.ndarray:
        lt = _logit(p_t_base)
        lv_large = _logit(np.where(is_large > 0.5, np.clip(p_vis_large, 1e-4, 1 - 1e-4), 0.5))
        lv_v1 = _logit(np.where(is_large > 0.5, np.clip(p_vis_v1, 1e-4, 1 - 1e-4), 0.5))

        # Within-frame excess & rank for large panels only (masked 0 for small panels so small uses thermal scale!)
        ex_large = np.zeros(len(panels), dtype=np.float32)
        ex_v1 = np.zeros(len(panels), dtype=np.float32)
        rk_large = np.zeros(len(panels), dtype=np.float32)
        for idxs in by_frame.values():
            if is_large[idxs[0]] > 0.5 or any(is_large[i] > 0.5 for i in idxs):
                l_idxs = [i for i in idxs if is_large[i] > 0.5]
                if l_idxs:
                    va = lv_large[l_idxs]
                    vb = lv_v1[l_idxs]
                    ex_large[l_idxs] = va - float(np.median(va))
                    ex_v1[l_idxs] = vb - float(np.median(vb))
                    if len(l_idxs) > 1:
                        rk_large[l_idxs] = (np.argsort(np.argsort(va)) / float(len(l_idxs) - 1)) - 0.5

        # Common scale features: lt is active for ALL panels; visual features active ONLY when is_large==1
        X_route = np.column_stack([
            lt,
            is_large,
            is_large * lv_large,
            is_large * ex_large,
            is_large * rk_large,
            is_large * lv_v1,
            is_large * ex_v1,
        ])
        out = np.zeros(len(panels), dtype=np.float32)
        for val_fold in FOLDS:
            tr = np.asarray([p["fold"] != val_fold for p in panels], dtype=bool) & clean_mask
            va = np.asarray([p["fold"] == val_fold for p in panels], dtype=bool)
            tr_groups = [groups[i] for i in np.flatnonzero(tr)]
            sw = _group_balanced_weights(y_all[tr], tr_groups, max_group_boost=4.0)
            lr = fit_weighted_l2_logreg(X_route[tr], y_all[tr], sample_weights=sw, c_reg=0.25)
            out[va] = predict_weighted_l2_logreg(lr, X_route[va])
        return out

    p_vis_ens_large = 0.5 * p_large_v11 + 0.5 * p_large_v26
    p_vis_ens_v1 = 0.5 * p_ir_v11_v1 + 0.5 * p_ir_v26_v1

    tracks = {
        "v1_thermal_rethresh": p_therm_v1,
        "v1_thermal_logit_rethresh": p_therm_logit_v1,
        "v2_thermal_balanced": p_therm_v2,
        "v2_size_routed_v11": build_routed_score(p_therm_logit_v1, p_large_v11, p_ir_v11_v1),
        "v2_size_routed_v26": build_routed_score(p_therm_logit_v1, p_large_v26, p_ir_v26_v1),
        "v2_size_routed_ens": build_routed_score(p_therm_logit_v1, p_vis_ens_large, p_vis_ens_v1),
        "v2_size_routed_t2_ens": build_routed_score(p_therm_v2, p_vis_ens_large, p_vis_ens_v1),
        "v2_size_routed_t1_v26": p_therm_v1 + 0.03 * is_large * p_ir_v26_v1,
        "v2_size_routed_t1_ens": p_therm_v1 + 0.03 * is_large * (0.5 * p_ir_v11_v1 + 0.5 * p_ir_v26_v1),
        "v2_size_routed_t2_v26": p_therm_v2 + 0.02 * is_large * p_ir_v26_v1,
    }

    gt_ir = [g for g in load_ground_truth(project / "data/raw/9_16_train_set/train") if g["modality"] == "IR"]
    gt_ir_geom = [{**g, "_geom": polygon_from_points(g["points"])} for g in gt_ir]
    panel_geoms = [polygon_from_points(p["points"]) for p in panels]
    evaluator = BinaryThresholdEvaluator(gt_ir_geom, panels, panel_geoms, "hotspot", fold_by_frame)

    evaluations = {
        name: _evaluate_ir_fine(panels, arr, evaluator)
        for name, arr in tracks.items()
    }

    best_name = max(
        evaluations,
        key=lambda k: (evaluations[k]["nested_oof"]["tiou_hotspot"], evaluations[k]["pooled_calibrated"]["tiou_hotspot"]),
    )

    out_dir = project / "outputs/evaluations/stage2_ir_hotspot_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "oof_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        fieldnames = [
            "fold", "frame_id", "panel_token", "tier", "min_side", "matched_gt_label",
            "best_gt_iou", "best_defect_iou", "p_therm_v1", "p_therm_logit_v1", "p_therm_v2",
            "p_large_v11", "p_large_v26", "p_routed_v11", "p_routed_v26", "p_routed_ens", "p_routed_t2_ens",
            "p_routed_t1_v26", "p_routed_t1_ens", "p_routed_t2_v26",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for i, p in enumerate(panels):
            writer.writerow({
                "fold": p["fold"],
                "frame_id": p["frame_id"],
                "panel_token": p["panel_token"],
                "tier": p["tier"],
                "min_side": int(min_sides[i]),
                "matched_gt_label": p["matched_gt_label"],
                "best_gt_iou": p["best_gt_iou"],
                "best_defect_iou": p["best_defect_iou"],
                "p_therm_v1": round(float(p_therm_v1[i]), 6),
                "p_therm_logit_v1": round(float(p_therm_logit_v1[i]), 6),
                "p_therm_v2": round(float(p_therm_v2[i]), 6),
                "p_large_v11": round(float(p_large_v11[i]), 6),
                "p_large_v26": round(float(p_large_v26[i]), 6),
                "p_routed_v11": round(float(tracks["v2_size_routed_v11"][i]), 6),
                "p_routed_v26": round(float(tracks["v2_size_routed_v26"][i]), 6),
                "p_routed_ens": round(float(tracks["v2_size_routed_ens"][i]), 6),
                "p_routed_t2_ens": round(float(tracks["v2_size_routed_t2_ens"][i]), 6),
                "p_routed_t1_v26": round(float(tracks["v2_size_routed_t1_v26"][i]), 6),
                "p_routed_t1_ens": round(float(tracks["v2_size_routed_t1_ens"][i]), 6),
                "p_routed_t2_v26": round(float(tracks["v2_size_routed_t2_v26"][i]), 6),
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
        "size_split_px": SIZE_SPLIT_PX,
        "evaluations": evaluations,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for k, ev in evaluations.items():
        n = ev["nested_oof"]
        bf = n["by_fold"]
        print(
            f"[IR v2] {k:24s} | nested={n['tiou_hotspot']:.4f} "
            f"(F0={bf['F0']['tiou_hotspot']:.4f}, F1={bf['F1']['tiou_hotspot']:.4f}, F2={bf['F2']['tiou_hotspot']:.4f}) "
            f"| pooled={ev['pooled_calibrated']['tiou_hotspot']:.4f}@{ev['pooled_calibrated']['threshold']}",
            flush=True,
        )
    return summary


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    run_stage2_ir_v2(project, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
