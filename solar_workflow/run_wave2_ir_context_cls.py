"""Train strict 3-fold 5-channel ConvNeXt-Small & EfficientNetV2-M expanded-context IR classifiers + 4-TTA OOF & Test inference."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from torch.utils.data import DataLoader, Dataset

from .ir_context_patch import augment_context_patch_u8, build_5ch_tensor

cv2.setNumThreads(0)

PROJECT_DIR = Path("/mnt/d/AI/AI cup/solar")
TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")
FOLDS = ("F0", "F1", "F2")


def average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact step-wise average precision in pure NumPy."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_t.sum())
    if n_pos <= 0:
        return 0.0
    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = y_t[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    prec = tp / ranks
    return float(prec[y_sorted == 1].sum() / n_pos)


def best_f1_np(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Compute max binary F1 and its threshold in pure NumPy."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_t.sum())
    if n_pos <= 0:
        return 0.0, 0.5
    order = np.argsort(-y_s, kind="mergesort")
    y_sorted = y_t[order]
    s_sorted = y_s[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    # Only evaluate at distinct score cutpoints
    distinct = np.r_[np.diff(s_sorted) != 0, True]
    tp_d = tp[distinct]
    fp_d = fp[distinct]
    s_d = s_sorted[distinct]
    denom = 2.0 * tp_d + fp_d + (n_pos - tp_d)
    f1s = np.where(denom > 0, (2.0 * tp_d) / denom, 0.0)
    bi = int(np.argmax(f1s))
    return float(f1s[bi]), float(s_d[bi])


def build_5ch_backbone(arch: str, *, pretrained: bool = True) -> nn.Module:
    """Build 5-channel ConvNeXt-Small or EfficientNetV2-M binary classifier."""
    weights = "IMAGENET1K_V1" if pretrained else None
    if arch == "convnext_small":
        model = tvm.convnext_small(weights=weights)
        old_conv: nn.Conv2d = model.features[0][0]
        new_conv = nn.Conv2d(
            5,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            mean_w = old_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight[:, :3] = 0.5 * mean_w.repeat(1, 3, 1, 1)
            new_conv.weight[:, 3:] = 0.1 * mean_w.repeat(1, 2, 1, 1)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        model.features[0][0] = new_conv
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_f, 1))
        return model

    if arch == "efficientnet_v2_m":
        model = tvm.efficientnet_v2_m(weights=weights)
        old_conv = model.features[0][0]
        new_conv = nn.Conv2d(
            5,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            mean_w = old_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight[:, :3] = 0.5 * mean_w.repeat(1, 3, 1, 1)
            new_conv.weight[:, 3:] = 0.1 * mean_w.repeat(1, 2, 1, 1)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        model.features[0][0] = new_conv
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_f, 1))
        return model

    raise ValueError(f"Unsupported arch: {arch!r}")


class ContextTrainDataset(Dataset):
    def __init__(
        self,
        patches: np.ndarray,
        meta: list[dict],
        indices: np.ndarray,
        seed: int,
    ) -> None:
        self.patches = patches
        self.meta = meta
        self.indices = indices
        self.seed = seed

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = int(self.indices[item])
        m = self.meta[idx]
        lbl = int(m["y"])
        rng = np.random.default_rng(self.seed * 1_000_003 + item * 7919 + idx)
        aug_u8, med_shift = augment_context_patch_u8(self.patches[idx], lbl, rng)
        ten = build_5ch_tensor(aug_u8, float(m["frame_med"]) + med_shift, float(m["frame_iqr"]))
        return torch.from_numpy(ten), torch.tensor(float(lbl), dtype=torch.float32)


class ContextEvalDataset(Dataset):
    def __init__(
        self,
        patches: np.ndarray,
        meta: list[dict],
        indices: np.ndarray,
        view: int = 0,
    ) -> None:
        self.patches = patches
        self.meta = meta
        self.indices = indices
        self.view = view

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> torch.Tensor:
        idx = int(self.indices[item])
        p = self.patches[idx]
        if self.view == 1:
            p = p[:, :, ::-1].copy()
        elif self.view == 2:
            p = p[:, ::-1, :].copy()
        elif self.view == 3:
            p = p[:, ::-1, ::-1].copy()
        m = self.meta[idx]
        ten = build_5ch_tensor(p, float(m["frame_med"]), float(m["frame_iqr"]))
        return torch.from_numpy(ten)


@torch.no_grad()
def predict_single_view(
    model: nn.Module,
    patches: np.ndarray,
    meta: list[dict],
    indices: np.ndarray,
    view: int,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 6,
) -> np.ndarray:
    model.eval()
    ds = ContextEvalDataset(patches, meta, indices, view=view)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    preds = []
    for xb in dl:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb).squeeze(1)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        preds.append(probs)
    return np.concatenate(preds, axis=0).astype(np.float32)


def predict_4tta(
    weights_path: Path,
    arch: str,
    patches: np.ndarray,
    meta: list[dict],
    indices: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model = build_5ch_backbone(arch, pretrained=False).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    views = np.stack(
        [predict_single_view(model, patches, meta, indices, v, device) for v in range(4)],
        axis=0,
    )
    del model
    torch.cuda.empty_cache()
    return views.mean(axis=0).astype(np.float32), views.max(axis=0).astype(np.float32)


def _sample_epoch_indices(
    pos_idx: np.ndarray,
    hard_neg_idx: np.ndarray,
    neg_idx: np.ndarray,
    epoch: int,
    *,
    n_pos: int = 800,
    n_hard: int = 2000,
    n_all_neg: int = 2000,
) -> np.ndarray:
    rng = np.random.default_rng(42 + epoch)
    reps, rem = divmod(n_pos, len(pos_idx))
    pos_chunks = [rng.permutation(pos_idx) for _ in range(reps)]
    if rem > 0:
        pos_chunks.append(rng.choice(pos_idx, size=rem, replace=False))
    pos_draw = np.concatenate(pos_chunks)
    hard_draw = rng.choice(hard_neg_idx, size=n_hard, replace=(len(hard_neg_idx) < n_hard))
    neg_draw = rng.choice(neg_idx, size=n_all_neg, replace=(len(neg_idx) < n_all_neg))
    out = np.concatenate([pos_draw, hard_draw, neg_draw])
    return rng.permutation(out)


def train_one_fold(
    arch: str,
    fold: str,
    patches: np.ndarray,
    meta: list[dict],
    device: torch.device,
    *,
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 1.5e-4,
    force: bool = False,
    ap_guard: bool = True,
) -> Path:
    out_dir = PROJECT_DIR / "outputs/training/wave2_ir_context" / arch / fold
    out_dir.mkdir(parents=True, exist_ok=True)
    best_pt = out_dir / "best.pt"
    if best_pt.is_file() and not force:
        print(f"[SKIP train] {arch}/{fold} already exists -> {best_pt}", flush=True)
        return best_pt

    train_idx = np.array([i for i, m in enumerate(meta) if m["fold"] != fold], dtype=np.int64)
    val_idx = np.array([i for i, m in enumerate(meta) if m["fold"] == fold], dtype=np.int64)
    y_train = np.array([meta[i]["y"] for i in train_idx], dtype=np.int64)
    y_val = np.array([meta[i]["y"] for i in val_idx], dtype=np.int64)

    pos_idx = train_idx[y_train == 1]
    neg_idx = train_idx[y_train == 0]
    neg_scores = np.array([float(meta[i]["local_hp_max"]) + 0.5 * float(meta[i]["nb_rel_mean"]) for i in neg_idx], dtype=np.float32)
    top_k = max(1, int(math.ceil(0.15 * len(neg_idx))))
    hard_neg_idx = neg_idx[np.argsort(-neg_scores)[:top_k]]

    print(
        f"[Train {arch}/{fold}] train={len(train_idx)} (pos={len(pos_idx)}, hard_neg={len(hard_neg_idx)}) | "
        f"val={len(val_idx)} (pos={int(y_val.sum())})",
        flush=True,
    )

    torch.manual_seed(42)
    model = build_5ch_backbone(arch, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    warmup_epochs = 2

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    best_ap = -1.0
    best_ep = -1
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        ep_indices = _sample_epoch_indices(pos_idx, hard_neg_idx, neg_idx, ep)
        ds_tr = ContextTrainDataset(patches, meta, ep_indices, seed=1000 * ep + (0 if arch == "convnext_small" else 500))
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=False)

        model.train()
        loss_sum = 0.0
        n_items = 0
        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb).squeeze(1)
            logits_f = logits.float()
            y_smooth = yb * 0.98 + 0.01
            bce_raw = bce_fn(logits_f, y_smooth)
            probs = torch.sigmoid(logits_f)
            pt = probs * yb + (1.0 - probs) * (1.0 - yb)
            loss = ((1.0 - pt).clamp(min=0.0, max=1.0) * bce_raw).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(yb)
            n_items += len(yb)

        scheduler.step()
        train_loss = loss_sum / max(1, n_items)

        val_probs = predict_single_view(model, patches, meta, val_idx, 0, device)
        val_ap = average_precision_np(y_val, val_probs)
        val_f1, val_thr = best_f1_np(y_val, val_probs)
        dt = time.time() - t_ep
        history.append(
            {
                "epoch": ep,
                "train_loss": round(train_loss, 6),
                "val_ap": round(val_ap, 6),
                "val_f1": round(val_f1, 6),
                "val_thr": round(val_thr, 6),
                "elapsed_s": round(dt, 2),
            }
        )
        mark = ""
        if val_ap > best_ap:
            best_ap = val_ap
            best_ep = ep
            torch.save({"model": model.state_dict(), "arch": arch, "fold": fold, "epoch": ep, "val_ap": val_ap, "val_f1": val_f1}, best_pt)
            mark = " *BEST*"
        print(f"  ep {ep:2d}/{epochs} | loss={train_loss:.4f} | val_ap={val_ap:.4f} | val_f1={val_f1:.4f}@{val_thr:.3f} | {dt:.1f}s{mark}", flush=True)

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[Done {arch}/{fold}] best_ep={best_ep}, best_val_ap={best_ap:.4f} -> {best_pt}", flush=True)
    if ap_guard and arch == "convnext_small":
        if fold == "F0" and best_ap < 0.75:
            raise RuntimeError(f"Re-plan guard triggered: convnext_small/F0 val_ap={best_ap:.4f} < 0.75")
        if fold == "F2" and best_ap < 0.50:
            raise RuntimeError(f"Re-plan guard triggered: convnext_small/F2 val_ap={best_ap:.4f} < 0.50")
    return best_pt


def smoke_check_backbones(device: torch.device) -> None:
    x = torch.randn(2, 5, 192, 128, device=device)
    for arch in ("convnext_small", "efficientnet_v2_m"):
        m = build_5ch_backbone(arch, pretrained=True).to(device).eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
        assert y.shape == (2, 1) and torch.isfinite(y).all(), f"Bad smoke check output for {arch}: {y.shape}"
        del m
    torch.cuda.empty_cache()
    print("[Smoke check] ConvNeXt-Small & EfficientNetV2-M 5ch pretrained weights + forward (2,5,192,128)->(2,1) OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-ap-guard", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    smoke_check_backbones(device)

    cache_dir = TMP_ROOT / "wave2_ir_context"
    oof_patches = np.load(cache_dir / "oof_patches.npy")  # load into RAM (~1.83 GB)
    oof_meta = json.loads((cache_dir / "oof_meta.json").read_text(encoding="utf-8"))
    assert len(oof_patches) == len(oof_meta) == 24883

    weights_map: dict[tuple[str, str], Path] = {}
    for arch in ("convnext_small", "efficientnet_v2_m"):
        for fold in FOLDS:
            weights_map[(arch, fold)] = train_one_fold(
                arch,
                fold,
                oof_patches,
                oof_meta,
                device,
                force=args.force,
                ap_guard=(not args.no_ap_guard),
            )

    # 4-TTA OOF inference
    n_oof = len(oof_meta)
    oof_res: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "convnext_small": (np.zeros(n_oof, dtype=np.float32), np.zeros(n_oof, dtype=np.float32)),
        "efficientnet_v2_m": (np.zeros(n_oof, dtype=np.float32), np.zeros(n_oof, dtype=np.float32)),
    }
    for arch in ("convnext_small", "efficientnet_v2_m"):
        for fold in FOLDS:
            val_idx = np.array([i for i, m in enumerate(oof_meta) if m["fold"] == fold], dtype=np.int64)
            mean_p, max_p = predict_4tta(weights_map[(arch, fold)], arch, oof_patches, oof_meta, val_idx, device)
            oof_res[arch][0][val_idx] = mean_p
            oof_res[arch][1][val_idx] = max_p
            print(f"[OOF 4-TTA] {arch}/{fold}: n={len(val_idx)} ap={average_precision_np([oof_meta[i]['y'] for i in val_idx], mean_p):.4f}", flush=True)

    oof_rows = []
    cnx_m, cnx_x = oof_res["convnext_small"]
    eff_m, eff_x = oof_res["efficientnet_v2_m"]
    for i, m in enumerate(oof_meta):
        ens = 0.5 * float(cnx_m[i]) + 0.5 * float(eff_m[i])
        oof_rows.append(
            {
                "fold": m["fold"],
                "frame_id": m["frame_id"],
                "panel_token": m["panel_token"],
                "y": m["y"],
                "p_cnx_mean": round(float(cnx_m[i]), 6),
                "p_cnx_max": round(float(cnx_x[i]), 6),
                "p_eff_mean": round(float(eff_m[i]), 6),
                "p_eff_max": round(float(eff_x[i]), 6),
                "p_ctx_ens": round(ens, 6),
            }
        )

    oof_out = PROJECT_DIR / "outputs/evaluations/wave2_ir_context/oof_context_scores.csv"
    oof_out.parent.mkdir(parents=True, exist_ok=True)
    with oof_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(oof_rows[0].keys()))
        w.writeheader()
        w.writerows(oof_rows)
    print(f"[Wave2] Saved OOF context scores -> {oof_out}", flush=True)

    del oof_patches
    gc.collect()

    # 4-TTA Test inference (all 6 models on all 27,640 Test panels)
    test_patches = np.load(cache_dir / "test_patches.npy")
    test_meta = json.loads((cache_dir / "test_meta.json").read_text(encoding="utf-8"))
    all_test_idx = np.arange(len(test_meta), dtype=np.int64)
    assert len(test_patches) == len(test_meta) == 27640

    test_fold_preds: dict[tuple[str, str], np.ndarray] = {}
    for arch in ("convnext_small", "efficientnet_v2_m"):
        for fold in FOLDS:
            t_inf = time.time()
            mean_p, _ = predict_4tta(weights_map[(arch, fold)], arch, test_patches, test_meta, all_test_idx, device)
            test_fold_preds[(arch, fold)] = mean_p
            print(f"[Test 4-TTA] {arch}/{fold}: 27,640 panels in {time.time()-t_inf:.1f}s (>=0.50: {int((mean_p>=0.50).sum())})", flush=True)

    test_rows = []
    for i, m in enumerate(test_meta):
        c0, c1, c2 = float(test_fold_preds[("convnext_small", "F0")][i]), float(test_fold_preds[("convnext_small", "F1")][i]), float(test_fold_preds[("convnext_small", "F2")][i])
        e0, e1, e2 = float(test_fold_preds[("efficientnet_v2_m", "F0")][i]), float(test_fold_preds[("efficientnet_v2_m", "F1")][i]), float(test_fold_preds[("efficientnet_v2_m", "F2")][i])
        cm = (c0 + c1 + c2) / 3.0
        em = (e0 + e1 + e2) / 3.0
        test_rows.append(
            {
                "frame_id": m["frame_id"],
                "panel_token": m["panel_token"],
                "is_pseudo_color": m["is_pseudo_color"],
                "p_cnx_F0": round(c0, 6),
                "p_cnx_F1": round(c1, 6),
                "p_cnx_F2": round(c2, 6),
                "p_cnx_mean": round(cm, 6),
                "p_eff_F0": round(e0, 6),
                "p_eff_F1": round(e1, 6),
                "p_eff_F2": round(e2, 6),
                "p_eff_mean": round(em, 6),
                "p_ctx_ens": round(0.5 * cm + 0.5 * em, 6),
            }
        )

    test_out = PROJECT_DIR / "outputs/predictions/wave2_ir_context/test_context_scores.csv"
    test_out.parent.mkdir(parents=True, exist_ok=True)
    with test_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(test_rows[0].keys()))
        w.writeheader()
        w.writerows(test_rows)
    print(f"[Wave2] Saved Test context scores -> {test_out} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
