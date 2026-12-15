"""Train strict 3-fold 5-channel Swin-V2-S expanded-context IR classifier + 4-TTA OOF & Test inference."""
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
from torch.utils.data import DataLoader

from .run_wave2_ir_context_cls import (
    FOLDS,
    PROJECT_DIR,
    TMP_ROOT,
    ContextEvalDataset,
    ContextTrainDataset,
    _sample_epoch_indices,
    average_precision_np,
    best_f1_np,
)

cv2.setNumThreads(0)


def build_5ch_swin_v2_s(*, pretrained: bool = True) -> nn.Module:
    """Build 5-channel Swin-V2-S binary classifier."""
    weights = "IMAGENET1K_V1" if pretrained else None
    model = tvm.swin_v2_s(weights=weights)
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
    in_f = model.head.in_features
    model.head = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_f, 1))
    return model


@torch.no_grad()
def predict_single_view_swin(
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
        preds.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def predict_4tta_swin(
    weights_path: Path,
    patches: np.ndarray,
    meta: list[dict],
    indices: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model = build_5ch_swin_v2_s(pretrained=False).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    views = np.stack(
        [predict_single_view_swin(model, patches, meta, indices, v, device) for v in range(4)],
        axis=0,
    )
    del model
    torch.cuda.empty_cache()
    return views.mean(axis=0).astype(np.float32), views.max(axis=0).astype(np.float32)


def train_swin_one_fold(
    fold: str,
    patches: np.ndarray,
    meta: list[dict],
    device: torch.device,
    *,
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 1.2e-4,
    force: bool = False,
    ap_guard: bool = True,
) -> Path:
    out_dir = PROJECT_DIR / "outputs/training/wave2_ir_context/swin_v2_s" / fold
    out_dir.mkdir(parents=True, exist_ok=True)
    best_pt = out_dir / "best.pt"
    if best_pt.is_file() and not force:
        print(f"[SKIP train] swin_v2_s/{fold} already exists -> {best_pt}", flush=True)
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
        f"[Train swin_v2_s/{fold}] train={len(train_idx)} (pos={len(pos_idx)}, hard_neg={len(hard_neg_idx)}) | "
        f"val={len(val_idx)} (pos={int(y_val.sum())})",
        flush=True,
    )

    torch.manual_seed(142)
    model = build_5ch_swin_v2_s(pretrained=True).to(device)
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
        ds_tr = ContextTrainDataset(patches, meta, ep_indices, seed=2000 * ep + 77)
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

        val_probs = predict_single_view_swin(model, patches, meta, val_idx, 0, device)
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
            torch.save({"model": model.state_dict(), "arch": "swin_v2_s", "fold": fold, "epoch": ep, "val_ap": val_ap, "val_f1": val_f1}, best_pt)
            mark = " *BEST*"
        print(f"  ep {ep:2d}/{epochs} | loss={train_loss:.4f} | val_ap={val_ap:.4f} | val_f1={val_f1:.4f}@{val_thr:.3f} | {dt:.1f}s{mark}", flush=True)

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[Done swin_v2_s/{fold}] best_ep={best_ep}, best_val_ap={best_ap:.4f} -> {best_pt}", flush=True)
    if ap_guard:
        if fold == "F0" and best_ap < 0.72:
            raise RuntimeError(f"Re-plan guard triggered: swin_v2_s/F0 val_ap={best_ap:.4f} < 0.72")
        if fold == "F2" and best_ap < 0.90:
            raise RuntimeError(f"Re-plan guard triggered: swin_v2_s/F2 val_ap={best_ap:.4f} < 0.90")
    return best_pt


def smoke_check_swin(device: torch.device) -> None:
    x = torch.randn(2, 5, 192, 128, device=device)
    m = build_5ch_swin_v2_s(pretrained=True).to(device).eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y = m(x)
    assert y.shape == (2, 1) and torch.isfinite(y).all(), f"Bad swin smoke output: {y.shape}"
    del m
    torch.cuda.empty_cache()
    print("[Smoke check] Swin-V2-S 5ch pretrained weights + forward (2,5,192,128)->(2,1) OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-ap-guard", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    smoke_check_swin(device)

    cache_dir = TMP_ROOT / "wave2_ir_context"
    oof_patches = np.load(cache_dir / "oof_patches.npy")
    oof_meta = json.loads((cache_dir / "oof_meta.json").read_text(encoding="utf-8"))
    assert len(oof_patches) == len(oof_meta) == 24883

    weights_map: dict[str, Path] = {}
    for fold in FOLDS:
        weights_map[fold] = train_swin_one_fold(
            fold,
            oof_patches,
            oof_meta,
            device,
            force=args.force,
            ap_guard=(not args.no_ap_guard),
        )

    # 4-TTA OOF inference
    n_oof = len(oof_meta)
    oof_mean = np.zeros(n_oof, dtype=np.float32)
    oof_max = np.zeros(n_oof, dtype=np.float32)
    for fold in FOLDS:
        val_idx = np.array([i for i, m in enumerate(oof_meta) if m["fold"] == fold], dtype=np.int64)
        mp, xp = predict_4tta_swin(weights_map[fold], oof_patches, oof_meta, val_idx, device)
        oof_mean[val_idx] = mp
        oof_max[val_idx] = xp
        ap = average_precision_np(np.array([oof_meta[i]["y"] for i in val_idx], dtype=np.int64), mp)
        print(f"[OOF 4-TTA] swin_v2_s/{fold}: n={len(val_idx)} ap={ap:.4f}", flush=True)

    oof_rows = [
        {
            "fold": m["fold"],
            "frame_id": m["frame_id"],
            "panel_token": m["panel_token"],
            "y": m["y"],
            "p_swin_mean": round(float(oof_mean[i]), 6),
            "p_swin_max": round(float(oof_max[i]), 6),
        }
        for i, m in enumerate(oof_meta)
    ]
    oof_out = PROJECT_DIR / "outputs/evaluations/wave2_ir_context/oof_swin_scores.csv"
    with oof_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(oof_rows[0].keys()))
        w.writeheader()
        w.writerows(oof_rows)
    print(f"[Wave3/Swin] Saved OOF scores -> {oof_out}", flush=True)

    del oof_patches
    gc.collect()

    # 4-TTA Test inference
    test_patches = np.load(cache_dir / "test_patches.npy")
    test_meta = json.loads((cache_dir / "test_meta.json").read_text(encoding="utf-8"))
    all_test_idx = np.arange(len(test_meta), dtype=np.int64)
    assert len(test_patches) == len(test_meta) == 27640

    test_fold_preds: dict[str, np.ndarray] = {}
    for fold in FOLDS:
        t_inf = time.time()
        mp, _ = predict_4tta_swin(weights_map[fold], test_patches, test_meta, all_test_idx, device)
        test_fold_preds[fold] = mp
        print(f"[Test 4-TTA] swin_v2_s/{fold}: 27,640 panels in {time.time()-t_inf:.1f}s (>=0.50: {int((mp>=0.50).sum())})", flush=True)

    test_rows = []
    for i, m in enumerate(test_meta):
        f0 = float(test_fold_preds["F0"][i])
        f1 = float(test_fold_preds["F1"][i])
        f2 = float(test_fold_preds["F2"][i])
        test_rows.append(
            {
                "frame_id": m["frame_id"],
                "panel_token": m["panel_token"],
                "is_pseudo_color": m["is_pseudo_color"],
                "p_swin_F0": round(f0, 6),
                "p_swin_F1": round(f1, 6),
                "p_swin_F2": round(f2, 6),
                "p_swin_mean": round((f0 + f1 + f2) / 3.0, 6),
            }
        )

    test_out = PROJECT_DIR / "outputs/predictions/wave2_ir_context/test_swin_scores.csv"
    with test_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(test_rows[0].keys()))
        w.writeheader()
        w.writerows(test_rows)
    print(f"[Wave3/Swin] Saved Test scores -> {test_out} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
