"""Train strict 3-fold + full 6-channel EO expanded-context classifiers (ConvNeXt-S, EffNetV2-M, Swin-V2-S) + 4-TTA OOF & Test."""
from __future__ import annotations

import argparse
import copy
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
import torch.nn.functional as F
import torchvision.models as tvm
from torch.utils.data import DataLoader, Dataset

from .eo_context_patch import build_eo_6ch_tensor
from .run_wave2_ir_context_cls import FOLDS, PROJECT_DIR, TMP_ROOT, average_precision_np, best_f1_np

cv2.setNumThreads(0)

ARCH_CONFIG: dict[str, dict] = {
    "convnext_small": {"lr": 1.5e-4},
    "efficientnet_v2_m": {"lr": 2.0e-4},
    "swin_v2_s": {"lr": 1.0e-4},
}
ALL_SPLITS = ("F0", "F1", "F2", "full")


def _adapt_first_conv_6ch(old_conv: nn.Conv2d) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        6,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    with torch.no_grad():
        mean_w = old_conv.weight.mean(dim=1, keepdim=True)
        new_conv.weight[:, :3].copy_(old_conv.weight)
        new_conv.weight[:, 3:5].copy_(0.33 * mean_w.repeat(1, 2, 1, 1))
        new_conv.weight[:, 5].zero_()
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    return new_conv


def build_6ch_eo_backbone(arch: str, *, pretrained: bool = True) -> nn.Module:
    """Build 6-channel EO binary crack classifier from ImageNet-1K pretrained backbone."""
    weights = "IMAGENET1K_V1" if pretrained else None
    if arch == "convnext_small":
        model = tvm.convnext_small(weights=weights)
        model.features[0][0] = _adapt_first_conv_6ch(model.features[0][0])
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_f, 1))
        return model
    if arch == "efficientnet_v2_m":
        model = tvm.efficientnet_v2_m(weights=weights)
        model.features[0][0] = _adapt_first_conv_6ch(model.features[0][0])
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_f, 1))
        return model
    if arch == "swin_v2_s":
        model = tvm.swin_v2_s(weights=weights)
        model.features[0][0] = _adapt_first_conv_6ch(model.features[0][0])
        in_f = model.head.in_features
        model.head = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_f, 1))
        return model
    raise ValueError(f"Unsupported arch: {arch!r}")


class EoContextTrainDataset(Dataset):
    def __init__(self, patches_path: Path, meta: list[dict], indices: np.ndarray, seed: int) -> None:
        self.patches_path = str(patches_path)
        self.meta = meta
        self.indices = indices
        self.seed = seed
        self._mm: np.ndarray | None = None

    def _get_mm(self) -> np.ndarray:
        if self._mm is None:
            self._mm = np.load(self.patches_path, mmap_mode="r")
        return self._mm

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = int(self.indices[item])
        mm = self._get_mm()
        m = self.meta[idx]
        lbl = int(m["y"])
        rng = np.random.default_rng(self.seed * 1_000_003 + item * 7919 + idx)
        ten = build_eo_6ch_tensor(
            mm[idx],
            float(m["frame_med"]),
            float(m["frame_iqr"]),
            augment=True,
            rng=rng,
            view=0,
        )
        return torch.from_numpy(ten), torch.tensor(float(lbl), dtype=torch.float32)


class EoContextEvalDataset(Dataset):
    def __init__(self, patches_path: Path, meta: list[dict], indices: np.ndarray, view: int = 0) -> None:
        self.patches_path = str(patches_path)
        self.meta = meta
        self.indices = indices
        self.view = view
        self._mm: np.ndarray | None = None

    def _get_mm(self) -> np.ndarray:
        if self._mm is None:
            self._mm = np.load(self.patches_path, mmap_mode="r")
        return self._mm

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> torch.Tensor:
        idx = int(self.indices[item])
        mm = self._get_mm()
        m = self.meta[idx]
        ten = build_eo_6ch_tensor(
            mm[idx],
            float(m["frame_med"]),
            float(m["frame_iqr"]),
            augment=False,
            view=self.view,
        )
        return torch.from_numpy(ten)


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 1.5,
    label_smoothing: float = 0.02,
    pos_weight: float = 2.0,
) -> torch.Tensor:
    y_smooth = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    bce = F.binary_cross_entropy_with_logits(logits, y_smooth, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    mod = (1.0 - p_t).clamp(min=1e-6) ** gamma
    weights = torch.where(targets > 0.5, pos_weight, 1.0)
    return (weights * mod * bce).mean()


def sample_eo_epoch_indices(
    meta: list[dict],
    val_fold: str | None,
    seed: int,
    *,
    n_pos: int = 420,
    n_neg: int = 2100,
) -> np.ndarray:
    """Sample site-balanced positives and uniform/neighbor/hard negatives strictly inside training folds."""
    rng = np.random.default_rng(seed)
    tr_folds = list(FOLDS) if val_fold is None else [f for f in FOLDS if f != val_fold]

    pos_by_fold: dict[str, list[int]] = {f: [] for f in tr_folds}
    crack_frames: set[str] = set()
    tr_neg: list[int] = []
    for i, m in enumerate(meta):
        fl = m["fold"]
        if fl not in pos_by_fold:
            continue
        if int(m["y"]) == 1:
            pos_by_fold[fl].append(i)
            crack_frames.add(m["frame_id"])
        else:
            tr_neg.append(i)

    # Site-balanced positive weights
    if val_fold is None:
        fold_weights = {"F0": 0.48, "F1": 0.36, "F2": 0.16}
    elif val_fold == "F0":
        fold_weights = {"F1": 0.55, "F2": 0.45}
    elif val_fold == "F1":
        fold_weights = {"F0": 0.50, "F2": 0.50}
    else:  # val_fold == "F2"
        fold_weights = {"F0": 0.50, "F1": 0.50}

    chosen_pos_list = []
    rem = n_pos
    for k_i, fl in enumerate(tr_folds):
        pool = np.array(pos_by_fold[fl], dtype=np.int64)
        assert len(pool) > 0, f"Empty positive pool for fold {fl}"
        cnt = rem if k_i == len(tr_folds) - 1 else int(round(n_pos * fold_weights[fl]))
        rem -= cnt
        chosen_pos_list.append(rng.choice(pool, size=cnt, replace=True))
    chosen_pos = np.concatenate(chosen_pos_list)

    # Stratified negative pools strictly inside training folds
    neg_uniform = np.array(tr_neg, dtype=np.int64)
    neg_neighbor = np.array([i for i in tr_neg if meta[i]["frame_id"] in crack_frames], dtype=np.int64)
    neg_hard = np.array(
        [
            i
            for i in tr_neg
            if (
                float(meta[i]["p_eo_v11_v1"]) >= 0.02
                or float(meta[i]["p_hr_v11"]) >= 0.02
                or float(meta[i]["p_wf_pc"]) >= 0.35
            )
        ],
        dtype=np.int64,
    )
    if len(neg_neighbor) == 0:
        neg_neighbor = neg_uniform
    if len(neg_hard) == 0:
        neg_hard = neg_uniform

    n_u = int(round(0.45 * n_neg))
    n_nb = int(round(0.35 * n_neg))
    n_hd = n_neg - n_u - n_nb
    chosen_neg = np.concatenate(
        [
            rng.choice(neg_uniform, size=n_u, replace=len(neg_uniform) < n_u),
            rng.choice(neg_neighbor, size=n_nb, replace=True),
            rng.choice(neg_hard, size=n_hd, replace=True),
        ]
    )
    combined = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(combined)
    return combined


@torch.no_grad()
def predict_single_view(
    model: nn.Module,
    patches_path: Path,
    meta: list[dict],
    indices: np.ndarray,
    view: int,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 6,
) -> np.ndarray:
    model.eval()
    ds = EoContextEvalDataset(patches_path, meta, indices, view=view)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    logits = []
    for xb in dl:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb).squeeze(1)
        logits.append(out.float().cpu().numpy())
    return np.concatenate(logits, axis=0)


@torch.no_grad()
def predict_4tta(
    model: nn.Module,
    patches_path: Path,
    meta: list[dict],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    views = [
        predict_single_view(model, patches_path, meta, indices, v, device, batch_size=batch_size, num_workers=num_workers)
        for v in (0, 1, 2, 3)
    ]
    mean_logit = np.mean(views, axis=0).astype(np.float32)
    probs = (1.0 / (1.0 + np.exp(-np.clip(mean_logit, -30.0, 30.0)))).astype(np.float32)
    return mean_logit, probs


def _cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int, lr_min: float, lr_max: float) -> float:
    if step < warmup_steps:
        return max(1e-3, float(step + 1) / float(max(1, warmup_steps)))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cos_val = 0.5 * (1.0 + math.cos(math.pi * progress))
    ratio_min = lr_min / lr_max
    return ratio_min + (1.0 - ratio_min) * cos_val


def _update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float) -> None:
    cur = model.state_dict()
    for k, v in cur.items():
        if v.is_floating_point():
            ema_state[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
        else:
            ema_state[k].copy_(v.detach())


def train_one_split(
    arch: str,
    split_name: str,
    oof_patches_path: Path,
    oof_meta: list[dict],
    out_dir: Path,
    device: torch.device,
    *,
    num_workers: int = 6,
    skip_existing: bool = True,
) -> dict:
    ckpt_path = out_dir / arch / split_name / "best.pt"
    meta_json = out_dir / arch / split_name / "train_summary.json"
    if skip_existing and ckpt_path.is_file() and meta_json.is_file():
        print(f"[SKIP] {arch}/{split_name} exists.", flush=True)
        return json.loads(meta_json.read_text(encoding="utf-8"))

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    is_full = split_name == "full"
    val_fold = None if is_full else split_name
    epochs = 18 if is_full else 20
    lr = float(ARCH_CONFIG[arch]["lr"])

    val_indices = (
        np.array([i for i, m in enumerate(oof_meta) if m["fold"] == val_fold], dtype=np.int64)
        if not is_full
        else np.array([], dtype=np.int64)
    )
    val_y = np.array([int(oof_meta[i]["y"]) for i in val_indices], dtype=np.int64) if not is_full else np.array([], dtype=np.int64)

    batch_size = 32
    grad_accum = 1
    t0 = time.time()
    torch.manual_seed(20261204 + hash((arch, split_name)) % 10000)

    model = build_6ch_eo_backbone(arch, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
    steps_per_epoch = math.ceil(2520 / (batch_size * grad_accum))
    warmup_steps = 2 * steps_per_epoch
    total_steps = epochs * steps_per_epoch

    best_ap = -1.0
    best_f1 = -1.0
    best_ep = 0
    best_state = None
    ema_state: dict[str, torch.Tensor] | None = None
    global_step = 0

    val_epochs = {8, 12, 16, 18, 20}

    for ep in range(1, epochs + 1):
        ep_indices = sample_eo_epoch_indices(oof_meta, val_fold, seed=202600 + ep * 131 + (0 if is_full else FOLDS.index(split_name) * 97))
        ds_tr = EoContextTrainDataset(oof_patches_path, oof_meta, ep_indices, seed=90000 + ep * 71 + (999 if is_full else FOLDS.index(split_name) * 53))
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=False)

        model.train()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        try:
            for b_i, (xb, yb) in enumerate(dl_tr):
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                mult = _cosine_lr_multiplier(global_step, warmup_steps, total_steps, 1e-6, lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * mult

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(xb).squeeze(1)
                    loss = focal_bce_with_logits(logits, yb, gamma=1.5, label_smoothing=0.02, pos_weight=2.0)

                (loss / grad_accum).backward()
                running_loss += float(loss.detach().item())
                n_batches += 1

                if (b_i + 1) % grad_accum == 0 or (b_i + 1) == len(dl_tr):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    if is_full and global_step >= warmup_steps:
                        if ema_state is None:
                            ema_state = {k: v.detach().clone().float() if v.is_floating_point() else v.detach().clone() for k, v in model.state_dict().items()}
                        else:
                            _update_ema(ema_state, model, decay=0.992)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 32:
                print(f"[OOM] {arch}/{split_name} ep={ep} reducing batch_size=16 grad_accum=2", flush=True)
                torch.cuda.empty_cache()
                batch_size = 16
                grad_accum = 2
                dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=False)
                optimizer.zero_grad(set_to_none=True)
                for b_i, (xb, yb) in enumerate(dl_tr):
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(xb).squeeze(1)
                        loss = focal_bce_with_logits(logits, yb, gamma=1.5, label_smoothing=0.02, pos_weight=2.0)
                    (loss / grad_accum).backward()
                    if (b_i + 1) % grad_accum == 0 or (b_i + 1) == len(dl_tr):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        global_step += 1
            else:
                raise

        avg_loss = running_loss / max(1, n_batches)
        if not is_full and ep in val_epochs:
            val_logits = predict_single_view(model, oof_patches_path, oof_meta, val_indices, 0, device, batch_size=128, num_workers=num_workers)
            ap = average_precision_np(val_y, val_logits)
            f1, _ = best_f1_np(val_y, val_logits)
            better = (ap > best_ap) or (abs(ap - best_ap) <= 1e-9 and f1 > best_f1)
            if better:
                best_ap = ap
                best_f1 = f1
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"[{arch}/{split_name}] ep={ep:02d}/{epochs} loss={avg_loss:.4f} val_AP={ap:.4f} val_F1={f1:.4f} (best_AP={best_ap:.4f}@{best_ep})", flush=True)
        elif ep % 5 == 0 or ep == epochs:
            print(f"[{arch}/{split_name}] ep={ep:02d}/{epochs} loss={avg_loss:.4f}", flush=True)

    if is_full:
        if ema_state is not None:
            cur = model.state_dict()
            final_state = {
                k: (ema_state[k].to(dtype=cur[k].dtype).cpu() if cur[k].is_floating_point() else ema_state[k].cpu())
                for k in cur
            }
        else:
            final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_ep = epochs
    else:
        assert best_state is not None
        final_state = best_state

    torch.save({"model": final_state, "arch": arch, "split": split_name, "best_epoch": best_ep, "best_ap": best_ap}, ckpt_path)
    summary = {
        "arch": arch,
        "split": split_name,
        "epochs": epochs,
        "best_epoch": best_ep,
        "val_ap": round(best_ap, 6) if not is_full else None,
        "val_f1": round(best_f1, 6) if not is_full else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    meta_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del model, optimizer, best_state, ema_state
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[SAVED] {ckpt_path} ({summary['elapsed_s']}s)", flush=True)
    return summary


def run_oof_and_test_inference(
    archs: list[str],
    train_root: Path,
    oof_patches_path: Path,
    oof_meta: list[dict],
    test_patches_path: Path,
    test_meta: list[dict],
    device: torch.device,
    *,
    num_workers: int = 6,
) -> None:
    t0 = time.time()
    n_oof = len(oof_meta)
    n_test = len(test_meta)
    all_test_idx = np.arange(n_test, dtype=np.int64)

    arch_tag = {"convnext_small": "cnx", "efficientnet_v2_m": "eff", "swin_v2_s": "swin"}
    active_tags = [arch_tag[a] for a in archs]
    oof_logits = {tag: np.zeros(n_oof, dtype=np.float32) for tag in active_tags}
    oof_probs = {tag: np.zeros(n_oof, dtype=np.float32) for tag in active_tags}

    test_fold_logits: dict[tuple[str, str], np.ndarray] = {}
    test_full_logits: dict[str, np.ndarray] = {}

    for arch in archs:
        tag = arch_tag[arch]
        fold_aps = {}
        for fl in FOLDS:
            ckpt = train_root / arch / fl / "best.pt"
            model = build_6ch_eo_backbone(arch, pretrained=False)
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            model.to(device)

            val_idx = np.array([i for i, m in enumerate(oof_meta) if m["fold"] == fl], dtype=np.int64)
            lg_val, pr_val = predict_4tta(model, oof_patches_path, oof_meta, val_idx, device, num_workers=num_workers)
            oof_logits[tag][val_idx] = lg_val
            oof_probs[tag][val_idx] = pr_val
            val_y = np.array([int(oof_meta[i]["y"]) for i in val_idx], dtype=np.int64)
            fold_aps[fl] = round(average_precision_np(val_y, lg_val), 4)

            lg_te, _ = predict_4tta(model, test_patches_path, test_meta, all_test_idx, device, num_workers=num_workers)
            test_fold_logits[(tag, fl)] = lg_te

            del model
            gc.collect()
            torch.cuda.empty_cache()

        print(f"[OOF 4-TTA AP] {arch:18s}: {fold_aps}", flush=True)

        ckpt_full = train_root / arch / "full" / "best.pt"
        model_full = build_6ch_eo_backbone(arch, pretrained=False)
        state_full = torch.load(ckpt_full, map_location="cpu", weights_only=True)
        model_full.load_state_dict(state_full["model"])
        model_full.to(device)
        lg_full, _ = predict_4tta(model_full, test_patches_path, test_meta, all_test_idx, device, num_workers=num_workers)
        test_full_logits[tag] = lg_full
        del model_full
        gc.collect()
        torch.cuda.empty_cache()

    # Check zero NaNs
    for tag in active_tags:
        assert np.all(np.isfinite(oof_logits[tag])) and np.all(np.isfinite(oof_probs[tag]))
        assert np.all(np.isfinite(test_full_logits[tag]))
        for fl in FOLDS:
            assert np.all(np.isfinite(test_fold_logits[(tag, fl)]))

    oof_eval_dir = PROJECT_DIR / "outputs/evaluations/wave4_eo_context"
    oof_eval_dir.mkdir(parents=True, exist_ok=True)
    oof_csv = oof_eval_dir / "oof_eo_context_scores.csv"
    with oof_csv.open("w", newline="", encoding="utf-8") as f:
        cols = (
            ["panel_token", "frame_id", "fold", "matched_gt_label"]
            + [f"logit_{t}" for t in active_tags]
            + [f"prob_{t}" for t in active_tags]
        )
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, m in enumerate(oof_meta):
            row = {
                "panel_token": m["panel_token"],
                "frame_id": m["frame_id"],
                "fold": m["fold"],
                "matched_gt_label": m["matched_gt_label"],
            }
            for tag in active_tags:
                row[f"logit_{tag}"] = f"{float(oof_logits[tag][i]):.6f}"
                row[f"prob_{tag}"] = f"{float(oof_probs[tag][i]):.6f}"
            w.writerow(row)

    test_pred_dir = PROJECT_DIR / "outputs/predictions/wave4_eo_context"
    test_pred_dir.mkdir(parents=True, exist_ok=True)
    test_csv = test_pred_dir / "test_eo_context_scores.csv"
    with test_csv.open("w", newline="", encoding="utf-8") as f:
        cols = (
            ["panel_token", "frame_id", "tier", "rect_width", "rect_height", "score_eo"]
            + [f"logit_{t}_oof3" for t in active_tags]
            + [f"logit_{t}_full" for t in active_tags]
            + [f"prob_{t}_oof3" for t in active_tags]
            + [f"prob_{t}_full" for t in active_tags]
        )
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, m in enumerate(test_meta):
            row = {
                "panel_token": m["panel_token"],
                "frame_id": m["frame_id"],
                "tier": m["tier"],
                "rect_width": m["rect_width"],
                "rect_height": m["rect_height"],
                "score_eo": f"{float(m['score_eo']):.6f}",
            }
            for tag in active_tags:
                lg_o = float((test_fold_logits[(tag, "F0")][i] + test_fold_logits[(tag, "F1")][i] + test_fold_logits[(tag, "F2")][i]) / 3.0)
                lg_f = float(test_full_logits[tag][i])
                pr_o = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lg_o)))))
                pr_f = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lg_f)))))
                row[f"logit_{tag}_oof3"] = f"{lg_o:.6f}"
                row[f"logit_{tag}_full"] = f"{lg_f:.6f}"
                row[f"prob_{tag}_oof3"] = f"{pr_o:.6f}"
                row[f"prob_{tag}_full"] = f"{pr_f:.6f}"
            w.writerow(row)

    print(f"[wave4/infer] Wrote OOF ({oof_csv}) + Test ({test_csv}) in {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archs", nargs="+", default=["convnext_small", "efficientnet_v2_m"])
    parser.add_argument("--splits", nargs="+", default=list(ALL_SPLITS))
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--no-skip", action="store_true")
    parser.add_argument("--infer-only", action="store_true")
    args = parser.parse_args()

    cache_dir = TMP_ROOT / "wave4_eo_context"
    oof_patches_path = cache_dir / "oof_eo_patches.npy"
    test_patches_path = cache_dir / "test_eo_patches.npy"
    oof_meta = json.loads((cache_dir / "oof_eo_meta.json").read_text(encoding="utf-8"))
    test_meta = json.loads((cache_dir / "test_eo_meta.json").read_text(encoding="utf-8"))
    train_root = PROJECT_DIR / "outputs/training/wave4_eo_context"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.infer_only:
        summaries = []
        for arch in args.archs:
            for sp in args.splits:
                summaries.append(
                    train_one_split(
                        arch,
                        sp,
                        oof_patches_path,
                        oof_meta,
                        train_root,
                        device,
                        num_workers=args.num_workers,
                        skip_existing=not args.no_skip,
                    )
                )
        (PROJECT_DIR / "outputs/evaluations/wave4_eo_context").mkdir(parents=True, exist_ok=True)
        (PROJECT_DIR / "outputs/evaluations/wave4_eo_context/train_summaries.json").write_text(
            json.dumps(summaries, indent=2), encoding="utf-8"
        )

    if set(args.splits) >= set(ALL_SPLITS) or args.infer_only:
        run_oof_and_test_inference(
            args.archs,
            train_root,
            oof_patches_path,
            oof_meta,
            test_patches_path,
            test_meta,
            device,
            num_workers=args.num_workers,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
