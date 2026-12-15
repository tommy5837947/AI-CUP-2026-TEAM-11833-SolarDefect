"""Fine-tune 6-channel Round-2 Domain-Adapted 3-Arch Ensemble (ConvNeXt-S + EffNetV2-M + Swin-V2-S) + 4-TTA OOF & Test."""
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
from torch.utils.data import DataLoader, Dataset

from .ir_context_patch import build_5ch_tensor
from .run_wave2_ir_context_cls import FOLDS, PROJECT_DIR, TMP_ROOT, average_precision_np, best_f1_np, build_5ch_backbone
from .run_wave3_swin_ir_context import build_5ch_swin_v2_s

cv2.setNumThreads(0)
ARCHS = ("convnext_small", "efficientnet_v2_m", "swin_v2_s")


def build_6ch_from_round1(arch: str, r1_weights_path: Path | None = None) -> nn.Module:
    """Build 6-channel backbone from Round-1 5-channel checkpoint (zero-init 6th clip_ms channel)."""
    if arch in ("convnext_small", "efficientnet_v2_m"):
        model = build_5ch_backbone(arch, pretrained=False)
    elif arch == "swin_v2_s":
        model = build_5ch_swin_v2_s(pretrained=False)
    else:
        raise ValueError(f"Unsupported arch: {arch!r}")

    if r1_weights_path is not None:
        state = torch.load(r1_weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])

    old_conv: nn.Conv2d = model.features[0][0]
    assert old_conv.in_channels == 5
    new_conv = nn.Conv2d(
        6,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    with torch.no_grad():
        new_conv.weight[:, :5].copy_(old_conv.weight)
        new_conv.weight[:, 5].zero_()
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    model.features[0][0] = new_conv
    return model


def build_6ch_tensor(patch_u8: np.ndarray, clip_u8: np.ndarray, frame_med: float, frame_iqr: float) -> np.ndarray:
    """Construct (6, 192, 128) float32 tensor with ch0..4 from 5ch + ch5 normalized clip_ms map."""
    base5 = build_5ch_tensor(patch_u8, frame_med, frame_iqr)
    fg = ((patch_u8[2] > 127) | (patch_u8[1] > 127)).astype(np.float32)
    ch5 = np.clip(clip_u8.astype(np.float32) / 120.0, 0.0, 2.0) * fg
    out = np.concatenate([base5, ch5[None, :, :]], axis=0).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values in build_6ch_tensor")
    return out


def augment_6ch_u8(
    patch_u8: np.ndarray,
    clip_u8: np.ndarray,
    label: int,
    is_train_ir: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply aligned geometric + photometric + hard-negative augmentations jointly to (3,H,W) patch & (H,W) clip."""
    out = patch_u8.copy()
    clip = clip_u8.copy()
    _, h, w = out.shape

    if rng.random() < 0.5:
        out = out[:, :, ::-1].copy()
        clip = clip[:, ::-1].copy()
    if rng.random() < 0.5:
        out = out[:, ::-1, :].copy()
        clip = clip[::-1, :].copy()

    if rng.random() < 0.5:
        angle = float(rng.uniform(-6.0, 6.0))
        scale = float(rng.uniform(0.92, 1.08))
        tx = float(rng.uniform(-4.0, 4.0))
        ty = float(rng.uniform(-4.0, 4.0))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        out[0] = cv2.warpAffine(out[0], mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[1] = cv2.warpAffine(out[1], mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[2] = cv2.warpAffine(out[2], mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        clip = cv2.warpAffine(clip, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    gray = out[0].astype(np.float32)
    tgt = out[1] > 127
    fg = (out[2] > 127) | tgt

    if rng.random() < 0.30:
        ws = int(rng.integers(28, 65))
        hs = int(rng.integers(42, 97))
        small = cv2.resize(gray, (ws, hs), interpolation=cv2.INTER_AREA)
        gray = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    frame_med_shift = 0.0
    if rng.random() < 0.65 and fg.any():
        gain = float(rng.uniform(0.86, 1.16))
        shift = float(rng.uniform(-20.0, 20.0))
        med_before = float(np.median(gray[fg]))
        med_after = float(np.clip(med_before * gain + shift, 0.0, 255.0))
        frame_med_shift = med_after - med_before
        gray[fg] = gray[fg] * gain + shift

    if rng.random() < 0.30 and fg.any():
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        ay = float(rng.uniform(-14.0, 14.0))
        ax = float(rng.uniform(-9.0, 9.0))
        gray = gray + (ay * yy + ax * xx) * fg.astype(np.float32)

    yy_grid, xx_grid = np.mgrid[0:h, 0:w].astype(np.float32)

    if label == 0 and fg.any():
        if rng.random() < 0.25:
            y0 = float(rng.uniform(42.0, 50.0)) if rng.random() < 0.5 else float(rng.uniform(142.0, 150.0))
            x_left = float(48.0 + rng.uniform(-4.0, 4.0))
            x_right = float(80.0 + rng.uniform(-4.0, 4.0))
            sigma = float(rng.uniform(2.2, 4.2))
            amp = float(rng.uniform(18.0, 48.0))
            inv2s2 = 1.0 / (2.0 * sigma * sigma)
            blob = amp * (
                np.exp(-((xx_grid - x_left) ** 2 + (yy_grid - y0) ** 2) * inv2s2)
                + np.exp(-((xx_grid - x_right) ** 2 + (yy_grid - y0) ** 2) * inv2s2)
            )
            gray[fg] += blob[fg]

        if rng.random() < 0.25:
            nb = fg & (~tgt)
            if nb.any():
                border_band = np.zeros_like(nb)
                border_band[30:162, 22:106] = True
                ring = nb & border_band
                ys, xs = np.where(ring)
                if len(ys) == 0:
                    ys, xs = np.where(nb)
                if len(ys) > 0:
                    k = int(rng.integers(0, len(ys)))
                    cy, cx = float(ys[k]), float(xs[k])
                    sigma = float(rng.uniform(4.0, 9.0))
                    amp = float(rng.uniform(35.0, 90.0))
                    blob = amp * np.exp(-((xx_grid - cx) ** 2 + (yy_grid - cy) ** 2) / (2.0 * sigma * sigma))
                    gray[fg] += blob[fg]

    # Mild synthetic bullseye clip_u8 response on Train IR positives to bridge representation
    if is_train_ir and label == 1 and tgt.any() and rng.random() < 0.15:
        ys, xs = np.where(tgt)
        vals = gray[ys, xs]
        mi = int(np.argmax(vals))
        cy, cx = float(ys[mi]), float(xs[mi])
        sigma = float(rng.uniform(2.5, 4.5))
        amp = float(rng.uniform(45.0, 110.0))
        blob = amp * np.exp(-((xx_grid - cx) ** 2 + (yy_grid - cy) ** 2) / (2.0 * sigma * sigma))
        clip_f = np.maximum(clip.astype(np.float32), blob * tgt.astype(np.float32))
        clip = np.clip(np.round(clip_f), 0.0, 255.0).astype(np.uint8)

    if rng.random() < 0.30 and fg.any():
        std = float(rng.uniform(1.5, 4.5))
        gray[fg] += rng.normal(0.0, std, size=(h, w)).astype(np.float32)[fg]

    out[0] = np.clip(np.round(gray), 0.0, 255.0).astype(np.uint8)
    out[1] = np.where(tgt, np.uint8(255), np.uint8(0))
    out[2] = np.where(fg, np.uint8(255), np.uint8(0))
    return out, clip, float(frame_med_shift)


class Round2MixedDataset(Dataset):
    """Unified Train IR + col=True pseudo-label dataset. Positive spec id >= 0 => OOF IR, < 0 => encoded test idx."""

    def __init__(
        self,
        oof_patches: np.ndarray,
        oof_meta: list[dict],
        test_patches: np.ndarray,
        test_clip: np.ndarray,
        test_meta: list[dict],
        items: list[tuple[bool, int, int]],  # (is_train_ir, array_idx, label)
        seed: int,
    ) -> None:
        self.oof_patches = oof_patches
        self.oof_meta = oof_meta
        self.test_patches = test_patches
        self.test_clip = test_clip
        self.test_meta = test_meta
        self.items = items
        self.seed = seed
        self._zero_clip = np.zeros((192, 128), dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        is_tr, raw_idx, lbl = self.items[idx]
        if is_tr:
            patch = self.oof_patches[raw_idx]
            clip = self._zero_clip
            m = self.oof_meta[raw_idx]
        else:
            patch = self.test_patches[raw_idx]
            clip = self.test_clip[raw_idx]
            m = self.test_meta[raw_idx]

        rng = np.random.default_rng(self.seed * 1_000_003 + idx * 7919 + raw_idx)
        aug_u8, clip_aug, med_shift = augment_6ch_u8(patch, clip, lbl, is_tr, rng)
        ten = build_6ch_tensor(aug_u8, clip_aug, float(m["frame_med"]) + med_shift, float(m["frame_iqr"]))
        return torch.from_numpy(ten), torch.tensor(float(lbl), dtype=torch.float32)


class Eval6ChDataset(Dataset):
    def __init__(
        self,
        patches: np.ndarray,
        clip_arr: np.ndarray | None,
        meta: list[dict],
        indices: np.ndarray,
        view: int = 0,
    ) -> None:
        self.patches = patches
        self.clip_arr = clip_arr
        self.meta = meta
        self.indices = indices
        self.view = view
        self._zero_clip = np.zeros((192, 128), dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> torch.Tensor:
        idx = int(self.indices[item])
        p = self.patches[idx]
        c = self.clip_arr[idx] if self.clip_arr is not None else self._zero_clip
        if self.view == 1:
            p = p[:, :, ::-1].copy()
            c = c[:, ::-1].copy()
        elif self.view == 2:
            p = p[:, ::-1, :].copy()
            c = c[::-1, :].copy()
        elif self.view == 3:
            p = p[:, ::-1, ::-1].copy()
            c = c[::-1, ::-1].copy()
        m = self.meta[idx]
        ten = build_6ch_tensor(p, c, float(m["frame_med"]), float(m["frame_iqr"]))
        return torch.from_numpy(ten)


@torch.no_grad()
def predict_single_view_6ch(
    model: nn.Module,
    patches: np.ndarray,
    clip_arr: np.ndarray | None,
    meta: list[dict],
    indices: np.ndarray,
    view: int,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 6,
) -> np.ndarray:
    model.eval()
    ds = Eval6ChDataset(patches, clip_arr, meta, indices, view=view)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    preds = []
    for xb in dl:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb).squeeze(1)
        preds.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def predict_4tta_6ch(
    weights_path: Path,
    arch: str,
    patches: np.ndarray,
    clip_arr: np.ndarray | None,
    meta: list[dict],
    indices: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model = build_6ch_from_round1(arch, r1_weights_path=None).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    views = np.stack(
        [predict_single_view_6ch(model, patches, clip_arr, meta, indices, v, device) for v in range(4)],
        axis=0,
    )
    del model
    torch.cuda.empty_cache()
    return views.mean(axis=0).astype(np.float32), views.max(axis=0).astype(np.float32)


def _draw_repeat(rng: np.random.Generator, pool: list[int], n_draw: int) -> list[int]:
    arr = np.asarray(pool, dtype=np.int64)
    reps, rem = divmod(n_draw, len(arr))
    chunks = [rng.permutation(arr) for _ in range(reps)]
    if rem > 0:
        chunks.append(rng.choice(arr, size=rem, replace=False))
    return np.concatenate(chunks).tolist()


def train_round2_one_fold(
    arch: str,
    fold: str,
    oof_patches: np.ndarray,
    oof_meta: list[dict],
    test_patches: np.ndarray,
    test_clip: np.ndarray,
    test_meta: list[dict],
    ct_rows: list[dict],
    device: torch.device,
    *,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 8e-5,
    force: bool = False,
) -> Path:
    out_dir = PROJECT_DIR / "outputs/training/wave3_ir_round2" / arch / fold
    out_dir.mkdir(parents=True, exist_ok=True)
    best_pt = out_dir / "best.pt"
    if best_pt.is_file() and not force:
        print(f"[SKIP r2 train] {arch}/{fold} already exists -> {best_pt}", flush=True)
        return best_pt

    r1_best = PROJECT_DIR / "outputs/training/wave2_ir_context" / arch / fold / "best.pt"
    assert r1_best.is_file(), f"Missing Round-1 checkpoint: {r1_best}"

    ct_val_fold = f"CT_{fold}"

    # Strict Train IR split
    ir_tr_pos = [i for i, m in enumerate(oof_meta) if m["fold"] != fold and int(m["y"]) == 1]
    ir_tr_neg = [i for i, m in enumerate(oof_meta) if m["fold"] != fold and int(m["y"]) == 0]
    ir_neg_sc = np.array([float(oof_meta[i]["local_hp_max"]) + 0.5 * float(oof_meta[i]["nb_rel_mean"]) for i in ir_tr_neg], dtype=np.float32)
    ir_hard_k = max(1, int(math.ceil(0.15 * len(ir_tr_neg))))
    ir_tr_hard = [ir_tr_neg[int(k)] for k in np.argsort(-ir_neg_sc)[:ir_hard_k]]
    ir_val_idx = np.array([i for i, m in enumerate(oof_meta) if m["fold"] == fold], dtype=np.int64)
    y_ir_val = np.array([int(oof_meta[i]["y"]) for i in ir_val_idx], dtype=np.int64)

    # Strict col=True MV-component split
    ct_tr_pos = [int(r["test_idx"]) for r in ct_rows if r["ct_fold"] != ct_val_fold and int(r["pseudo_y"]) == 1]
    ct_tr_neg_rows = [r for r in ct_rows if r["ct_fold"] != ct_val_fold and int(r["pseudo_y"]) == 0]
    ct_tr_neg = [int(r["test_idx"]) for r in ct_tr_neg_rows]
    ct_neg_v5 = np.array([float(r["v5_score"]) for r in ct_tr_neg_rows], dtype=np.float32)
    ct_hard_k = max(1, int(math.ceil(0.20 * len(ct_tr_neg))))
    ct_tr_hard = [ct_tr_neg[int(k)] for k in np.argsort(-ct_neg_v5)[:ct_hard_k]]

    ct_val_rows = [r for r in ct_rows if r["ct_fold"] == ct_val_fold and int(r["pseudo_y"]) in (0, 1)]
    ct_val_idx = np.array([int(r["test_idx"]) for r in ct_val_rows], dtype=np.int64)
    y_ct_val = np.array([int(r["pseudo_y"]) for r in ct_val_rows], dtype=np.int64)

    print(
        f"[R2 Train {arch}/{fold}] IR_tr(pos={len(ir_tr_pos)}, neg={len(ir_tr_neg)}) + "
        f"CT_tr(pos={len(ct_tr_pos)}, neg={len(ct_tr_neg)}) | val_IR={len(ir_val_idx)}(p={int(y_ir_val.sum())}) "
        f"val_CT={len(ct_val_idx)}(p={int(y_ct_val.sum())})",
        flush=True,
    )

    torch.manual_seed(342)
    model = build_6ch_from_round1(arch, r1_best).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    warmup_epochs = 1

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return 0.5
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    bce_fn = nn.BCEWithLogitsLoss(reduction="none")

    best_score = -1.0
    best_ep = -1
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        rng = np.random.default_rng(700 + ep)
        items: list[tuple[bool, int, int]] = []
        for idx in _draw_repeat(rng, ir_tr_pos, 700):
            items.append((True, idx, 1))
        for idx in _draw_repeat(rng, ct_tr_pos, 500):
            items.append((False, idx, 1))
        for idx in rng.choice(ir_tr_hard, size=1400, replace=(len(ir_tr_hard) < 1400)):
            items.append((True, int(idx), 0))
        for idx in rng.choice(ir_tr_neg, size=1000, replace=(len(ir_tr_neg) < 1000)):
            items.append((True, int(idx), 0))
        for idx in rng.choice(ct_tr_hard, size=1200, replace=(len(ct_tr_hard) < 1200)):
            items.append((False, int(idx), 0))
        for idx in rng.choice(ct_tr_neg, size=800, replace=(len(ct_tr_neg) < 800)):
            items.append((False, int(idx), 0))

        perm = rng.permutation(len(items))
        items_shuf = [items[int(k)] for k in perm]

        ds_tr = Round2MixedDataset(
            oof_patches,
            oof_meta,
            test_patches,
            test_clip,
            test_meta,
            items_shuf,
            seed=3000 * ep + ARCHS.index(arch) * 100,
        )
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True)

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

        p_ir_val = predict_single_view_6ch(model, oof_patches, None, oof_meta, ir_val_idx, 0, device)
        ir_ap = average_precision_np(y_ir_val, p_ir_val)
        p_ct_val = predict_single_view_6ch(model, test_patches, test_clip, test_meta, ct_val_idx, 0, device)
        ct_ap = average_precision_np(y_ct_val, p_ct_val)
        comb = 0.5 * ir_ap + 0.5 * ct_ap
        dt = time.time() - t_ep

        history.append(
            {
                "epoch": ep,
                "train_loss": round(train_loss, 6),
                "val_ir_ap": round(ir_ap, 6),
                "val_ct_ooc_ap": round(ct_ap, 6),
                "combined_ap": round(comb, 6),
                "elapsed_s": round(dt, 2),
            }
        )
        mark = ""
        if comb > best_score:
            best_score = comb
            best_ep = ep
            torch.save(
                {"model": model.state_dict(), "arch": arch, "fold": fold, "epoch": ep, "val_ir_ap": ir_ap, "val_ct_ooc_ap": ct_ap, "combined_ap": comb},
                best_pt,
            )
            mark = " *BEST*"
        print(f"  ep {ep:2d}/{epochs} | loss={train_loss:.4f} | ir_ap={ir_ap:.4f} ct_ooc_ap={ct_ap:.4f} comb={comb:.4f} | {dt:.1f}s{mark}", flush=True)

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Done R2 {arch}/{fold}] best_ep={best_ep}, best_comb={best_score:.4f} -> {best_pt}", flush=True)
    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cache_dir = TMP_ROOT / "wave2_ir_context"
    oof_patches = np.load(cache_dir / "oof_patches.npy")
    oof_meta = json.loads((cache_dir / "oof_meta.json").read_text(encoding="utf-8"))
    test_patches = np.load(cache_dir / "test_patches.npy")
    test_clip = np.load(cache_dir / "test_clip_ch.npy")
    test_meta = json.loads((cache_dir / "test_meta.json").read_text(encoding="utf-8"))
    r2_meta = json.loads((cache_dir / "col_true_round2_meta.json").read_text(encoding="utf-8"))
    ct_rows = r2_meta["rows"]
    ct_fold_by_fid = r2_meta["ct_fold_by_fid"]

    assert len(oof_patches) == len(oof_meta) == 24883
    assert len(test_patches) == len(test_clip) == len(test_meta) == 27640

    weights_map: dict[tuple[str, str], Path] = {}
    for arch in ARCHS:
        for fold in FOLDS:
            weights_map[(arch, fold)] = train_round2_one_fold(
                arch,
                fold,
                oof_patches,
                oof_meta,
                test_patches,
                test_clip,
                test_meta,
                ct_rows,
                device,
                force=args.force,
            )

    # 4-TTA OOF inference on Train IR
    n_oof = len(oof_meta)
    oof_preds = {arch: np.zeros(n_oof, dtype=np.float32) for arch in ARCHS}
    for arch in ARCHS:
        for fold in FOLDS:
            val_idx = np.array([i for i, m in enumerate(oof_meta) if m["fold"] == fold], dtype=np.int64)
            mp, _ = predict_4tta_6ch(weights_map[(arch, fold)], arch, oof_patches, None, oof_meta, val_idx, device)
            oof_preds[arch][val_idx] = mp
            ap = average_precision_np(np.array([oof_meta[i]["y"] for i in val_idx], dtype=np.int64), mp)
            print(f"[R2 OOF 4-TTA] {arch}/{fold}: n={len(val_idx)} ap={ap:.4f}", flush=True)

    oof_rows = []
    for i, m in enumerate(oof_meta):
        c, e, s = float(oof_preds["convnext_small"][i]), float(oof_preds["efficientnet_v2_m"][i]), float(oof_preds["swin_v2_s"][i])
        oof_rows.append(
            {
                "fold": m["fold"],
                "frame_id": m["frame_id"],
                "panel_token": m["panel_token"],
                "y": m["y"],
                "p_r2_cnx_mean": round(c, 6),
                "p_r2_eff_mean": round(e, 6),
                "p_r2_swin_mean": round(s, 6),
                "p_r2_ens": round((c + e + s) / 3.0, 6),
            }
        )
    oof_out = PROJECT_DIR / "outputs/evaluations/wave3_ir_round2/oof_r2_scores.csv"
    oof_out.parent.mkdir(parents=True, exist_ok=True)
    with oof_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(oof_rows[0].keys()))
        w.writeheader()
        w.writerows(oof_rows)
    print(f"[Wave3/R2] Saved OOF scores -> {oof_out}", flush=True)

    del oof_patches
    gc.collect()

    # 4-TTA Test inference (all 9 models across 27,640 Test IR panels)
    all_idx = np.arange(len(test_meta), dtype=np.int64)
    test_preds: dict[tuple[str, str], np.ndarray] = {}
    for arch in ARCHS:
        for fold in FOLDS:
            t_inf = time.time()
            mp, _ = predict_4tta_6ch(weights_map[(arch, fold)], arch, test_patches, test_clip, test_meta, all_idx, device)
            test_preds[(arch, fold)] = mp
            print(f"[R2 Test 4-TTA] {arch}/{fold}: 27,640 panels in {time.time()-t_inf:.1f}s", flush=True)

    test_rows = []
    for i, m in enumerate(test_meta):
        fid = m["frame_id"]
        is_pc = int(m["is_pseudo_color"])
        ct_fold = ct_fold_by_fid.get(fid, "NONE")
        ooc_fold = ct_fold.replace("CT_", "") if ct_fold != "NONE" else ""

        row = {
            "frame_id": fid,
            "panel_token": m["panel_token"],
            "is_pseudo_color": is_pc,
            "ct_fold": ct_fold,
        }
        arch_ooc = {}
        arch_m3 = {}
        for arch, tag in (("convnext_small", "cnx"), ("efficientnet_v2_m", "eff"), ("swin_v2_s", "swin")):
            vals = [float(test_preds[(arch, f)][i]) for f in FOLDS]
            for f, v in zip(FOLDS, vals):
                row[f"p_r2_{tag}_{f}"] = round(v, 6)
            m3 = sum(vals) / 3.0
            ooc_v = float(test_preds[(arch, ooc_fold)][i]) if ooc_fold else m3
            arch_m3[tag] = m3
            arch_ooc[tag] = ooc_v
            row[f"p_r2_{tag}_mean3"] = round(m3, 6)
            row[f"p_r2_{tag}_ooc"] = round(ooc_v, 6)

        row["p_r2_ens_mean3"] = round((arch_m3["cnx"] + arch_m3["eff"] + arch_m3["swin"]) / 3.0, 6)
        row["p_r2_ens_ooc"] = round((arch_ooc["cnx"] + arch_ooc["eff"] + arch_ooc["swin"]) / 3.0, 6)
        test_rows.append(row)

    test_out = PROJECT_DIR / "outputs/predictions/wave3_ir_round2/test_r2_scores.csv"
    test_out.parent.mkdir(parents=True, exist_ok=True)
    with test_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(test_rows[0].keys()))
        w.writeheader()
        w.writerows(test_rows)
    print(f"[Wave3/R2] Saved Test scores -> {test_out} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
