"""Train Wave 5B VRAM-safe EO Stage-1 models (yolo11m-seg@1280, yolo26s-seg full@1280) & cache multi-scale 2-view OOF."""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

from .run_stage1_module_seg import TMP_ROOT, ensure_pretrained, sha256
from .stage1_mask_fusion import predict_yolo_seg_2view_hflip

PROJECT_DIR = Path("/mnt/d/AI/AI cup/solar")
FOLDS = ("F0", "F1", "F2")


def train_eo_model(
    arch: str,
    split_name: str,
    *,
    imgsz: int,
    epochs: int,
    patience: int,
    batch_candidates: list[int],
    scale: float,
    mosaic: float,
    save_dir: Path,
    workers: int = 6,
    device: str = "0",
    skip_existing: bool = True,
) -> Path:
    final_best = save_dir / "weights/best.pt"
    if skip_existing and final_best.is_file():
        print(f"[SKIP train] {arch}/{split_name} EO -> {final_best}", flush=True)
        return final_best

    weights_path = ensure_pretrained(f"{arch}.pt", TMP_ROOT / "weights")
    dataset_yaml = TMP_ROOT / "stage1_module_seg_folds" / split_name / "EO/dataset.yaml"
    if not dataset_yaml.is_file():
        raise FileNotFoundError(dataset_yaml)

    is_full = split_name == "full"
    tmp_run_parent = TMP_ROOT / "wave5_stage1_runs" / arch / split_name / "EO"
    t0 = time.time()
    trained_dir = None

    for batch in batch_candidates:
        if (tmp_run_parent / "run").exists():
            shutil.rmtree(tmp_run_parent / "run")
        try:
            model = YOLO(str(weights_path))
            model.train(
                data=str(dataset_yaml),
                epochs=epochs,
                val=(not is_full),
                imgsz=imgsz,
                batch=batch,
                workers=workers,
                device=device,
                project=str(tmp_run_parent),
                name="run",
                exist_ok=True,
                pretrained=True,
                optimizer="AdamW",
                lr0=0.001,
                lrf=0.01,
                patience=0 if is_full else patience,
                scale=scale,
                mosaic=mosaic,
                fliplr=0.5,
                flipud=0.5,
                close_mosaic=0,
                cache="ram",
                amp=True,
                seed=42,
                deterministic=False,
                save_period=0,
                plots=False,
                verbose=False,
            )
            trained_dir = tmp_run_parent / "run"
            break
        except torch.cuda.OutOfMemoryError:
            print(f"[OOM] {arch}/{split_name} EO imgsz={imgsz} batch={batch}, retrying smaller batch...", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()

    if trained_dir is None:
        raise RuntimeError(f"Training failed (OOM or aborted) for {arch}/{split_name} EO imgsz={imgsz}")

    src_ckpt = trained_dir / ("weights/last.pt" if is_full else "weights/best.pt")
    if not src_ckpt.is_file():
        raise RuntimeError(f"Missing checkpoint {src_ckpt}")

    (save_dir / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_ckpt, final_best)
    if (trained_dir / "weights/last.pt").is_file():
        shutil.copy2(trained_dir / "weights/last.pt", save_dir / "weights/last.pt")
    for fname in ("results.csv", "args.yaml"):
        if (trained_dir / fname).is_file():
            shutil.copy2(trained_dir / fname, save_dir / fname)

    cfg = {
        "arch": arch,
        "split": split_name,
        "modality": "EO",
        "img_size": imgsz,
        "epochs": epochs,
        "patience": 0 if is_full else patience,
        "scale": scale,
        "mosaic": mosaic,
        "weights_sha256": sha256(weights_path),
        "elapsed_sec": round(time.time() - t0, 1),
        "finished_local": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (save_dir / "run_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if (tmp_run_parent / "run").exists():
        shutil.rmtree(tmp_run_parent / "run")

    gc.collect()
    torch.cuda.empty_cache()
    print(f"[DONE train] {arch}/{split_name} EO imgsz={imgsz} in {cfg['elapsed_sec']}s -> {final_best}", flush=True)
    return final_best


def cache_eo_oof_2view(
    pred_tag: str,
    weights_by_fold: dict[str, Path],
    imgsz: int,
    *,
    device: str = "0",
    skip_existing: bool = True,
) -> None:
    t0 = time.time()
    for fold in FOLDS:
        out_dir = PROJECT_DIR / "outputs/predictions/wave5_stage1" / pred_tag / fold / "EO"
        p_orig = out_dir / "preds_orig.json"
        p_hflip = out_dir / "preds_hflip.json"
        if skip_existing and p_orig.is_file() and p_hflip.is_file():
            print(f"[SKIP pred] {pred_tag}/{fold} EO 2-view exists.", flush=True)
            continue

        val_dir = TMP_ROOT / "stage1_module_seg_folds" / fold / "EO/images/val"
        if not val_dir.is_dir():
            raise FileNotFoundError(val_dir)
        w_path = weights_by_fold[fold]
        if not w_path.is_file():
            raise FileNotFoundError(w_path)

        orig_by_f, hflip_by_f = predict_yolo_seg_2view_hflip(
            w_path,
            val_dir,
            "EO",
            imgsz,
            conf=0.15,
            iou=0.70,
            max_det=500,
            max_vertices=100,
            batch=4,
            device=device,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        p_orig.write_text(json.dumps(orig_by_f, ensure_ascii=False), encoding="utf-8")
        p_hflip.write_text(json.dumps(hflip_by_f, ensure_ascii=False), encoding="utf-8")

        n_o = sum(len(v) for v in orig_by_f.values())
        n_h = sum(len(v) for v in hflip_by_f.values())
        print(f"[DONE pred] {pred_tag}/{fold} EO imgsz={imgsz}: orig={n_o}, hflip={n_h}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[wave5b/pred] {pred_tag} EO OOF 2-view cached in {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-skip", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="0")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--batch", nargs="+", type=int, default=[2])
    args = parser.parse_args()
    skip = not args.no_skip

    w5_train = PROJECT_DIR / "outputs/training/wave5_stage1"
    s1_train = PROJECT_DIR / "outputs/training/stage1_module_seg"

    if not args.skip_train:
        for fold in FOLDS:
            train_eo_model(
                "yolo11m-seg",
                fold,
                imgsz=1280,
                epochs=30,
                patience=10,
                batch_candidates=args.batch,
                scale=0.70,
                mosaic=0.0,
                save_dir=w5_train / "yolo11m-seg" / fold / "EO",
                workers=args.workers,
                device=args.device,
                skip_existing=skip,
            )
        train_eo_model(
            "yolo11m-seg",
            "full",
            imgsz=1280,
            epochs=26,
            patience=0,
            batch_candidates=args.batch,
            scale=0.70,
            mosaic=0.0,
            save_dir=w5_train / "yolo11m-seg/full/EO",
            workers=args.workers,
            device=args.device,
            skip_existing=skip,
        )
        train_eo_model(
            "yolo26s-seg",
            "full",
            imgsz=1280,
            epochs=26,
            patience=0,
            batch_candidates=args.batch,
            scale=0.70,
            mosaic=0.0,
            save_dir=s1_train / "yolo26s-seg/full/EO",
            workers=args.workers,
            device=args.device,
            skip_existing=skip,
        )

    for pred_tag, arch, imgsz, root in (
        ("yolo11m-seg_1280", "yolo11m-seg", 1280, w5_train),
        ("yolo11m-seg_1536", "yolo11m-seg", 1536, w5_train),
        ("yolo11s-seg", "yolo11s-seg", 1280, s1_train),
        ("yolo26s-seg", "yolo26s-seg", 1280, s1_train),
    ):
        w_map = {fl: root / arch / fl / "EO/weights/best.pt" for fl in FOLDS}
        cache_eo_oof_2view(pred_tag, w_map, imgsz, device=args.device, skip_existing=skip)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
