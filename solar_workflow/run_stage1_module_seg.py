"""Train and predict Stage 1 single-class module segmentation (yolo11s-seg vs yolo26s-seg)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

from .polygon_utils import simplify_polygon

TMP_ROOT = Path("/home/aicup/AI-CUP/solar_work_tmp")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_pretrained(weight_name: str, weights_dir: Path) -> Path:
    weights_dir.mkdir(parents=True, exist_ok=True)
    target = weights_dir / weight_name
    if target.is_file():
        return target
    model = YOLO(weight_name)
    ckpt = Path(getattr(model, "ckpt_path", weight_name))
    if ckpt.is_file():
        shutil.copy2(ckpt, target)
    if not target.is_file():
        raise FileNotFoundError(f"failed to obtain pretrained weights {weight_name}")
    return target


def predict_val_fold(
    weights_path: Path,
    images_dir: Path,
    modality: str,
    fold: str,
    img_size: int,
    output_json: Path,
    *,
    conf: float = 0.01,
    iou: float = 0.7,
    max_det: int = 2000,
    max_vertices: int = 100,
    batch: int = 8,
    device: str = "0",
) -> dict:
    model = YOLO(str(weights_path))
    predictions = []
    for result in model.predict(
        source=str(images_dir),
        imgsz=img_size,
        conf=conf,
        iou=iou,
        max_det=max_det,
        batch=batch,
        device=device,
        retina_masks=True,
        stream=True,
        verbose=False,
        save=False,
    ):
        if result.boxes is None or result.masks is None:
            continue
        frame_id = Path(result.path).stem
        confidences = result.boxes.conf.detach().cpu().tolist()
        polygons = result.masks.xy
        height, width = result.orig_shape
        for confidence, polygon in zip(confidences, polygons):
            points = [
                [
                    round(min(float(width), max(0.0, float(x))), 1),
                    round(min(float(height), max(0.0, float(y))), 1),
                ]
                for x, y in polygon
            ]
            if len({(pt[0], pt[1]) for pt in points}) < 3:
                continue
            try:
                points = simplify_polygon(points, max_vertices=max_vertices)
            except ValueError:
                continue
            points = [[round(x, 1), round(y, 1)] for x, y in points]
            predictions.append({
                "image_id": f"{modality}/{frame_id}",
                "frame_id": frame_id,
                "modality": modality,
                "label": "solar_panel",
                "points": points,
                "score": float(confidence),
            })

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(predictions, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = {
        "fold": fold,
        "modality": modality,
        "weights": str(weights_path),
        "images_dir": str(images_dir),
        "img_size": img_size,
        "conf": conf,
        "iou": iou,
        "predictions": len(predictions),
    }
    output_json.with_name("metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def run_one(
    project: Path,
    dataset_root: Path,
    arch: str,
    fold: str,
    modality: str,
    *,
    epochs: int = 35,
    patience: int = 8,
    workers: int = 8,
    device: str = "0",
    skip_existing: bool = True,
) -> dict:
    weight_name = f"{arch}.pt"
    weights_path = ensure_pretrained(weight_name, TMP_ROOT / "weights")
    dataset_yaml = dataset_root / fold / modality / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"missing dataset yaml: {dataset_yaml}")

    img_size = 1280 if modality == "EO" else 640
    batch_candidates = [2] if modality == "EO" else [32, 16]

    final_train_dir = project / "outputs/training/stage1_module_seg" / arch / fold / modality
    final_best_pt = final_train_dir / "weights/best.pt"
    final_pred_json = project / "outputs/predictions/stage1_module_seg" / arch / fold / modality / "predictions.json"

    if skip_existing and final_best_pt.is_file() and final_pred_json.is_file():
        print(f"[SKIP] {arch} {fold} {modality} already trained and predicted.", flush=True)
        return {"arch": arch, "fold": fold, "modality": modality, "skipped": True}

    tmp_run_parent = TMP_ROOT / "stage1_runs" / arch / fold / modality
    run_name = "run"
    t0 = time.time()

    if not (skip_existing and final_best_pt.is_file()):
        trained_dir = None
        for batch in batch_candidates:
            if (tmp_run_parent / run_name).exists():
                shutil.rmtree(tmp_run_parent / run_name)
            try:
                model = YOLO(str(weights_path))
                model.train(
                    data=str(dataset_yaml),
                    epochs=epochs,
                    val=True,
                    imgsz=img_size,
                    batch=batch,
                    workers=workers,
                    device=device,
                    project=str(tmp_run_parent),
                    name=run_name,
                    exist_ok=True,
                    pretrained=True,
                    optimizer="AdamW",
                    lr0=0.001,
                    lrf=0.01,
                    patience=patience,
                    close_mosaic=5,
                    cache="ram",
                    amp=True,
                    seed=42,
                    deterministic=False,
                    save_period=0,
                    plots=False,
                    verbose=False,
                )
                trained_dir = tmp_run_parent / run_name
                break
            except torch.cuda.OutOfMemoryError:
                print(f"[OOM] {arch} {fold} {modality} batch={batch}, retrying smaller batch...", flush=True)
                torch.cuda.empty_cache()
        if trained_dir is None or not (trained_dir / "weights/best.pt").is_file():
            raise RuntimeError(f"training failed for {arch} {fold} {modality}")

        final_train_dir.mkdir(parents=True, exist_ok=True)
        (final_train_dir / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(trained_dir / "weights/best.pt", final_best_pt)
        if (trained_dir / "weights/last.pt").is_file():
            shutil.copy2(trained_dir / "weights/last.pt", final_train_dir / "weights/last.pt")
        for fname in ("results.csv", "args.yaml"):
            if (trained_dir / fname).is_file():
                shutil.copy2(trained_dir / fname, final_train_dir / fname)
        cfg = {
            "arch": arch,
            "fold": fold,
            "modality": modality,
            "img_size": img_size,
            "epochs": epochs,
            "patience": patience,
            "weights_sha256": sha256(weights_path),
            "elapsed_sec": round(time.time() - t0, 1),
            "finished_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        (final_train_dir / "run_config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    val_images = dataset_root / fold / modality / "images/val"
    meta = predict_val_fold(
        final_best_pt,
        val_images,
        modality,
        fold,
        img_size,
        final_pred_json,
        batch=4 if modality == "EO" else 16,
        device=device,
    )
    elapsed = round(time.time() - t0, 1)
    torch.cuda.empty_cache()
    print(f"[DONE] {arch} {fold} {modality}: {meta['predictions']} preds in {elapsed}s", flush=True)
    return {"arch": arch, "fold": fold, "modality": modality, "elapsed_sec": elapsed, **meta}


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=TMP_ROOT / "stage1_module_seg_folds")
    parser.add_argument("--archs", nargs="+", default=["yolo11s-seg", "yolo26s-seg"])
    parser.add_argument("--folds", nargs="+", default=["F0", "F1", "F2"])
    parser.add_argument("--modalities", nargs="+", default=["EO", "IR"])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--no-skip", action="store_true")
    args = parser.parse_args()

    summary = []
    for modality in args.modalities:
        for arch in args.archs:
            for fold in args.folds:
                res = run_one(
                    project,
                    args.dataset_root,
                    arch,
                    fold,
                    modality,
                    epochs=args.epochs,
                    patience=args.patience,
                    workers=args.workers,
                    device=args.device,
                    skip_existing=not args.no_skip,
                )
                summary.append(res)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
