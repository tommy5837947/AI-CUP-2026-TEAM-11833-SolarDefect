"""Create a submission JSON from full-data detector outputs and a full-data reason model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys

import cv2
import numpy as np
from PIL import Image
from .ir_physical_features import classify_hotspot_reason, compute_oriented_stripe_features
from .scoring import polygon_from_points
from .polygon_utils import simplify_polygon

PROJECT = Path(__file__).resolve().parents[1]
REASON_DIR = PROJECT / "official" / "aicup_pv_baseline" / "reason"
sys.path.insert(0, str(REASON_DIR))
sys.path.insert(0, str(PROJECT / "official" / "aicup_pv_baseline"))
from reason.common import ANOMALY, bbox, describe
from reasoner import load as load_reasoner, predict as predict_reasons

LABELS_BY_MODALITY = {
    "EO": {"solar_panel", "crack"},
    "IR": {"solar_panel", "hotspot"},
}
# Pooled group-safe OOF thresholds (development estimate; tuned on these labels).
DEFAULT_THRESHOLDS = {"solar_panel": 0.7, "crack": 0.005, "hotspot": 0.001}


def parse_thresholds(value):
    result = dict(DEFAULT_THRESHOLDS)
    for item in value.split(","):
        if not item.strip():
            continue
        if item.count("=") != 1:
            raise ValueError("threshold format: solar_panel=0.25,crack=0.25,hotspot=0.25")
        label, raw = (part.strip() for part in item.split("=", 1))
        if label not in result:
            raise ValueError(f"unknown label {label!r}")
        threshold = float(raw)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"threshold for {label} must be in [0, 1]")
        result[label] = threshold
    return result


def read_test_keys(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if "filename" not in (reader.fieldnames or []):
            raise ValueError("test image list must have a filename column")
        keys = [row["filename"].strip() for row in reader]
    if not keys or any(not key for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("test image list is empty or contains blank/duplicate paths")
    key_by_frame = {}
    for key in keys:
        parts = PurePosixPath(key).parts
        if len(parts) < 4 or parts[0] != "test" or parts[1] not in LABELS_BY_MODALITY:
            raise ValueError(f"unexpected test image path: {key}")
        frame_id = PurePosixPath(parts[-1]).stem
        marker = (parts[1], frame_id)
        if marker in key_by_frame:
            raise ValueError(f"duplicate test modality/frame: {marker}")
        key_by_frame[marker] = key
    return keys, key_by_frame


def read_predictions(path: Path, modality: str, key_by_frame, thresholds):
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"prediction file must contain a list: {path}")
    output = []
    for index, item in enumerate(records):
        frame_id = str(item.get("frame_id", ""))
        label = str(item.get("label", ""))
        if item.get("modality") != modality:
            raise ValueError(f"{path}[{index}] has the wrong modality")
        if (modality, frame_id) not in key_by_frame:
            raise ValueError(f"{path}[{index}] refers to an image absent from the test list")
        if label not in LABELS_BY_MODALITY[modality]:
            raise ValueError(f"{path}[{index}] has an unsupported class {label!r}")
        score = float(item.get("score", 1.0))
        if not math.isfinite(score) or score < thresholds[label] or score > 1:
            continue
        points = item.get("points")
        if polygon_from_points(points) is None:
            continue
        if len(points) > 100:
            points = simplify_polygon(points, max_vertices=100)
        output.append({
            "image_id": f"{modality}/{frame_id}",
            "frame_id": frame_id,
            "modality": modality,
            "label": label,
            "points": points,
            "score": score,
            "box": bbox(points),
        })
    return output


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _filter_paired_objects_for_prompt(target_label: str, paired_objects, paired_ir_hotspot_conf: float):
    """Filter low-confidence paired IR hotspots when prompting EO crack reasons without mutating inputs."""
    if target_label != "crack" or paired_objects is None or paired_ir_hotspot_conf <= 0:
        return paired_objects
    return [
        {**obj, "label": "solar_panel"}
        if (obj["label"] == "hotspot" and float(obj.get("score", 1.0)) < paired_ir_hotspot_conf)
        else obj
        for obj in paired_objects
    ]


def _load_bt601_gray(image_path: Path) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(image_path)
    return np.clip(0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2], 0, 255).astype(np.uint8)


def build_submission(test_images_csv: Path, dataset_root: Path,
                     eo_predictions_path: Path, ir_predictions_path: Path,
                     model_dir: Path, candidates_path: Path, output_path: Path,
                     confidence: str, device: str, batch_size: int,
                     paired_ir_hotspot_conf: float = 0.0,
                     hotspot_reason_mode: str = "qwen",
                     ir_gray_dir: Path | None = None):
    if not math.isfinite(paired_ir_hotspot_conf) or not 0.0 <= paired_ir_hotspot_conf <= 1.0:
        raise ValueError("paired_ir_hotspot_conf must be in [0, 1]")
    if hotspot_reason_mode not in {"qwen", "physical_medoid"}:
        raise ValueError(f"unknown hotspot_reason_mode: {hotspot_reason_mode!r}")
    thresholds = parse_thresholds(confidence)
    keys, key_by_frame = read_test_keys(test_images_csv)
    missing_images = [
        str(dataset_root / key)
        for key in keys if not (dataset_root / key).is_file()
    ]
    if missing_images:
        raise FileNotFoundError(
            f"official test images are not available yet; {len(missing_images)} missing, "
            f"first: {missing_images[0]}"
        )

    detections = (
        read_predictions(eo_predictions_path, "EO", key_by_frame, thresholds)
        + read_predictions(ir_predictions_path, "IR", key_by_frame, thresholds)
    )
    by_image = {}
    for item in detections:
        by_image.setdefault(item["image_id"], []).append(item)

    image_sizes = {}
    for marker, key in key_by_frame.items():
        with Image.open(dataset_root / key) as image:
            image_sizes[marker] = image.size

    gray_cache: dict[str, np.ndarray] = {}
    prompts, labels, target_indices = [], [], []
    for index, target in enumerate(detections):
        if target["label"] not in ANOMALY:
            continue
        modality, frame_id = target["modality"], target["frame_id"]
        other = "IR" if modality == "EO" else "EO"
        width, height = image_sizes[(modality, frame_id)]
        paired_size = image_sizes.get((other, frame_id))
        paired_objects = by_image.get(f"{other}/{frame_id}")
        if paired_size is None:
            paired_width = paired_height = None
            paired_objects = None
        else:
            paired_width, paired_height = paired_size
            if paired_objects is None:
                paired_objects = []

        if target["label"] == "hotspot" and hotspot_reason_mode == "physical_medoid":
            if frame_id not in gray_cache:
                candidate_gray = (ir_gray_dir / f"{frame_id}.jpg") if ir_gray_dir is not None else None
                if candidate_gray is not None and candidate_gray.is_file():
                    gray_im = cv2.imread(str(candidate_gray), cv2.IMREAD_GRAYSCALE)
                    if gray_im is None:
                        raise FileNotFoundError(candidate_gray)
                    gray_cache[frame_id] = gray_im
                else:
                    gray_cache[frame_id] = _load_bt601_gray(dataset_root / key_by_frame[("IR", frame_id)])
            stripe_feats = compute_oriented_stripe_features(gray_cache[frame_id], target["points"])
            paired_cracks = [obj for obj in (paired_objects or []) if obj["label"] == "crack"]
            n_frame_hots = sum(1 for obj in by_image[target["image_id"]] if obj["label"] == "hotspot")
            _, reason = classify_hotspot_reason(
                stripe_feats,
                paired_cracks,
                target["box"],
                (width, height),
                paired_size,
                n_frame_hots,
            )
            detections[index]["reason"] = reason
            continue

        prompts.append(describe(
            target, by_image[target["image_id"]], width, height, modality,
            _filter_paired_objects_for_prompt(target["label"], paired_objects, paired_ir_hotspot_conf),
            paired_width, paired_height,
        ))
        labels.append(target["label"])
        target_indices.append(index)

    candidate_data = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates = {
        label: [text for text, _ in candidate_data.get(label, [])]
        for label in ANOMALY
    }
    missing = [label for label in ANOMALY if labels.count(label) and not candidates[label]]
    if missing:
        raise ValueError(f"no training reason candidates available for detected classes: {missing}")

    reasons = []
    if prompts:
        tokenizer, model = load_reasoner(model_dir, device=device)
        reasons = predict_reasons(
            tokenizer, model, prompts, labels, candidates, mode="snap", bs=batch_size
        )
        del model, tokenizer
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    for index, reason in zip(target_indices, reasons):
        detections[index]["reason"] = reason.strip()

    submission = {key: [] for key in keys}
    for item in detections:
        key = key_by_frame[(item["modality"], item["frame_id"])]
        result = {"label": item["label"], "points": item["points"]}
        if item["label"] in ANOMALY:
            result["reason"] = str(item.get("reason", "")).strip()
            if not result["reason"]:
                raise ValueError(f"empty reason for {item['image_id']} {item['label']}")
        submission[key].append(result)

    for key, objects in submission.items():
        if len(objects) > 500:
            raise ValueError(f"{key} has {len(objects)} objects; official limit is 500 per image")
        if any(len(item["points"]) > 100 for item in objects):
            raise ValueError(f"{key} contains a polygon with more than 100 vertices")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(submission, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "test_images_csv": str(test_images_csv),
        "test_image_count": len(keys),
        "dataset_root": str(dataset_root),
        "detector_predictions": {
            "EO": {"path": str(eo_predictions_path), "sha256": file_sha256(eo_predictions_path)},
            "IR": {"path": str(ir_predictions_path), "sha256": file_sha256(ir_predictions_path)},
        },
        "reason_model": str(model_dir),
        "reason_candidates": {"path": str(candidates_path), "sha256": file_sha256(candidates_path)},
        "confidence_thresholds": thresholds,
        "paired_ir_hotspot_conf_for_crack_reason": paired_ir_hotspot_conf,
        "hotspot_reason_mode": hotspot_reason_mode,
        "mode": "snap-to-training-reason",
        "output": str(output_path),
        "output_sha256": file_sha256(output_path),
        "objects": sum(len(objects) for objects in submission.values()),
        "anomalies": sum(
            1 for objects in submission.values()
            for item in objects if item["label"] in ANOMALY
        ),
    }
    output_path.with_name("metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-images-csv", type=Path, default=PROJECT / "official/author-kit_1012/test_images.csv")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT / "data/raw/9_16_train_set")
    parser.add_argument("--eo-predictions", type=Path, required=True)
    parser.add_argument("--ir-predictions", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=PROJECT / "outputs/reasoning/full/sft_data/candidates.json")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/submissions/solar_aicup_2026.json")
    parser.add_argument("--conf", default="solar_panel=0.25,crack=0.25,hotspot=0.25")
    parser.add_argument("--paired-ir-hotspot-conf", type=float, default=0.0)
    parser.add_argument("--hotspot-reason-mode", choices=["qwen", "physical_medoid"], default="qwen")
    parser.add_argument("--ir-gray-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    try:
        parse_thresholds(args.conf)
        if not math.isfinite(args.paired_ir_hotspot_conf) or not 0.0 <= args.paired_ir_hotspot_conf <= 1.0:
            raise ValueError("--paired-ir-hotspot-conf must be in [0, 1]")
    except ValueError as exc:
        parser.error(str(exc))
    build_submission(
        args.test_images_csv, args.dataset_root, args.eo_predictions, args.ir_predictions,
        args.model, args.candidates, args.output, args.conf, args.device, args.batch_size,
        paired_ir_hotspot_conf=args.paired_ir_hotspot_conf,
        hotspot_reason_mode=args.hotspot_reason_mode,
        ir_gray_dir=args.ir_gray_dir,
    )


if __name__ == "__main__":
    main()
