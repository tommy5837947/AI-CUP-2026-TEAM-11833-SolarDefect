"""LabelMe dataset readers for fold-safe evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def load_ground_truth(train_root: str | Path, frame_ids: Iterable[str] | None = None) -> list[dict]:
    """Load polygon labels; image IDs retain modality because EO/IR are not registered."""
    train_root = Path(train_root)
    allowed = None if frame_ids is None else set(frame_ids)
    objects = []
    for modality in ("EO", "IR"):
        label_dir = train_root / modality / "label"
        for path in sorted(label_dir.glob("*.json")):
            if allowed is not None and path.stem not in allowed:
                continue
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            for shape in data.get("shapes", []):
                objects.append({
                    "image_id": f"{modality}/{path.stem}",
                    "frame_id": path.stem,
                    "modality": modality,
                    "label": shape["label"],
                    "points": shape.get("points", []),
                    "reason": shape.get("reason", ""),
                })
    return objects