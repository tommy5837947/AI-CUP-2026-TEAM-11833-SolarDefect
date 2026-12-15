"""Group-preserving OOF split creation for the official training set."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping

FIXED_FOLDS = {
    "F0": {"G04"},
    "F1": {"G01", "G03", "G05", "G08", "G11"},
    "F2": {"G02", "G06", "G07", "G09", "G10", "G12"},
}


def load_group_rows(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"frame_id", "group"}.issubset(reader.fieldnames or []):
            raise ValueError("group metadata must contain frame_id and group columns")
        return [{"frame_id": row["frame_id"].strip(), "group": row["group"].strip()} for row in reader]


def build_manifest(
    group_rows: Iterable[Mapping[str, str]],
    folds: Mapping[str, set[str]] | None = None,
) -> list[dict[str, str]]:
    """Assign each frame exactly one held-out fold, without splitting groups."""
    folds = FIXED_FOLDS if folds is None else folds
    group_to_fold = {}
    for fold_name, groups in folds.items():
        for group in groups:
            if group in group_to_fold:
                raise ValueError(f"group {group!r} assigned to multiple folds")
            group_to_fold[group] = fold_name

    seen_frames = set()
    normalized = []
    for row in group_rows:
        frame_id = str(row.get("frame_id", "")).strip()
        group = str(row.get("group", "")).strip()
        if not frame_id or not group:
            raise ValueError("each metadata row must have frame_id and group")
        if frame_id in seen_frames:
            raise ValueError(f"duplicate frame_id: {frame_id}")
        seen_frames.add(frame_id)
        normalized.append((frame_id, group))

    observed_groups = {group for _, group in normalized}
    unassigned = sorted(observed_groups - set(group_to_fold))
    if unassigned:
        raise ValueError(f"unassigned groups: {unassigned}")
    configured_without_data = sorted(set(group_to_fold) - observed_groups)
    if configured_without_data:
        raise ValueError(f"fold groups without data: {configured_without_data}")
    if not normalized:
        raise ValueError("group metadata is empty")

    return [
        {"frame_id": frame_id, "group": group, "fold": group_to_fold[group]}
        for frame_id, group in sorted(normalized)
    ]


def partition_for_fold(
    manifest: Iterable[Mapping[str, str]], fold_name: str
) -> tuple[list[str], list[str]]:
    rows = list(manifest)
    known_folds = {row["fold"] for row in rows}
    if fold_name not in known_folds:
        raise ValueError(f"unknown fold: {fold_name}")
    val_groups = {row["group"] for row in rows if row["fold"] == fold_name}
    train_groups = {row["group"] for row in rows if row["fold"] != fold_name}
    overlap = val_groups & train_groups
    if overlap:
        raise ValueError(f"group leakage in fold {fold_name}: {sorted(overlap)}")
    train_ids = sorted(row["frame_id"] for row in rows if row["fold"] != fold_name)
    val_ids = sorted(row["frame_id"] for row in rows if row["fold"] == fold_name)
    return train_ids, val_ids


def write_manifest(path: str | Path, rows: Iterable[Mapping[str, str]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("frame_id", "group", "fold"))
        writer.writeheader()
        writer.writerows(rows)