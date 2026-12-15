from __future__ import annotations

import csv
import html
import json
import math
import os
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
BASE_ROOT = PROJECT / "visualizations/panel_pipeline/step_01_crops/annotation_rectangles"
INPUT_CSV = BASE_ROOT / "manifest.csv"
OUTPUT_ROOT = BASE_ROOT / "perspective_rectified"
MODALITIES = ("EO", "IR")
FOLDS = ("F0", "F1", "F2")
PAGE_SIZE = 96
FRAME_EDGE_TOLERANCE = 2.5
LINE_SEARCH_RADIUS = 6


def _ordered(points: np.ndarray) -> np.ndarray:
    points = np.unique(np.asarray(points, dtype=np.float32).reshape(-1, 2), axis=0)
    if len(points) < 3:
        raise ValueError(f"a panel shape needs at least three distinct points, got {points.tolist()}")
    hull = cv2.convexHull(points).reshape(-1, 2)
    center = hull.mean(axis=0)
    angles = np.arctan2(hull[:, 1] - center[1], hull[:, 0] - center[0])
    ordered = hull[np.argsort(angles)]
    area2 = float(np.sum(ordered[:, 0] * np.roll(ordered[:, 1], -1) - np.roll(ordered[:, 0], -1) * ordered[:, 1]))
    if area2 < 0:
        ordered = ordered[::-1]
    start = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def _on_frame(point: np.ndarray, width: int, height: int) -> set[str]:
    x, y = map(float, point)
    sides = set()
    if x <= FRAME_EDGE_TOLERANCE:
        sides.add("left")
    if x >= width - 1 - FRAME_EDGE_TOLERANCE:
        sides.add("right")
    if y <= FRAME_EDGE_TOLERANCE:
        sides.add("top")
    if y >= height - 1 - FRAME_EDGE_TOLERANCE:
        sides.add("bottom")
    return sides


def _border_edges(points: np.ndarray, width: int, height: int) -> list[tuple[int, str]]:
    output = []
    for i, first in enumerate(points):
        second = points[(i + 1) % len(points)]
        shared = _on_frame(first, width, height) & _on_frame(second, width, height)
        if shared:
            output.append((i, sorted(shared)[0]))
    return output


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _line_intersection(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray | None:
    ab, cd = b - a, d - c
    denominator = _cross(ab, cd)
    if abs(denominator) < 1e-6:
        return None
    t = _cross(c - a, cd) / denominator
    return (a + t * ab).astype(np.float32)


def _reduce_to_quad(points: np.ndarray) -> np.ndarray:
    vertices = _ordered(points)
    while len(vertices) > 4:
        turns = []
        for i, current in enumerate(vertices):
            incoming = current - vertices[(i - 1) % len(vertices)]
            outgoing = vertices[(i + 1) % len(vertices)] - current
            turns.append(abs(_cross(incoming, outgoing)) / max(float(np.linalg.norm(incoming) * np.linalg.norm(outgoing)), 1e-6))
        vertices = np.delete(vertices, int(np.argmin(turns)), axis=0)
    return _ordered(vertices)


def _fallback_quad(points: np.ndarray) -> tuple[np.ndarray, str]:
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)))
    try:
        ordered = _ordered(box)
        if len(ordered) == 4 and abs(float(cv2.contourArea(ordered))) > 1.0:
            return ordered, "min_area_rect"
    except ValueError:
        pass
    x1, y1 = np.min(points, axis=0).astype(float)
    x2, y2 = np.max(points, axis=0).astype(float)
    if x2 - x1 < 2:
        x1, x2 = x1 - 1, x2 + 1
    if y2 - y1 < 2:
        y1, y2 = y1 - 1, y2 + 1
    return np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32), "degenerate_bbox"


def _edge_angle_length(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    vector = b - a
    length = float(np.linalg.norm(vector))
    return math.atan2(float(vector[1]), float(vector[0])) % math.pi, length


def _angle_difference(a: float, b: float) -> float:
    delta = abs(a - b) % math.pi
    return min(delta, math.pi - delta)


def _reference_length(
    a: np.ndarray,
    b: np.ndarray,
    center: np.ndarray,
    local_edges: list[tuple[float, float, float, float]],
    global_edges: list[tuple[float, float]],
) -> tuple[float | None, str]:
    angle, visible_length = _edge_angle_length(a, b)
    local = [
        (_angle_difference(angle, edge_angle), math.hypot(mx - center[0], my - center[1]), length)
        for edge_angle, length, mx, my in local_edges
        if _angle_difference(angle, edge_angle) <= math.radians(18)
    ]
    if local:
        nearest = sorted(local, key=lambda item: (item[0], item[1]))[:8]
        return float(np.median([item[2] for item in nearest])), "same_frame_lines"
    global_match = [
        (_angle_difference(angle, edge_angle), length)
        for edge_angle, length in global_edges
        if _angle_difference(angle, edge_angle) <= math.radians(18)
    ]
    if global_match:
        nearest = sorted(global_match, key=lambda item: item[0])[:64]
        return float(np.median([item[1] for item in nearest])), "dataset_lines"
    return visible_length, "no_reference"


def _recover_clipped_corner(points: np.ndarray, width: int, height: int) -> np.ndarray | None:
    flags = [bool(_on_frame(points[i], width, height) & _on_frame(points[(i + 1) % len(points)], width, height)) for i in range(len(points))]
    count = len(points)
    for start, is_border in enumerate(flags):
        if not is_border or flags[(start - 1) % count]:
            continue
        end_edge = start
        while flags[(end_edge + 1) % count]:
            end_edge = (end_edge + 1) % count
            if end_edge == start:
                break
        prev_vertex = (start - 1) % count
        end_vertex = (end_edge + 1) % count
        next_vertex = (end_vertex + 1) % count
        corner = _line_intersection(points[prev_vertex], points[start], points[end_vertex], points[next_vertex])
        if corner is None:
            continue
        remaining = []
        index = next_vertex
        while index != prev_vertex:
            remaining.append(points[index])
            index = (index + 1) % count
        if len(remaining) != 3:
            continue
        quad = np.vstack([corner, np.asarray(remaining, dtype=np.float32)])
        if len(quad) == 4:
            return _ordered(quad)
    return None


def _recover_clipped_polygon(points: np.ndarray, width: int, height: int) -> np.ndarray | None:
    border_indices = {index for index, _ in _border_edges(points, width, height)}
    if not border_indices:
        return None
    panel_edges = [index for index in range(len(points)) if index not in border_indices]
    if len(panel_edges) != 4:
        return None
    corners = []
    for current, following in zip(panel_edges, panel_edges[1:] + panel_edges[:1]):
        corner = _line_intersection(
            points[current], points[(current + 1) % len(points)],
            points[following], points[(following + 1) % len(points)],
        )
        if corner is None:
            return None
        corners.append(corner)
    try:
        quad = _ordered(np.asarray(corners, dtype=np.float32))
        contour = quad.reshape(-1, 1, 2)
        if len(quad) != 4 or abs(float(cv2.contourArea(contour))) <= 1.0 or not cv2.isContourConvex(np.rint(quad).astype(np.int32).reshape(-1, 1, 2)):
            return None
        if any(cv2.pointPolygonTest(contour, (float(x), float(y)), True) < -3.0 for x, y in points):
            return None
        return quad
    except ValueError:
        return None


def _extend_clipped_side(
    quad: np.ndarray,
    edge_index: int,
    width: int,
    height: int,
    local_edges: list[tuple[float, float, float, float]],
    global_edges: list[tuple[float, float]],
) -> tuple[np.ndarray, str]:
    count = len(quad)
    i, j = edge_index, (edge_index + 1) % count
    prev_i, next_j = (i - 1) % count, (j + 1) % count
    center = quad.mean(axis=0)
    p = quad.copy()
    sources = []
    for endpoint, neighbor in ((i, prev_i), (j, next_j)):
        visible = float(np.linalg.norm(quad[endpoint] - quad[neighbor]))
        expected, source = _reference_length(quad[neighbor], quad[endpoint], center, local_edges, global_edges)
        expected = max(visible, expected or visible)
        direction = quad[endpoint] - quad[neighbor]
        if visible > 1e-6:
            p[endpoint] = quad[endpoint] + direction / visible * (expected - visible)
        sources.append(source)
    status = "edge_extension_" + ("same_frame" if "same_frame_lines" in sources else "dataset" if "dataset_lines" in sources else "unresolved")
    return _ordered(p), status


def _extend_clipped_corner(
    quad: np.ndarray,
    border_edges: list[tuple[int, str]],
    width: int,
    height: int,
    local_edges: list[tuple[float, float, float, float]],
    global_edges: list[tuple[float, float]],
) -> tuple[np.ndarray, str] | None:
    indices = [item[0] for item in border_edges]
    if len(indices) != 2 or (indices[0] - indices[1]) % 4 not in (1, 3):
        return None
    shared = set((indices[0], (indices[0] + 1) % 4)) & set((indices[1], (indices[1] + 1) % 4))
    if len(shared) != 1:
        return None
    corner_index = shared.pop()
    far_index = (corner_index + 2) % 4
    adjacent = ((corner_index + 1) % 4, (corner_index - 1) % 4)
    center = quad.mean(axis=0)
    p = quad.copy()
    sources = []
    for endpoint in adjacent:
        visible = float(np.linalg.norm(quad[endpoint] - quad[far_index]))
        expected, source = _reference_length(quad[far_index], quad[endpoint], center, local_edges, global_edges)
        expected = max(visible, expected or visible)
        direction = quad[endpoint] - quad[far_index]
        if visible > 1e-6:
            p[endpoint] = quad[endpoint] + direction / visible * (expected - visible)
        sources.append(source)
    p[corner_index] = p[adjacent[0]] + p[adjacent[1]] - p[far_index]
    status = "corner_affine_" + ("same_frame" if "same_frame_lines" in sources else "dataset" if "dataset_lines" in sources else "unresolved")
    return _ordered(p), status


def _extend_clipped_triangle(
    triangle: np.ndarray,
    border_edge: tuple[int, str],
    width: int,
    height: int,
    local_edges: list[tuple[float, float, float, float]],
    global_edges: list[tuple[float, float]],
) -> tuple[np.ndarray, str] | None:
    edge_index, _ = border_edge
    first, second = triangle[edge_index], triangle[(edge_index + 1) % 3]
    apex = triangle[(edge_index + 2) % 3]
    center = triangle.mean(axis=0)
    extended = []
    sources = []
    for endpoint in (first, second):
        visible = float(np.linalg.norm(endpoint - apex))
        expected, source = _reference_length(apex, endpoint, center, local_edges, global_edges)
        expected = max(visible, expected or visible)
        extended.append(apex + (endpoint - apex) * (expected / max(visible, 1e-6)))
        sources.append(source)
    fourth = extended[0] + extended[1] - apex
    quad = _ordered(np.asarray([apex, extended[0], fourth, extended[1]], dtype=np.float32))
    if "same_frame_lines" in sources:
        source = "same_frame"
    elif "dataset_lines" in sources:
        source = "dataset"
    else:
        source = "unresolved"
    return quad, f"triangle_affine_extension_{source}"


def _hough_lines(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 155, L2gradient=True)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 25, minLineLength=24, maxLineGap=10)
    segments = np.empty((0, 4), dtype=np.float32) if lines is None else lines.reshape(-1, 4).astype(np.float32)
    vectors = segments[:, 2:] - segments[:, :2]
    lengths = np.linalg.norm(vectors, axis=1)
    angles = np.arctan2(vectors[:, 1], vectors[:, 0]) % math.pi
    midpoints = (segments[:, :2] + segments[:, 2:]) * 0.5
    return segments, angles, lengths, midpoints


def _refine_edges(
    quad: np.ndarray,
    line_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    width: int,
    height: int,
) -> tuple[np.ndarray, list[float]]:
    lines, line_angles, line_lengths, line_midpoints = line_data
    refined_lines = []
    offsets = [0.0] * 4
    for i, first in enumerate(quad):
        second = quad[(i + 1) % 4]
        vector = second - first
        length = float(np.linalg.norm(vector))
        target_angle, _ = _edge_angle_length(first, second)
        midpoint = (first + second) * 0.5
        is_frame_edge = bool(_on_frame(first, width, height) & _on_frame(second, width, height))
        best_line = (first, second)
        if not is_frame_edge and len(lines) and length > 20:
            tangent = vector / length
            normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
            angle_delta = np.abs(line_angles - target_angle) % math.pi
            angle_delta = np.minimum(angle_delta, math.pi - angle_delta)
            projections_a = (lines[:, :2] - first) @ tangent
            projections_b = (lines[:, 2:] - first) @ tangent
            overlap = np.maximum(
                0.0,
                np.minimum(length, np.maximum(projections_a, projections_b))
                - np.maximum(0.0, np.minimum(projections_a, projections_b)),
            ) / length
            line_offsets = (line_midpoints - midpoint) @ normal
            eligible = np.flatnonzero(
                (angle_delta <= math.radians(7))
                & (overlap >= 0.38)
                & (np.abs(line_offsets) <= LINE_SEARCH_RADIUS + 2)
                & (line_lengths >= min(24.0, length * 0.28))
            )
            if eligible.size:
                order = np.lexsort((-line_lengths[eligible], -overlap[eligible], np.abs(line_offsets[eligible])))
                best = int(eligible[order[0]])
                best_line = (lines[best, :2], lines[best, 2:])
                offsets[i] = float(line_offsets[best])
        refined_lines.append(best_line)

    refined = []
    for i in range(4):
        previous = refined_lines[(i - 1) % 4]
        current = refined_lines[i]
        corner = _line_intersection(previous[0], previous[1], current[0], current[1])
        if corner is None or not np.isfinite(corner).all():
            return quad, [0.0] * 4
        refined.append(corner)
    try:
        result = _ordered(np.asarray(refined, dtype=np.float32))
        if len(result) != 4 or not cv2.isContourConvex(np.rint(result).astype(np.int32).reshape(-1, 1, 2)):
            return quad, [0.0] * 4
        return result, offsets
    except ValueError:
        return quad, [0.0] * 4


def _prepare_quad(
    points: np.ndarray,
    width: int,
    height: int,
    local_edges: list[tuple[float, float, float, float]],
    global_edges: list[tuple[float, float]],
) -> tuple[np.ndarray, str, str]:
    quad = _ordered(points)
    if len(quad) == 3:
        edge_info = _border_edges(quad, width, height)
        if len(edge_info) == 1:
            extended = _extend_clipped_triangle(quad, edge_info[0], width, height, local_edges, global_edges)
            if extended is not None and len(extended[0]) == 4 and abs(float(cv2.contourArea(extended[0]))) > 1.0:
                return extended[0], extended[1], edge_info[0][1]
        fallback, fallback_type = _fallback_quad(quad)
        return fallback, f"triangle_{fallback_type}_fallback", ",".join(side for _, side in edge_info)
    clip_names = []
    edge_info = _border_edges(quad, width, height)
    clip_names.extend(side for _, side in edge_info)
    if len(quad) > 4:
        recovered = _recover_clipped_polygon(quad, width, height)
        if recovered is not None:
            return recovered, "clipped_polygon_line_intersection", ",".join(sorted(set(clip_names)))
        recovered = _recover_clipped_corner(quad, width, height)
        if recovered is not None:
            quad, method = recovered, "corner_line_intersection"
        else:
            quad, method = _reduce_to_quad(quad), "polygon_line_approximation"
    else:
        method = "annotation_quad"

    edge_info = _border_edges(quad, width, height)
    if len(edge_info) == 1:
        quad, method = _extend_clipped_side(quad, edge_info[0][0], width, height, local_edges, global_edges)
    elif len(edge_info) >= 2:
        corner = _extend_clipped_corner(quad, edge_info, width, height, local_edges, global_edges)
        if corner is not None:
            quad, method = corner
        else:
            method = "frame_clip_unresolved"
    if len(quad) != 4 or abs(float(cv2.contourArea(quad))) <= 1.0:
        quad, fallback_type = _fallback_quad(quad)
        method = f"{method}_{fallback_type}_fallback"
    return quad, method, ",".join(sorted(set(clip_names)))


def _rectify(image: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, int, int, float, float]:
    if np.asarray(quad).shape != (4, 2):
        raise ValueError(f"perspective transform needs four corners, got {np.asarray(quad).shape}")
    width = max(2, int(round((np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2)))
    height = max(2, int(round((np.linalg.norm(quad[2] - quad[1]) + np.linalg.norm(quad[3] - quad[0])) / 2)))
    if max(width, height) > 4096:
        raise ValueError(f"unusually large rectified panel: {width}x{height}")
    destination = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), destination)
    warped = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    valid = cv2.warpPerspective(
        np.full(image.shape[:2], 255, dtype=np.uint8),
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    bgra = cv2.cvtColor(warped, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = valid
    return bgra, width, height, width / height, 1.0 - float(np.mean(valid > 0))


def _png_dimensions(path: Path) -> tuple[int, int] | None:
    try:
        with path.open("rb") as stream:
            header = stream.read(24)
        if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        return struct.unpack(">II", header[16:24])
    except OSError:
        return None


def _blank_fraction(path: Path) -> float:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        return 0.0
    return 1.0 - float(np.mean(image[:, :, 3] > 0))


def _preview(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        image = (image[:, :, :3].astype(np.float32) * alpha + 248.0 * (1.0 - alpha)).astype(np.uint8)
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    scale = min((width - 8) / image.shape[1], (height - 28) / image.shape[0])
    resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    x, y = (width - resized.shape[1]) // 2, 4 + (height - 28 - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def _write_pair_sheet(rows: list[dict], output: Path) -> None:
    columns, row_count, half_w, tile_h = 4, 6, 230, 220
    tile_w = half_w * 2
    canvas = np.full((row_count * tile_h, columns * tile_w, 3), 248, dtype=np.uint8)
    indices = np.linspace(0, len(rows) - 1, min(24, len(rows)), dtype=int)
    for index, row_index in enumerate(indices):
        row = rows[int(row_index)]
        original = cv2.imread(str(BASE_ROOT / row["crop_path"]), cv2.IMREAD_COLOR)
        corrected = cv2.imread(str(OUTPUT_ROOT / row["rectified_path"]), cv2.IMREAD_UNCHANGED)
        if original is None or corrected is None:
            raise FileNotFoundError(f"missing comparison crop for {row['frame_id']}/{row['panel_id']}")
        left = _preview(original, half_w, tile_h - 24)
        right = _preview(corrected, half_w, tile_h - 24)
        x, y = (index % columns) * tile_w, (index // columns) * tile_h
        canvas[y : y + tile_h - 24, x : x + half_w] = left
        canvas[y : y + tile_h - 24, x + half_w : x + tile_w] = right
        caption = f"{row['frame_id']} M{int(row['panel_id']):03d} · ratio {row['rectified_ratio']:.2f} · blank {row['blank_fraction']:.0%}"
        cv2.putText(canvas, caption[:54], (x + 4, y + tile_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (30, 30, 30), 1, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"could not write comparison sheet: {output}")


def _write_gallery(rows: list[dict], group_frames: dict[str, int]) -> None:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["modality"], row["fold"])].append(row)
    index = [
        "<!doctype html><html lang='zh-Hant'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>透視矯正面板檢視</title>",
        "<style>body{font:16px system-ui,sans-serif;margin:24px;background:#111827;color:#e5e7eb}a{color:#7dd3fc}table{border-collapse:collapse}td,th{padding:9px 12px;border-bottom:1px solid #374151;text-align:left}.note{color:#cbd5e1}</style>",
        "<h1>透視矯正面板檢視</h1><p class='note'>左右比較：左側是原矩形外接裁切，右側是透視矯正。依標註直線／影像邊緣推定四角；畫面外區域以透明留白表示。尺寸按四邊平均長度保持原比例，不做細部瑕疵切割。</p>",
        "<table><thead><tr><th>模態</th><th>Fold</th><th>來源影格</th><th>面板數</th><th>比較圖庫</th><th>拼圖</th></tr></thead><tbody>",
    ]
    for modality in MODALITIES:
        for fold in FOLDS:
            group = groups[(modality, fold)]
            page_count = math.ceil(len(group) / PAGE_SIZE)
            index.append(
                f"<tr><td>{modality}</td><td>{fold}</td><td>{group_frames[f'{modality}/{fold}']:,}</td><td>{len(group):,}</td>"
                f"<td><a href='gallery/{modality}/{fold}/page_001.html'>開啟比較圖庫</a> ({page_count} 頁)</td>"
                f"<td><a href='contact_sheets/{modality}_{fold}.jpg'>原裁切／矯正拼圖</a></td></tr>"
            )
    index.extend(["</tbody></table>", "<p><a href='manifest.csv'>CSV 矯正索引</a> · <a href='summary.json'>摘要 JSON</a> · <a href='../index.html'>回裁切總覽</a></p></html>"])
    (OUTPUT_ROOT / "index.html").write_text("\n".join(index), encoding="utf-8")

    for (modality, fold), group in groups.items():
        page_dir = OUTPUT_ROOT / "gallery" / modality / fold
        page_dir.mkdir(parents=True, exist_ok=True)
        page_count = math.ceil(len(group) / PAGE_SIZE)
        for start in range(0, len(group), PAGE_SIZE):
            page_num = start // PAGE_SIZE + 1
            cards = []
            for row in group[start : start + PAGE_SIZE]:
                original = Path(os.path.relpath(BASE_ROOT / row["crop_path"], page_dir)).as_posix()
                corrected = Path(os.path.relpath(OUTPUT_ROOT / row["rectified_path"], page_dir)).as_posix()
                overlay = Path(os.path.relpath(BASE_ROOT / row["overlay_path"], page_dir)).as_posix()
                method = html.escape(row["rectification_method"])
                cards.append(
                    "<article class='card'>"
                    f"<b>{html.escape(row['frame_id'])} · M{int(row['panel_id']):03d}</b>"
                    "<div class='pair'><figure><figcaption>原矩形裁切</figcaption>"
                    f"<a href='{original}'><img loading='lazy' src='{original}' alt='original crop'></a></figure>"
                    "<figure><figcaption>透視矯正（透明區域為缺失部分）</figcaption>"
                    f"<a href='{corrected}'><img loading='lazy' src='{corrected}' alt='rectified panel'></a></figure></div>"
                    f"<div>尺寸 {row['rectified_width']}×{row['rectified_height']} · 比例 {row['rectified_ratio']:.3f} · 空白 {row['blank_fraction']:.1%}</div>"
                    f"<div>方法 {method} · 邊界 {html.escape(row['clipped_sides'] or '無')}</div>"
                    f"<div><a href='{overlay}'>回看原圖框</a></div></article>"
                )
            nav = " ".join(f"<a class='{'current' if p == page_num else ''}' href='page_{p:03d}.html'>{p}</a>" for p in range(1, page_count + 1))
            (page_dir / f"page_{page_num:03d}.html").write_text(
                "<!doctype html><html lang='zh-Hant'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>{modality}/{fold} 透視矯正</title>"
                "<style>body{font:14px system-ui,sans-serif;margin:18px;background:#111827;color:#e5e7eb}a{color:#7dd3fc}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:12px}.card{background:#1f2937;padding:9px;border-radius:8px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px}.pair figure{margin:6px 0}.pair figcaption{font-size:12px;color:#cbd5e1}.pair img{width:100%;height:210px;object-fit:contain;background:#f3f4f6}.card div{margin-top:5px}.nav{display:flex;gap:6px;flex-wrap:wrap;margin:14px 0}.nav a{padding:4px 7px;background:#374151;border-radius:4px}.nav .current{background:#0369a1;color:white}</style>"
                f"<h1>{modality}/{fold} 透視矯正（第 {page_num}/{page_count} 頁）</h1>"
                f"<p><a href='../../../index.html'>回總覽</a></p><nav class='nav'>{nav}</nav>"
                f"<main class='grid'>{''.join(cards)}</main><nav class='nav'>{nav}</nav></html>",
                encoding="utf-8",
            )


def main() -> int:
    if OUTPUT_ROOT.exists():
        allowed = {"rectified", "gallery", "contact_sheets", "index.html", "manifest.csv", "summary.json"}
        if any(path.name not in allowed for path in OUTPUT_ROOT.iterdir()):
            raise SystemExit(f"refusing to overwrite unexpected files in: {OUTPUT_ROOT}")
        for path in OUTPUT_ROOT.rglob("*"):
            if path.is_file():
                allowed_suffixes = {".png"} if "rectified" in path.parts else {".html"} if "gallery" in path.parts or path.name == "index.html" else {".jpg"} if "contact_sheets" in path.parts else {".csv"} if path.name == "manifest.csv" else {".json"}
                if path.suffix.lower() not in allowed_suffixes:
                    raise SystemExit(f"refusing to overwrite unexpected output file: {path}")
    with INPUT_CSV.open(newline="", encoding="utf-8-sig") as stream:
        input_rows = list(csv.DictReader(stream))
    if len(input_rows) != 55810:
        raise ValueError(f"expected 55810 annotated panel crops, got {len(input_rows)}")

    dimensions = {}
    for modality in MODALITIES:
        sample = next(row for row in input_rows if row["modality"] == modality)
        image = cv2.imread(str(PROJECT / sample["source_path"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(PROJECT / sample["source_path"])
        dimensions[modality] = (image.shape[1], image.shape[0])

    frame_local: dict[tuple[str, str], list[tuple[float, float, float, float]]] = defaultdict(list)
    global_edges: dict[str, list[tuple[float, float]]] = defaultdict(list)
    points_by_row = []
    for row in input_rows:
        points = np.asarray(json.loads(row["polygon_json"]), dtype=np.float32)
        width, height = dimensions[row["modality"]]
        points = _ordered(points)
        info = _border_edges(points, width, height)
        points_by_row.append(points)
        if len(points) == 4 and not info:
            for i, first in enumerate(points):
                second = points[(i + 1) % 4]
                angle, length = _edge_angle_length(first, second)
                midpoint = (first + second) * 0.5
                frame_local[(row["modality"], row["frame_id"])].append((angle, length, float(midpoint[0]), float(midpoint[1])))
                global_edges[row["modality"]].append((angle, length))

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    output_rows = []
    counters = Counter()
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    frame_rows: dict[tuple[str, str], list[tuple[dict, np.ndarray]]] = defaultdict(list)
    for row, points in zip(input_rows, points_by_row, strict=True):
        frame_rows[(row["modality"], row["frame_id"])].append((row, points))

    def process_frame(key: tuple[str, str], items: list[tuple[dict, np.ndarray]]) -> tuple[list[dict], Counter]:
        modality, frame_id = key
        first_row = items[0][0]
        width, height = dimensions[modality]
        pending = []
        rebuild_ids = set()
        for row, points in items:
            rel = Path("rectified") / modality / row["fold"] / f"{frame_id}_panel_{int(row['panel_id']):03d}.png"
            if _recover_clipped_polygon(points, width, height) is not None:
                rebuild_ids.add(row["panel_id"])
            if _png_dimensions(OUTPUT_ROOT / rel) is None or row["panel_id"] in rebuild_ids:
                pending.append((row, points))
        image = None
        lines = None
        if pending:
            image = cv2.imread(str(PROJECT / first_row["source_path"]), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(PROJECT / first_row["source_path"])
            height, width = image.shape[:2]
            lines = _hough_lines(image)
        results = []
        local_counts = Counter()
        for row, points in items:
            rect_rel = Path("rectified") / modality / row["fold"] / f"{frame_id}_panel_{int(row['panel_id']):03d}.png"
            rect_path = OUTPUT_ROOT / rect_rel
            rect_path.parent.mkdir(parents=True, exist_ok=True)
            existing_size = _png_dimensions(rect_path)
            try:
                quad, method, clipped = _prepare_quad(points, width, height, frame_local[key], global_edges[modality])
            except Exception as exc:
                raise RuntimeError(f"cannot prepare panel {modality}/{frame_id}/M{row['panel_id']}: {points.tolist()}") from exc
            if existing_size is not None and method != "clipped_polygon_line_intersection":
                out_w, out_h = existing_size
                blank_fraction = _blank_fraction(rect_path) if clipped else 0.0
            else:
                if image is None or lines is None:
                    image = cv2.imread(str(PROJECT / row["source_path"]), cv2.IMREAD_COLOR)
                    if image is None:
                        raise FileNotFoundError(PROJECT / row["source_path"])
                    height, width = image.shape[:2]
                    lines = _hough_lines(image)
                quad, _ = _refine_edges(quad, lines, width, height)
                rectified, out_w, out_h, ratio, blank_fraction = _rectify(image, quad)
                if not cv2.imwrite(str(rect_path), rectified, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                    raise OSError(f"could not write rectified panel: {rect_path}")
            ratio = out_w / out_h
            local_counts[method] += 1
            if blank_fraction > 0.001:
                local_counts["with_transparent_blank"] += 1
            results.append(
                {
                    **row,
                    "rectified_path": rect_rel.as_posix(),
                    "rectified_width": out_w,
                    "rectified_height": out_h,
                    "rectified_ratio": ratio,
                    "blank_fraction": blank_fraction,
                    "rectification_method": method,
                    "clipped_sides": clipped,
                }
            )
        return results, local_counts

    cv2.setNumThreads(1)
    frame_items = list(frame_rows.items())
    completed_frames = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(process_frame, key, items) for key, items in frame_items]
        for future in as_completed(futures):
            results, local_counts = future.result()
            output_rows.extend(results)
            counters.update(local_counts)
            for result in results:
                grouped[(result["modality"], result["fold"])].append(result)
            completed_frames += 1
            if completed_frames % 50 == 0 or completed_frames == len(frame_items):
                print(f"透視矯正影格 {completed_frames:,}/{len(frame_items):,} · 面板 {len(output_rows):,}/{len(input_rows):,}", flush=True)

    output_rows.sort(key=lambda row: (row["modality"], row["frame_id"], int(row["panel_id"])))
    for group in grouped.values():
        group.sort(key=lambda row: (row["frame_id"], int(row["panel_id"])))

    csv_path = OUTPUT_ROOT / "manifest.csv"
    fields = list(output_rows[0])
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    for modality in MODALITIES:
        for fold in FOLDS:
            group = grouped[(modality, fold)]
            indices = np.linspace(0, len(group) - 1, min(24, len(group)), dtype=int)
            _write_pair_sheet(
                [group[int(i)] for i in indices],
                OUTPUT_ROOT / "contact_sheets" / f"{modality}_{fold}.jpg",
            )

    frame_counts = {
        f"{mod}/{fold}": len({row["frame_id"] for row in input_rows if row["modality"] == mod and row["fold"] == fold})
        for mod in MODALITIES
        for fold in FOLDS
    }
    _write_gallery(output_rows, frame_counts)
    summary = {
        "title": "太陽能模組透視矯正與缺失區域留白",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input_panels": len(input_rows),
        "method": "perspective transform from annotated straight panel edges; nearby Hough lines refine visible borders; clipped side lengths estimated from nearby complete panels, with transparent pixels outside source frame",
        "aspect_ratio": "output width and height use mean lengths of opposite rectified edges; no fixed panel ratio is imposed",
        "blank_area": "transparent alpha where the reconstructed panel quadrilateral maps outside the original frame",
        "counts": dict(counters),
        "csv_manifest": "manifest.csv",
        "html_gallery": "index.html",
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(output_rows) == len(input_rows) and (OUTPUT_ROOT / "index.html").is_file()
    assert all(row["rectified_width"] > 1 and row["rectified_height"] > 1 for row in output_rows)
    print(f"完成：{len(output_rows):,} 個透視矯正面板")
    print(f"圖庫：{OUTPUT_ROOT / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
