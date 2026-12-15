from __future__ import annotations

import csv
import html
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from solar_workflow.build_cell_box_gallery import REVIEW_STYLES, _detect_cells
from solar_workflow.rectify_panel_gallery import (
    _border_edges, _edge_angle_length, _hough_lines, _ordered, _prepare_quad, _rectify, _refine_edges,
)

PIPELINE = PROJECT / "visualizations/panel_pipeline"
PANEL_CSV = PIPELINE / "step_01_crops/annotation_rectangles/manifest.csv"
RECTIFIED_ROOT = PIPELINE / "step_01_crops/annotation_rectangles/perspective_rectified"
GRID_ROOT = PIPELINE / "step_02_cell_boxes_dot_volume_phase_rigid_shift"
GRID_CSV = GRID_ROOT / "manifest.csv"
FOLD_CSV = PROJECT / "splits/group_folds.csv"
TRAIN_ROOT = PROJECT / "data/raw/9_16_train_set/train"
FINAL_OUTPUT = PIPELINE / "step_03a_tiered_routing_and_defect_audit"
OUTPUT = FINAL_OUTPUT.with_name(FINAL_OUTPUT.name + ".building")
MODALITIES = ("EO", "IR")
FOLDS = ("F0", "F1", "F2")
TIERS = ("Tier A", "Tier B", "Tier C")
DEFECT_LABELS = {"EO": "crack", "IR": "hotspot"}
TIER_A_CONFIDENCE = 0.16  # Step 02's periodicity acceptance floor.
MIN_VIRTUAL_SIDE = 96
VIRTUAL_PATCH_EDGE = 48
VIRTUAL_OVERLAP = 0.18
PAGE_SIZE = 96
DEFECT_PAGE_SIZE = 24
CONTACT_SIZE = 24


def classify_tier(row: dict) -> str:
    """Route by Step 02's accepted physical grid, then panel dimensions."""
    if (
        row.get("status") == "candidate_boxes"
        and row.get("grid_geometry") == "straight_periodic"
        and int(float(row.get("box_count", 0) or 0)) > 0
        and float(row.get("confidence_x", 0) or 0) >= TIER_A_CONFIDENCE
        and float(row.get("confidence_y", 0) or 0) >= TIER_A_CONFIDENCE
        and 3 <= int(float(row.get("rows", 0) or 0)) <= 24
        and 3 <= int(float(row.get("columns", 0) or 0)) <= 24
    ):
        return "Tier A"
    if min(int(float(row["width"])), int(float(row["height"]))) >= MIN_VIRTUAL_SIDE:
        return "Tier B"
    return "Tier C"


def virtual_grid_shape(width: int, height: int) -> tuple[int, int]:
    """Return rows, columns with a roughly 48 px core patch edge (3..10 each)."""
    return (
        max(3, min(10, int(round(height / VIRTUAL_PATCH_EDGE)))),
        max(3, min(10, int(round(width / VIRTUAL_PATCH_EDGE)))),
    )


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _key(row: dict) -> tuple[str, str, int]:
    return row["modality"], row["frame_id"], int(row["panel_id"])


def _points(value: str | list) -> np.ndarray:
    parsed = json.loads(value) if isinstance(value, str) else value
    points = np.asarray(parsed, dtype=np.float32).reshape(-1, 2)
    if len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("polygon must contain at least 3 finite points")
    return points


def _bounds(points: np.ndarray) -> tuple[float, float, float, float]:
    return float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())


def _url(page: Path, target: Path, fragment: str = "") -> str:
    relative = Path(os.path.relpath(target, page.parent)).as_posix()
    encoded = quote(relative, safe="/._-~")
    return html.escape(encoded + (f"#{quote(fragment, safe='-_')}" if fragment else ""), quote=True)


def _overlay_svg(row: dict) -> str:
    width, height = int(row["width"]), int(row["height"])
    if row["tier"] == "Tier A":
        xs, ys = json.loads(row["x_lines_json"] or "[]"), json.loads(row["y_lines_json"] or "[]")
        x_path = " ".join(f"M{x} 0V{height}" for x in xs)
        y_path = " ".join(f"M0 {y}H{width}" for y in ys)
        shapes = f'<path d="{x_path} {y_path}" fill="none" stroke="#16a34a" stroke-width="1.6" vector-effect="non-scaling-stroke"/>'
        title = "Step02 實體格線候選"
    elif row["tier"] == "Tier B":
        rows, columns = virtual_grid_shape(width, height)
        x_path = " ".join(f"M{width * col / columns:.2f} 0V{height}" for col in range(columns + 1))
        y_path = " ".join(f"M0 {height * r / rows:.2f}H{width}" for r in range(rows + 1))
        shapes = f'<path d="{x_path} {y_path}" fill="none" stroke="#0891b2" stroke-width="1.6" stroke-dasharray="6 4" vector-effect="non-scaling-stroke"/>'
        title = f"虛擬網格預覽 {rows}×{columns}，裁切時總重疊 {int(VIRTUAL_OVERLAP * 100)}%"
    else:
        shapes = f'<rect x="1" y="1" width="{max(0, width - 2)}" height="{max(0, height - 2)}" fill="none" stroke="#ea580c" stroke-width="2" vector-effect="non-scaling-stroke"/>'
        title = "Tier C：整塊面板"
    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title, quote=True)}" preserveAspectRatio="none"><title>{html.escape(title)}</title>{shapes}</svg>'


def _flatten_panel(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        return np.clip(image[:, :, :3].astype(np.float32) * alpha + 248.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
    return image[:, :, :3].copy()


def _dashed_line(image: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int]) -> None:
    x1, y1 = p1
    x2, y2 = p2
    length = max(1, int(math.hypot(x2 - x1, y2 - y1)))
    for start in range(0, length, 12):
        end = min(length, start + 7)
        a = (int(x1 + (x2 - x1) * start / length), int(y1 + (y2 - y1) * start / length))
        b = (int(x1 + (x2 - x1) * end / length), int(y1 + (y2 - y1) * end / length))
        cv2.line(image, a, b, color, 1, cv2.LINE_AA)


def _draw_overlay(image: np.ndarray, row: dict) -> np.ndarray:
    out = _flatten_panel(image)
    width, height = int(row["width"]), int(row["height"])
    if row["tier"] == "Tier A":
        for x in json.loads(row["x_lines_json"] or "[]"):
            cv2.line(out, (int(x), 0), (int(x), height - 1), (40, 220, 80), 1, cv2.LINE_AA)
        for y in json.loads(row["y_lines_json"] or "[]"):
            cv2.line(out, (0, int(y)), (width - 1, int(y)), (40, 220, 80), 1, cv2.LINE_AA)
    elif row["tier"] == "Tier B":
        rows, columns = virtual_grid_shape(width, height)
        for col in range(columns + 1):
            x = round(width * col / columns)
            _dashed_line(out, (x, 0), (x, height - 1), (255, 220, 0))
        for r in range(rows + 1):
            y = round(height * r / rows)
            _dashed_line(out, (0, y), (width - 1, y), (255, 220, 0))
    else:
        cv2.rectangle(out, (1, 1), (width - 2, height - 2), (0, 120, 255), 2, cv2.LINE_AA)
    return out


def _write_local_annotation(row: dict, output_path: Path) -> None:
    raw = cv2.imread(str(PROJECT / row["original_path"]), cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(PROJECT / row["original_path"])
    panel = _points(row["polygon_json"])
    x0f, y0f, x1f, y1f = _bounds(panel)
    pad_x, pad_y = max(8, (x1f - x0f) * 0.12), max(8, (y1f - y0f) * 0.12)
    x0, y0 = max(0, int(math.floor(x0f - pad_x))), max(0, int(math.floor(y0f - pad_y)))
    x1, y1 = min(raw.shape[1], int(math.ceil(x1f + pad_x))), min(raw.shape[0], int(math.ceil(y1f + pad_y)))
    crop = raw[y0:y1, x0:x1].copy()
    offset = np.array([x0, y0], np.float32)
    for item in row["defects"]:
        local = np.round(np.asarray(item["points"], np.float32) - offset).astype(np.int32)
        tint = crop.copy()
        cv2.fillPoly(tint, [local], (0, 60, 255))
        crop = cv2.addWeighted(tint, 0.16, crop, 0.84, 0)
        cv2.polylines(crop, [local], True, (0, 55, 255), 2, cv2.LINE_AA)
    local_panel = np.round(panel - offset).astype(np.int32)
    cv2.polylines(crop, [local_panel], True, (255, 220, 0), 2, cv2.LINE_AA)
    caption = f"{row['modality']} {row['frame_id']} {row['panel_token']} | {row['defect_label']}"
    cv2.rectangle(crop, (0, 0), (min(crop.shape[1] - 1, 460), 26), (20, 30, 45), -1)
    cv2.putText(crop, caption, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise OSError(f"could not write {output_path}")


def _fit_tile(image: np.ndarray, width: int, height: int) -> np.ndarray:
    out = np.full((height, width, 3), 248, dtype=np.uint8)
    scale = min((width - 10) / image.shape[1], (height - 30) / image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    x, y = (width - resized.shape[1]) // 2, (height - 30 - resized.shape[0]) // 2
    out[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return out


def _write_sheet(rows: list[dict], output_path: Path, columns: int = 4, tile_w: int = 240, tile_h: int = 220) -> None:
    if not rows:
        return
    count = min(CONTACT_SIZE, len(rows))
    chosen = [rows[i] for i in np.linspace(0, len(rows) - 1, count, dtype=int)]
    canvas = np.full((math.ceil(count / columns) * tile_h, columns * tile_w, 3), 248, dtype=np.uint8)
    for i, row in enumerate(chosen):
        image = cv2.imread(str(row.get("_image_path", PROJECT / row["rectified_path"])), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(PROJECT / row["rectified_path"])
        tile = _fit_tile(_draw_overlay(image, row), tile_w, tile_h)
        cv2.putText(tile, f"{row['modality']}/{row['fold']} {row['frame_id']} {row['panel_token']} {row['tier']}", (5, tile_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (25, 35, 50), 1, cv2.LINE_AA)
        x, y = (i % columns) * tile_w, (i // columns) * tile_h
        canvas[y : y + tile_h, x : x + tile_w] = tile
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"could not write {output_path}")


def _pagination(current: int, total: int, page_name: str) -> str:
    links = []
    if current > 1:
        links.append(f'<a href="{page_name.format(current - 1)}" rel="prev">上一頁</a>')
    visible = sorted({1, total, *range(max(1, current - 1), min(total, current + 1) + 1)})
    previous = 0
    for number in visible:
        if previous and number - previous > 1:
            links.append('<span class="page-gap">…</span>')
        if number == current:
            links.append(f'<span class="page-current" aria-current="page">{number}</span>')
        else:
            links.append(f'<a href="{page_name.format(number)}">{number}</a>')
        previous = number
    if current < total:
        links.append(f'<a href="{page_name.format(current + 1)}" rel="next">下一頁</a>')
    return f'<nav class="pagination" aria-label="圖庫分頁">{"".join(links)}</nav>'


def _write_panel_page(rows: list[dict], page_path: Path, page_num: int, page_count: int, group_title: str) -> None:
    cards = []
    for row in rows:
        img = _url(page_path, PROJECT / row["rectified_path"])
        raw = _url(page_path, PROJECT / row["original_path"])
        marked = _url(page_path, PROJECT / row["annotated_original_path"])
        annotation = _url(page_path, PROJECT / row["annotation_json_path"])
        crop_path = row["perspective_crop_path"] or row["local_annotation_crop_path"]
        crop = _url(page_path, PROJECT / crop_path)
        crop_label = "看校正前面板裁切" if row["perspective_crop_path"] else "看原圖局部標註"
        defect_link = ""
        if row["defect_gallery_page"]:
            target, _, fragment = row["defect_gallery_page"].partition("#")
            defect_link = f'<a class="action-link" href="{_url(page_path, OUTPUT / target, fragment)}">看缺陷配對卡</a>'
        grid_note = f"{row['grid_rows']} 列 × {row['grid_cols']} 欄" if row["tier"] != "Tier C" else "整塊辨識"
        defect_badge = f'<span class="tag">GT：{html.escape(row["defect_label"])}</span>' if row["defect_label"] else ""
        cards.append(
            f'<article class="panel-card" id="{row["panel_anchor"]}"><div class="card-head"><div><p class="eyebrow">{row["modality"]} · {row["fold"]} · {row["group"]}</p>'
            f'<h2>{row["frame_id"]} · {row["panel_token"]}</h2></div><span class="status status-candidate">{row["tier"]}</span></div>'
            f'<div class="panel-visual" style="aspect-ratio:{row["width"]}/{row["height"]}"><a href="{img}" aria-label="開啟透視校正面板原圖">'
            f'<img loading="lazy" decoding="async" src="{img}" alt="{row["modality"]} {row["frame_id"]} {row["panel_token"]} 透視校正面板"></a>{_overlay_svg(row)}</div>'
            f'<div class="card-content"><p class="primary-metric">{html.escape(grid_note)} · {row["width"]}×{row["height"]} px · 短邊 {row["short_side"]} px</p>'
            f'{defect_badge}<dl class="meta-grid"><dt>分流依據</dt><dd>{html.escape(row["tier_reason"])}</dd><dt>Step02 信心度 X/Y</dt><dd>{row["confidence_x"]:.3f} / {row["confidence_y"]:.3f}</dd></dl>'
            f'<div class="card-actions"><a class="action-link" href="{raw}">看原圖</a><a class="action-link" href="{marked}">看人工標註原圖</a><a class="action-link" href="{crop}">{crop_label}</a>'
            f'<a class="action-link" href="{annotation}">LabelMe JSON</a>{defect_link}</div></div></article>'
        )
    page_path.parent.mkdir(parents=True, exist_ok=True)
    back = _url(page_path, OUTPUT / "index.html")
    nav = _pagination(page_num, page_count, "page_{:03d}.html")
    body = (
        "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(group_title)} · 第 {page_num} 頁</title>{REVIEW_STYLES}<style>"
        ".panel-visual{position:relative;width:calc(100% - 24px);margin:0 12px;overflow:hidden;border:1px solid #cbd5e1;border-radius:10px;background-color:#f8fafc;background-image:linear-gradient(45deg,#e8edf3 25%,transparent 25%),linear-gradient(-45deg,#e8edf3 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#e8edf3 75%),linear-gradient(-45deg,transparent 75%,#e8edf3 75%);background-size:16px 16px}.panel-visual img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}.panel-visual svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.tag{margin:0 4px 8px 0}</style></head><body><main class='shell'>"
        f"<header class='page-heading'><div><p class='eyebrow'>AI CUP 2026 · STEP 03-A</p><h1>{html.escape(group_title)}</h1><p>第 {page_num} / {page_count} 頁 · 本頁 {len(rows)} 片</p></div><a class='breadcrumb' href='{back}'>回分流總覽</a></header>"
        f"<aside class='legend'><span><i class='legend-mark' style='border-color:#16a34a'></i>Tier A 綠線：Step02 實體格線</span><span style='color:#0891b2'>Tier B 青色虛線：虛擬網格（預覽；後續裁切採 18% 重疊）</span><span style='color:#c2410c'>Tier C 橘框：整塊保留</span></aside>"
        f"{nav}<section class='card-grid' aria-label='面板分流檢視'>{''.join(cards)}</section>{nav}</main></body></html>"
    )
    page_path.write_text(body, encoding="utf-8")


def _write_defect_page(rows: list[dict], page_path: Path, page_num: int, page_count: int, group_title: str) -> None:
    cards = []
    for row in rows:
        raw_crop = _url(page_path, PROJECT / row["local_annotation_crop_path"])
        rectified = _url(page_path, PROJECT / row["rectified_path"])
        raw = _url(page_path, PROJECT / row["original_path"])
        marked = _url(page_path, PROJECT / row["annotated_original_path"])
        annotation = _url(page_path, PROJECT / row["annotation_json_path"])
        panel_target, _, fragment = row["panel_gallery_page"].partition("#")
        panel_link = _url(page_path, OUTPUT / panel_target, fragment)
        cards.append(
            f'<article class="panel-card" id="{row["defect_anchor"]}"><div class="card-head"><div><p class="eyebrow">{row["modality"]} · {row["fold"]} · {row["tier"]}</p>'
            f'<h2>{row["frame_id"]} · {row["panel_token"]}</h2></div><span class="tag">{html.escape(row["defect_label"])}</span></div>'
            f'<div class="tri-view"><figure><img loading="lazy" src="{raw_crop}" alt="原圖局部與人工標註"><figcaption>原圖局部標註：青色面板框、紅色缺陷區</figcaption></figure>'
            f'<figure><a href="{rectified}"><img loading="lazy" src="{rectified}" alt="透視校正完整面板"></a><figcaption>透視校正整塊面板</figcaption></figure>'
            f'<figure><div class="panel-visual" style="aspect-ratio:{row["width"]}/{row["height"]}"><a href="{rectified}"><img loading="lazy" src="{rectified}" alt="分流切法疊圖"></a>{_overlay_svg(row)}</div><figcaption>{html.escape(row["tier_reason"])} · {row["grid_rows"]}×{row["grid_cols"]} 預覽</figcaption></figure></div>'
            f'<div class="card-content"><dl class="meta-grid"><dt>標註配對覆蓋率</dt><dd>{row["match_fraction"]:.3f}</dd><dt>匹配異常標註數</dt><dd>{row["defect_shape_count"]}</dd><dt>實體格線</dt><dd>{row["physical_box_count"]} 框 · 信心度 {row["confidence_x"]:.3f}/{row["confidence_y"]:.3f}</dd></dl>'
            f'<div class="card-actions"><a class="action-link" href="{raw}">看原始影格</a><a class="action-link" href="{marked}">看人工標註整張原圖</a><a class="action-link" href="{annotation}">LabelMe JSON</a><a class="action-link" href="{panel_link}">在全量圖庫定位面板</a></div></div></article>'
        )
    page_path.parent.mkdir(parents=True, exist_ok=True)
    nav = _pagination(page_num, page_count, "page_{:03d}.html")
    back = _url(page_path, OUTPUT / "defects/index.html")
    body = (
        "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(group_title)} · 第 {page_num} 頁</title>{REVIEW_STYLES}<style>"
        ".tri-view{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;padding:0 12px}.tri-view figure{margin:0;min-width:0}.tri-view img{display:block;width:100%;height:clamp(220px,26vw,360px);object-fit:contain;border:1px solid #d5dce5;border-radius:8px;background:#f8fafc}.tri-view .panel-visual{position:relative;width:100%;margin:0;overflow:hidden}.tri-view .panel-visual img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}.tri-view figcaption{padding:5px 2px;color:#526174;font-size:.82rem}.panel-visual svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}@media(max-width:900px){.tri-view{grid-template-columns:1fr}.tri-view img{height:320px}}</style></head><body><main class='shell'>"
        f"<header class='page-heading'><div><p class='eyebrow'>AI CUP 2026 · 真實缺陷 Ground Truth</p><h1>{html.escape(group_title)}</h1><p>第 {page_num} / {page_count} 頁 · 本頁 {len(rows)} 片</p></div><a class='breadcrumb' href='{back}'>回缺陷分布</a></header>"
        f"<aside class='notice'>只用該模態自己的 LabelMe 面板與缺陷多邊形配對；本階段只預覽分流框線，尚未實際切出 cell／patch。</aside>{nav}"
        f"<section class='card-grid' aria-label='缺陷面板三圖對照'>{''.join(cards)}</section>{nav}</main></body></html>"
    )
    page_path.write_text(body, encoding="utf-8")


def _write_unmatched_page(rows: list[dict], page_path: Path, page_num: int, page_count: int) -> None:
    cards = []
    for row in rows:
        marked = _url(page_path, PROJECT / row["annotated_original_path"])
        raw = _url(page_path, PROJECT / row["original_path"])
        annotation = _url(page_path, PROJECT / row["annotation_json_path"])
        cards.append(
            f'<article class="panel-card"><div class="card-head"><div><p class="eyebrow">{row["modality"]} · {row["frame_id"]}</p><h2>{html.escape(row["label"])} · Shape {row["shape_index"]}</h2></div><span class="status status-missing">未配對</span></div>'
            f'<a class="preview" href="{marked}"><img loading="lazy" src="{marked}" alt="未配對標註影格"></a><div class="card-content"><p>最佳面板覆蓋率：{row["best_fraction"]:.3f}</p>'
            f'<div class="card-actions"><a class="action-link" href="{raw}">原圖</a><a class="action-link" href="{annotation}">LabelMe JSON</a></div></div></article>'
        )
    page_path.parent.mkdir(parents=True, exist_ok=True)
    nav = _pagination(page_num, page_count, "page_{:03d}.html")
    body = (
        "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        + REVIEW_STYLES
        + f"</head><body><main class='shell'><header class='page-heading'><div><p class='eyebrow'>標註配對診斷</p><h1>尚未配對的缺陷標註</h1><p>第 {page_num} / {page_count} 頁</p></div><a class='breadcrumb' href='../index.html'>回 Step 03-A</a></header>{nav}<section class='card-grid'>{''.join(cards)}</section>{nav}</main></body></html>"
    )
    page_path.write_text(body, encoding="utf-8")


def _write_parent_index_link() -> None:
    index = PIPELINE / "step_01_crops/index.html"
    text = index.read_text(encoding="utf-8")
    start, end = "<!-- STEP03A_LINK_START -->", "<!-- STEP03A_LINK_END -->"
    section = (
        f"{start}<section class='notice' style='margin:20px auto;max-width:1200px'><strong>Step 03-A 已完成：全量面板分流與缺陷稽核</strong><br>"
        "<a href='../step_03a_tiered_routing_and_defect_audit/index.html'>開啟 Tier A/B/C 圖庫、缺陷三圖對照與統計</a></section>"
        f"{end}"
    )
    if start in text and end in text:
        before, remainder = text.split(start, 1)
        _, after = remainder.split(end, 1)
        text = before + section + after
    else:
        marker = "</main>" if "</main>" in text else "</body>"
        if marker not in text:
            raise ValueError(f"cannot find insertion point in {index}")
        text = text.replace(marker, section + marker, 1)
    index.write_text(text, encoding="utf-8")


def main() -> int:
    if FINAL_OUTPUT.exists():
        raise SystemExit(f"refusing to overwrite existing output folder: {FINAL_OUTPUT}")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty build folder: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    print("讀取全量面板、Step02 格線與 Fold 清單…", flush=True)

    panel_rows = _read_csv(PANEL_CSV)
    grid_rows = _read_csv(GRID_CSV)
    fold_rows = _read_csv(FOLD_CSV)
    folds = {r["frame_id"]: (r["group"], r["fold"]) for r in fold_rows}
    group_folds: dict[str, set[str]] = defaultdict(set)
    for row in fold_rows:
        group_folds[row["group"]].add(row["fold"])
    if len(folds) != len(fold_rows) or any(len(values) != 1 for values in group_folds.values()):
        raise ValueError("group_folds.csv contains duplicate frames or a group crossing folds")
    if any(row["fold"] not in FOLDS for row in fold_rows):
        raise ValueError("group_folds.csv contains an unknown fold")
    image_index = {
        (r["modality"], r["frame_id"]): r
        for r in _read_csv(PROJECT / "outputs/visualizations/manual_annotations/labels.csv")
    }
    if len(panel_rows) != 55810 or len(grid_rows) != 55810:
        raise ValueError(f"expected 55,810 normal-panel/grid rows; got {len(panel_rows)} / {len(grid_rows)}")
    grids = {_key(row): row for row in grid_rows}
    if len(grids) != len(grid_rows):
        raise ValueError("duplicate modality/frame/panel keys in Step02 manifest")

    # Batch-check each rectified directory once; per-panel stat calls are slow on /mnt/d.
    expected_rectified: dict[Path, set[str]] = defaultdict(set)
    for row in grid_rows:
        expected_rectified[(RECTIFIED_ROOT / row["rectified_path"]).parent].add(Path(row["rectified_path"]).name)
    rectified_file_count, missing_rectified = 0, []
    for directory, expected_names in expected_rectified.items():
        try:
            existing_names = {entry.name for entry in os.scandir(directory) if entry.is_file()}
        except FileNotFoundError:
            existing_names = set()
        rectified_file_count += len(expected_names & existing_names)
        missing_rectified.extend(str(directory / name) for name in sorted(expected_names - existing_names))
    if missing_rectified:
        raise FileNotFoundError(f"{len(missing_rectified)} rectified normal-panel files are missing: {missing_rectified[:3]}")
    print(f"確認正常模組透視圖 {rectified_file_count:,}/{len(grid_rows):,} 張；檢查標註與資料切分…", flush=True)

    normal_records, verified_frames = [], set()
    frame_local: dict[tuple[str, str], list[tuple[float, float, float, float]]] = defaultdict(list)
    global_edges: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for panel in panel_rows:
        key = _key(panel)
        grid = grids.get(key)
        if grid is None:
            raise ValueError(f"Step02 panel missing for {key}")
        group, fold = folds[panel["frame_id"]]
        if panel["group"] != group or panel["fold"] != fold or grid["fold"] != fold:
            raise ValueError(f"fold/group mismatch for {key}")
        frame_key = (panel["modality"], panel["frame_id"])
        if frame_key not in verified_frames:
            for rel in (
                panel["source_path"],
                f"data/raw/9_16_train_set/train/{panel['modality']}/label/{panel['frame_id']}.json",
                f"outputs/visualizations/manual_annotations/{panel['modality']}/{panel['frame_id']}_annotated.jpg",
            ):
                if not (PROJECT / rel).is_file():
                    raise FileNotFoundError(f"required source file missing for {frame_key}: {rel}")
            verified_frames.add(frame_key)

        points = _ordered(_points(panel["polygon_json"]))
        dims = image_index[frame_key]
        image_width, image_height = int(dims["width"]), int(dims["height"])
        if len(points) == 4 and not _border_edges(points, image_width, image_height):
            for i, first in enumerate(points):
                second = points[(i + 1) % 4]
                angle, length = _edge_angle_length(first, second)
                midpoint = (first + second) * 0.5
                frame_local[frame_key].append((angle, length, float(midpoint[0]), float(midpoint[1])))
                global_edges[panel["modality"]].append((angle, length))

        rectified = RECTIFIED_ROOT / grid["rectified_path"]
        width, height = int(float(grid["width"])), int(float(grid["height"]))
        tier = classify_tier({**grid, "width": str(width), "height": str(height)})
        rows_count, columns_count = int(grid["rows"] or 0), int(grid["columns"] or 0)
        if tier == "Tier B":
            rows_count, columns_count = virtual_grid_shape(width, height)
            reason = f"無合格 Step02 實體格線；短邊 {min(width, height)}px ≥ {MIN_VIRTUAL_SIDE}px，預覽虛擬 {rows_count}×{columns_count}"
        elif tier == "Tier C":
            reason = f"無合格 Step02 實體格線；短邊 {min(width, height)}px < {MIN_VIRTUAL_SIDE}px，保留整塊"
        else:
            reason = f"Step02 candidate_boxes + straight_periodic；X/Y 信心度 ≥ {TIER_A_CONFIDENCE:.2f}"
        token = f"M{int(panel['panel_id']):03d}"
        normal_records.append({
            **panel, "panel_kind": "normal", "panel_token": token, "panel_id": int(panel["panel_id"]),
            "modality": panel["modality"], "fold": fold, "group": group, "frame_id": panel["frame_id"],
            "tier": tier, "tier_reason": reason, "width": width, "height": height, "short_side": min(width, height),
            "grid_rows": rows_count, "grid_cols": columns_count, "physical_box_count": int(grid["box_count"] or 0),
            "confidence_x": float(grid["confidence_x"] or 0), "confidence_y": float(grid["confidence_y"] or 0),
            "grid_source": "step02_manifest", "x_lines_json": grid["x_lines_json"], "y_lines_json": grid["y_lines_json"],
            "rectified_path": str(rectified.relative_to(PROJECT)).replace("\\", "/"), "_image_path": rectified,
            "original_path": panel["source_path"],
            "annotated_original_path": f"outputs/visualizations/manual_annotations/{panel['modality']}/{panel['frame_id']}_annotated.jpg",
            "annotation_json_path": f"data/raw/9_16_train_set/train/{panel['modality']}/label/{panel['frame_id']}.json",
            "perspective_crop_path": f"visualizations/panel_pipeline/step_01_crops/annotation_rectangles/{panel['crop_path']}",
            "polygon_json": panel["polygon_json"], "defects": [], "defect_label": "", "defect_shape_count": 0,
            "defect_shape_indices": "", "match_fraction": 0.0, "local_annotation_crop_path": "",
            "panel_anchor": f"panel-{panel['modality']}-{panel['frame_id']}-{token}",
            "defect_anchor": "", "panel_gallery_page": "", "defect_gallery_page": "",
        })
    print(f"正常模組準備完成：{len(normal_records):,} 片；開始逐模態校正缺陷模組…", flush=True)

    defect_records, annotation_matches, unmatched = [], [], []
    defect_ordinals = Counter()
    current_frame_key, raw_image, hough_lines = None, None, None
    normal_count_by_modality = Counter()
    for modality in MODALITIES:
        for path in sorted((TRAIN_ROOT / modality / "label").glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            frame_id, frame_key = path.stem, (modality, path.stem)
            if frame_id not in folds or frame_key not in image_index:
                raise ValueError(f"label frame missing from fold/image manifests: {frame_key}")
            image_width, image_height = int(data["imageWidth"]), int(data["imageHeight"])
            if frame_key not in verified_frames:
                for rel in (
                    f"data/raw/9_16_train_set/train/{modality}/image/{frame_id}.jpg",
                    f"data/raw/9_16_train_set/train/{modality}/label/{frame_id}.json",
                    f"outputs/visualizations/manual_annotations/{modality}/{frame_id}_annotated.jpg",
                ):
                    if not (PROJECT / rel).is_file():
                        raise FileNotFoundError(f"required source file missing for {frame_key}: {rel}")
                verified_frames.add(frame_key)
            for shape_index, shape in enumerate(data.get("shapes", [])):
                label = shape.get("label", "")
                if label == "solar_panel":
                    normal_count_by_modality[modality] += 1
                    continue
                if label != DEFECT_LABELS[modality]:
                    continue
                defect_ordinals[(modality, frame_id, label)] += 1
                ordinal = defect_ordinals[(modality, frame_id, label)]
                token = f"{'C' if label == 'crack' else 'H'}{ordinal:03d}"
                source_rel = f"data/raw/9_16_train_set/train/{modality}/image/{frame_id}.jpg"
                if frame_key != current_frame_key:
                    raw_image = cv2.imread(str(PROJECT / source_rel), cv2.IMREAD_COLOR)
                    if raw_image is None:
                        raise FileNotFoundError(PROJECT / source_rel)
                    hough_lines = _hough_lines(raw_image)
                    current_frame_key = frame_key
                if (raw_image.shape[1], raw_image.shape[0]) != (image_width, image_height):
                    raise ValueError(f"LabelMe dimensions do not match image for {frame_key}")
                annotation_points = _points(shape.get("points", []))
                quad, rectification_method, clipped = _prepare_quad(
                    annotation_points, image_width, image_height, frame_local[frame_key], global_edges[modality]
                )
                quad, edge_offsets = _refine_edges(quad, hough_lines, image_width, image_height)
                rectified_image, width, height, _, transparent_fraction = _rectify(raw_image, quad)
                rectified_rel = f"defect_panels/{modality}/{label}/{frame_id}_{token}.png"
                staged_image = OUTPUT / rectified_rel
                staged_image.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(staged_image), rectified_image, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                    raise OSError(f"cannot write defect rectification: {staged_image}")
                x_lines, y_lines, _, _, confidence_x, confidence_y = _detect_cells(rectified_image)
                box_count = max(0, len(x_lines) - 1) * max(0, len(y_lines) - 1)
                rows_count, columns_count = max(0, len(y_lines) - 1), max(0, len(x_lines) - 1)
                route = {
                    "status": "candidate_boxes" if box_count else "insufficient_grid_evidence",
                    "grid_geometry": "straight_periodic" if box_count else "",
                    "box_count": box_count, "confidence_x": confidence_x, "confidence_y": confidence_y,
                    "rows": rows_count, "columns": columns_count, "width": width, "height": height,
                }
                tier = classify_tier(route)
                if tier == "Tier B":
                    rows_count, columns_count = virtual_grid_shape(width, height)
                    reason = f"缺陷模組重跑 Step02 格線偵測未通過；短邊 {min(width, height)}px ≥ {MIN_VIRTUAL_SIDE}px，虛擬 {rows_count}×{columns_count}"
                elif tier == "Tier C":
                    reason = f"缺陷模組無合格實體格線；短邊 {min(width, height)}px < {MIN_VIRTUAL_SIDE}px，保留整塊"
                else:
                    reason = f"缺陷模組重跑 Step02 偵測通過；X/Y 信心度 ≥ {TIER_A_CONFIDENCE:.2f}"
                polygon_json = json.dumps(annotation_points.tolist(), separators=(",", ":"))
                project_rectified = f"visualizations/panel_pipeline/{FINAL_OUTPUT.name}/{rectified_rel}"
                defect_records.append({
                    "modality": modality, "fold": folds[frame_id][1], "group": folds[frame_id][0],
                    "frame_id": frame_id, "panel_id": ordinal, "panel_kind": label, "panel_token": token,
                    "tier": tier, "tier_reason": reason, "width": width, "height": height, "short_side": min(width, height),
                    "grid_rows": rows_count, "grid_cols": columns_count, "physical_box_count": box_count,
                    "confidence_x": float(confidence_x), "confidence_y": float(confidence_y),
                    "grid_source": "step02_detector_reused_on_defect_polygon",
                    "x_lines_json": json.dumps(x_lines, separators=(",", ":")),
                    "y_lines_json": json.dumps(y_lines, separators=(",", ":")),
                    "rectified_path": project_rectified, "_image_path": staged_image,
                    "original_path": source_rel,
                    "annotated_original_path": f"outputs/visualizations/manual_annotations/{modality}/{frame_id}_annotated.jpg",
                    "annotation_json_path": f"data/raw/9_16_train_set/train/{modality}/label/{frame_id}.json",
                    "perspective_crop_path": "", "polygon_json": polygon_json,
                    "defects": [{"label": label, "shape_index": shape_index, "points": annotation_points.tolist(), "fraction": 1.0}],
                    "defect_label": label, "defect_shape_count": 1, "defect_shape_indices": str(shape_index),
                    "match_fraction": 1.0, "local_annotation_crop_path": "",
                    "rectification_method": rectification_method, "clipped_sides": clipped,
                    "edge_offsets": edge_offsets, "transparent_fraction": transparent_fraction,
                    "panel_anchor": f"panel-{modality}-{frame_id}-{token}",
                    "defect_anchor": f"defect-{modality}-{frame_id}-{token}",
                    "panel_gallery_page": "", "defect_gallery_page": "",
                })
                annotation_matches.append({
                    "modality": modality, "fold": folds[frame_id][1], "frame_id": frame_id,
                    "label": label, "shape_index": shape_index, "matched": True, "panel_id": token,
                    "mapping_method": "defect-class polygon is the full-module GT; rectified directly",
                    "best_fraction": 1.0, "rectification_method": rectification_method,
                    "rectified_path": project_rectified,
                    "annotation_json_path": f"data/raw/9_16_train_set/train/{modality}/label/{frame_id}.json",
                })
                if len(defect_records) % 100 == 0:
                    print(f"缺陷模組已校正 {len(defect_records):,} 片…", flush=True)
    if sum(normal_count_by_modality.values()) != len(normal_records):
        raise ValueError(f"solar_panel annotation count {sum(normal_count_by_modality.values())} != normal panels {len(normal_records)}")
    expected_annotations = json.loads((PROJECT / "outputs/visualizations/manual_annotations/summary.json").read_text(encoding="utf-8"))["annotations"]
    if sum(normal_count_by_modality.values()) != expected_annotations["solar_panel"]:
        raise ValueError(f"solar_panel annotation count differs from manual annotation summary: {sum(normal_count_by_modality.values())} vs {expected_annotations['solar_panel']}")
    defect_counts = Counter(row["defect_label"] for row in defect_records)
    for label in ("crack", "hotspot"):
        if defect_counts[label] != expected_annotations[label]:
            raise ValueError(f"{label} panel count {defect_counts[label]} != audited LabelMe summary {expected_annotations[label]}")

    records = normal_records + defect_records
    print(f"缺陷面板校正完成：{len(defect_records):,} 片；建立局部標註與分頁圖庫…", flush=True)
    for row in defect_records:
        local_path = OUTPUT / f"defect_local/{row['modality']}/{row['defect_label']}/{row['frame_id']}_{row['panel_token']}.jpg"
        row["local_annotation_crop_path"] = str(local_path.relative_to(PROJECT)).replace("\\", "/")
        _write_local_annotation(row, local_path)

    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in records:
        groups[(row["modality"], row["fold"], row["tier"])].append(row)
    for key, rows in groups.items():
        rows.sort(key=lambda r: (r["frame_id"], r["panel_kind"], int(r["panel_id"])))
        for index, row in enumerate(rows):
            page_num = index // PAGE_SIZE + 1
            row["panel_gallery_page"] = f"gallery/{key[0]}/{key[1]}/{key[2].replace(' ', '')}/page_{page_num:03d}.html#{row['panel_anchor']}"
    defect_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in defect_records:
        key = row["defect_label"], row["fold"], row["tier"]
        defect_groups[key].append(row)
    for key, rows in defect_groups.items():
        rows.sort(key=lambda r: (r["frame_id"], int(r["panel_id"])))
        for index, row in enumerate(rows):
            page_num = index // DEFECT_PAGE_SIZE + 1
            row["defect_gallery_page"] = f"defects/{key[0]}/{key[1]}/{key[2].replace(' ', '')}/page_{page_num:03d}.html#{row['defect_anchor']}"

    for key, rows in groups.items():
        page_count = math.ceil(len(rows) / PAGE_SIZE)
        print(f"圖庫 {key[0]}/{key[1]}/{key[2]}：{len(rows):,} 片、{page_count} 頁", flush=True)
        out_dir = OUTPUT / f"gallery/{key[0]}/{key[1]}/{key[2].replace(' ', '')}"
        for start in range(0, len(rows), PAGE_SIZE):
            page_num = start // PAGE_SIZE + 1
            _write_panel_page(rows[start : start + PAGE_SIZE], out_dir / f"page_{page_num:03d}.html", page_num, page_count, f"{key[0]} / {key[1]} / {key[2]}")
    for key, rows in defect_groups.items():
        page_count = math.ceil(len(rows) / DEFECT_PAGE_SIZE)
        out_dir = OUTPUT / f"defects/{key[0]}/{key[1]}/{key[2].replace(' ', '')}"
        for start in range(0, len(rows), DEFECT_PAGE_SIZE):
            page_num = start // DEFECT_PAGE_SIZE + 1
            _write_defect_page(rows[start : start + DEFECT_PAGE_SIZE], out_dir / f"page_{page_num:03d}.html", page_num, page_count, f"{key[0]} / {key[1]} / {key[2]}")
    for start in range(0, len(unmatched), DEFECT_PAGE_SIZE):
        page_num = start // DEFECT_PAGE_SIZE + 1
        _write_unmatched_page(unmatched[start : start + DEFECT_PAGE_SIZE], OUTPUT / f"unmatched/page_{page_num:03d}.html", page_num, math.ceil(len(unmatched) / DEFECT_PAGE_SIZE))

    panel_counts = Counter((r["modality"], r["fold"], r["tier"]) for r in records)
    tier_counts = Counter(r["tier"] for r in records)
    label_counts = defect_counts
    sheet_rows = []
    for (label, fold, tier), rows in sorted(defect_groups.items()):
        for start in range(0, len(rows), CONTACT_SIZE):
            page_num = start // CONTACT_SIZE + 1
            rel = f"contact_sheets/defects/{label}_{fold}_{tier.replace(' ', '')}_p{page_num:03d}.jpg"
            _write_sheet(rows[start : start + CONTACT_SIZE], OUTPUT / rel)
            sheet_rows.append({"title": f"{label} · {fold} · {tier} · {page_num}", "count": min(CONTACT_SIZE, len(rows) - start), "path": rel})

    diagnostics = []
    for modality in MODALITIES:
        mod_rows = [r for r in records if r["modality"] == modality]
        for tier, criterion in (
            ("Tier A", lambda r: (r["confidence_x"] + r["confidence_y"]) / 2),
            ("Tier B", lambda r: r["short_side"]),
            ("Tier C", lambda r: -r["short_side"]),
        ):
            candidates = [r for r in mod_rows if r["tier"] == tier]
            if candidates:
                diagnostics.append(sorted(candidates, key=criterion)[0])
    if diagnostics:
        _write_sheet(diagnostics, OUTPUT / "diagnostics/routing_boundary_cases.jpg", columns=2, tile_w=420, tile_h=300)

    defect_index = OUTPUT / "defects/index.html"
    defect_sections = []
    for label in ("crack", "hotspot"):
        rows_for_label = [r for r in defect_records if r["defect_label"] == label]
        links = []
        for fold in FOLDS:
            for tier in TIERS:
                rows = [r for r in rows_for_label if r["fold"] == fold and r["tier"] == tier]
                if rows:
                    group_page = OUTPUT / f"defects/{label}/{fold}/{tier.replace(' ', '')}/page_001.html"
                    links.append(f'<a class="action-link" href="{_url(defect_index, group_page)}">{fold} · {tier} · {len(rows):,} 片</a>')
        defect_sections.append(f'<article class="group-card"><h2>{label} · {len(rows_for_label):,} 片</h2><div class="link-list">{"".join(links)}</div></article>')
    defect_index.write_text(
        "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>" + REVIEW_STYLES
        + f"</head><body><main class='shell'><header class='page-heading'><div><p class='eyebrow'>STEP 03-A · DEFECT AUDIT</p><h1>真實缺陷面板專屬圖庫</h1><p>每張卡片並列原圖局部標註、以缺陷多邊形校正的整片模組與分流疊圖。</p></div><a class='breadcrumb' href='../index.html'>回分流總覽</a></header><section class='group-grid'>{''.join(defect_sections)}</section></main></body></html>",
        encoding="utf-8",
    )

    manifest_fields = [
        "modality", "fold", "group", "frame_id", "panel_kind", "panel_token", "panel_id", "tier", "tier_reason", "width", "height", "short_side",
        "grid_rows", "grid_cols", "physical_box_count", "confidence_x", "confidence_y", "grid_source", "virtual_overlap",
        "defect_label", "defect_shape_count", "defect_shape_indices", "match_fraction", "rectification_method", "clipped_sides", "transparent_fraction",
        "polygon_json", "x_lines_json", "y_lines_json", "rectified_path", "perspective_crop_path", "original_path",
        "annotated_original_path", "annotation_json_path", "local_annotation_crop_path", "panel_gallery_page", "defect_gallery_page",
    ]
    manifest = OUTPUT / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_fields)
        writer.writeheader()
        for row in records:
            output_row = {field: row.get(field, "") for field in manifest_fields}
            output_row["virtual_overlap"] = VIRTUAL_OVERLAP if row["tier"] == "Tier B" else ""
            writer.writerow(output_row)
    with (OUTPUT / "annotation_matches.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["modality", "fold", "frame_id", "label", "shape_index", "matched", "panel_id", "mapping_method", "best_fraction", "rectification_method", "rectified_path", "annotation_json_path"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(annotation_matches)
    with (OUTPUT / "unmatched_annotations.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["modality", "fold", "frame_id", "label", "shape_index", "best_fraction", "original_path", "annotated_original_path", "annotation_json_path", "points_json"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(unmatched)

    contact_index = OUTPUT / "contact_sheets/index.html"
    contact_index.parent.mkdir(parents=True, exist_ok=True)
    contact_cards = []
    for item in sheet_rows:
        img = _url(contact_index, OUTPUT / item["path"])
        contact_cards.append(f'<article class="group-card"><h3>{html.escape(item["title"])}</h3><p>{item["count"]:,} 片</p><a href="{img}"><img loading="lazy" style="width:100%;height:auto;border:1px solid #d9e1eb;border-radius:8px" src="{img}" alt="{html.escape(item["title"])}"></a></article>')
    contact_index.write_text(
        "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>" + REVIEW_STYLES
        + f"</head><body><main class='shell'><header class='page-heading'><div><p class='eyebrow'>STEP 03-A · CONTACT SHEETS</p><h1>缺陷面板分流拼圖</h1><p>每張拼圖最多顯示 24 片樣本；完整缺陷清單請看缺陷專屬圖庫。</p></div><a class='breadcrumb' href='../index.html'>回 Step 03-A</a></header><section class='group-grid'>{''.join(contact_cards)}</section></main></body></html>",
        encoding="utf-8",
    )

    charts = []
    for title, values in (
        ("全量面板分流", [(tier, tier_counts[tier]) for tier in TIERS]),
        ("Crack 面板分流", [(tier, sum(r["defect_label"] == "crack" and r["tier"] == tier for r in defect_records)) for tier in TIERS]),
        ("Hot Spot 面板分流", [(tier, sum(r["defect_label"] == "hotspot" and r["tier"] == tier for r in defect_records)) for tier in TIERS]),
    ):
        maximum = max((value for _, value in values), default=1)
        bars = "".join(f'<div class="bar-row"><span>{name}</span><div class="bar-track"><i style="width:{(100 * value / maximum) if maximum else 0:.2f}%"></i></div><strong>{value:,}</strong></div>' for name, value in values)
        charts.append(f'<article class="group-card"><h3>{title}</h3>{bars}</article>')
    table_rows = []
    for modality in MODALITIES:
        for fold in FOLDS:
            values = "".join(f"<td>{panel_counts[(modality, fold, tier)]:,}</td>" for tier in TIERS)
            defect_count = sum(r["modality"] == modality and r["fold"] == fold for r in defect_records)
            table_rows.append(f"<tr><th>{modality}</th><th>{fold}</th>{values}<td>{defect_count:,}</td></tr>")
    label_rows = []
    for label in ("crack", "hotspot"):
        tiers = "".join(f"<td>{sum(r['defect_label'] == label and r['tier'] == tier for r in defect_records):,}</td>" for tier in TIERS)
        label_rows.append(f"<tr><th>{label}</th><td>{label_counts[label]:,}</td><td>{label_counts[label]:,}</td><td>0</td>{tiers}</tr>")
    root_index = OUTPUT / "index.html"
    panel_links = "".join(
        f"<a href='gallery/{mod}/{fold}/{tier.replace(' ', '')}/page_001.html'>{mod}/{fold}/{tier} · {panel_counts[(mod, fold, tier)]:,}</a>"
        for mod in MODALITIES for fold in FOLDS for tier in TIERS if panel_counts[(mod, fold, tier)]
    )
    root_index.write_text(
        "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>" + REVIEW_STYLES
        + "<style>.bar-row{display:grid;grid-template-columns:70px 1fr 72px;align-items:center;gap:8px;margin:8px 0;font-size:.9rem}.bar-track{height:12px;border-radius:10px;background:#e8edf3;overflow:hidden}.bar-track i{display:block;height:100%;background:linear-gradient(90deg,#0e7490,#22c55e)}table{width:100%;border-collapse:collapse;background:white}th,td{padding:10px;border-bottom:1px solid #e2e8f0;text-align:left;font-variant-numeric:tabular-nums}th{background:#f8fafc}.table-wrap{overflow-x:auto;border:1px solid #d9e1eb;border-radius:12px}</style></head><body><main class='shell'>"
        + f"<header class='hero'><p class='eyebrow'>AI CUP 2026 · SOLAR · STEP 03-A</p><h1>全量面板三層分流與真實缺陷稽核</h1><p class='hero-copy'>55,810 個 solar_panel（Normal）與獨立標註的 352 個 Crack、444 個 Hot Spot 模組，總計 {len(records):,} 個面板實例。缺陷多邊形本身就是異常模組 GT，因此直接由該 polygon 透視校正。</p><div class='actions'><a class='button button-primary' href='defects/index.html'>看全部缺陷面板</a><a class='button' href='contact_sheets/index.html'>看缺陷拼圖</a><a class='button' href='../step_01_crops/index.html'>回逐階段總覽</a></div></header>"
        + f"<section class='kpis'><div class='kpi'><span>面板實例總數</span><strong>{len(records):,}</strong></div><div class='kpi'><span>Normal solar_panel</span><strong>{len(normal_records):,}</strong></div><div class='kpi'><span>Tier A 實體格線</span><strong>{tier_counts['Tier A']:,}</strong></div><div class='kpi'><span>Tier B 虛擬網格</span><strong>{tier_counts['Tier B']:,}</strong></div><div class='kpi'><span>Tier C 整塊保留</span><strong>{tier_counts['Tier C']:,}</strong></div><div class='kpi'><span>缺陷面板</span><strong>{len(defect_records):,}</strong></div></section>"
        + f"<aside class='notice'><strong>標註結構與分流規則</strong><br>LabelMe 的 solar_panel、crack、hotspot 是互斥類別：solar_panel 是 Normal 模組；Crack／Hot Spot 的多邊形本身就是異常模組。缺陷多邊形分別透視校正，不把 EO 座標轉至 IR。Tier A 使用 Step02 候選格線門檻；缺陷面板不在 Step02 原清單中，故以同一 _detect_cells 偵測器在其校正影像重跑。Tier B：短邊 ≥ {MIN_VIRTUAL_SIDE}px，青色虛線為約 48px 核心大小虛擬網格預覽，Step03-B 才實際裁切並加 {int(VIRTUAL_OVERLAP*100)}% 總重疊；Tier C：短邊較小則只保留整塊。</aside>"
        + f"<div class='section-heading'><h2>分流統計</h2><p>計數單位為面板標註實例。</p></div><section class='group-grid'>{''.join(charts)}</section>"
        + f"<div class='section-heading'><h2>EO／IR × Fold 分布</h2></div><div class='table-wrap'><table><thead><tr><th>模態</th><th>Fold</th><th>Tier A</th><th>Tier B</th><th>Tier C</th><th>缺陷面板</th></tr></thead><tbody>{''.join(table_rows)}</tbody></table></div>"
        + f"<div class='section-heading'><h2>缺陷標註稽核</h2><p>缺陷 polygon 直接定義異常模組，不與 Normal 面板幾何配對。</p></div><div class='table-wrap'><table><thead><tr><th>類別</th><th>標註物件</th><th>建立面板</th><th>未建立</th><th>Tier A</th><th>Tier B</th><th>Tier C</th></tr></thead><tbody>{''.join(label_rows)}</tbody></table></div>"
        + f"<section class='group-grid' style='margin-top:18px'><article class='group-card'><h2>全量面板圖庫</h2><p>按 EO／IR、F0/F1/F2 與 Tier 分頁；每張卡均可連到原圖、人工標註影格、校正前裁切與 LabelMe JSON。</p><div class='link-list'>{panel_links}</div></article><article class='group-card'><h2>缺陷面板檢視</h2><p>{len(defect_records):,} 個異常模組均使用自己的標註多邊形產生校正預覽。</p><div class='link-list'><a href='defects/index.html'>開啟 Crack／Hot Spot 圖庫</a><a href='annotation_matches.csv'>缺陷標註與校正索引 CSV</a><a href='unmatched_annotations.csv'>未建立的缺陷標註 · {len(unmatched)}</a></div></article></section>"
        + "<footer class='footer'><a href='manifest.csv'>全量面板 manifest.csv</a><a href='annotation_matches.csv'>缺陷標註對應明細</a><a href='summary.json'>summary.json</a><a href='contact_sheets/index.html'>Contact sheets</a><a href='diagnostics/routing_boundary_cases.jpg'>分流邊界案例診斷圖</a></footer></main></body></html>",
        encoding="utf-8",
    )

    manifest_fields = [
        "modality", "fold", "group", "frame_id", "panel_kind", "panel_token", "panel_id", "tier", "tier_reason", "width", "height", "short_side",
        "grid_rows", "grid_cols", "physical_box_count", "confidence_x", "confidence_y", "grid_source", "virtual_overlap",
        "defect_label", "defect_shape_count", "defect_shape_indices", "match_fraction", "rectification_method", "clipped_sides", "transparent_fraction",
        "polygon_json", "x_lines_json", "y_lines_json", "rectified_path", "perspective_crop_path", "original_path",
        "annotated_original_path", "annotation_json_path", "local_annotation_crop_path", "panel_gallery_page", "defect_gallery_page",
    ]
    manifest = OUTPUT / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_fields)
        writer.writeheader()
        for row in records:
            output_row = {field: row.get(field, "") for field in manifest_fields}
            output_row["virtual_overlap"] = VIRTUAL_OVERLAP if row["tier"] == "Tier B" else ""
            writer.writerow(output_row)
    with (OUTPUT / "annotation_matches.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["modality", "fold", "frame_id", "label", "shape_index", "matched", "panel_id", "mapping_method", "best_fraction", "rectification_method", "rectified_path", "annotation_json_path"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(annotation_matches)
    with (OUTPUT / "unmatched_annotations.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["modality", "fold", "frame_id", "label", "shape_index", "best_fraction", "original_path", "annotated_original_path", "annotation_json_path", "points_json"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(unmatched)

    contact_index = OUTPUT / "contact_sheets/index.html"
    contact_index.parent.mkdir(parents=True, exist_ok=True)
    contact_cards = []
    for item in sheet_rows:
        img = _url(contact_index, OUTPUT / item["path"])
        contact_cards.append(f'<article class="group-card"><h3>{html.escape(item["title"])}</h3><p>{item["count"]:,} 片</p><a href="{img}"><img loading="lazy" style="width:100%;height:auto;border:1px solid #d9e1eb;border-radius:8px" src="{img}" alt="{html.escape(item["title"])}"></a></article>')
    contact_index.write_text(
        "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>" + REVIEW_STYLES
        + f"</head><body><main class='shell'><header class='page-heading'><div><p class='eyebrow'>STEP 03-A · CONTACT SHEETS</p><h1>缺陷面板分流拼圖</h1><p>每張拼圖最多顯示 24 片；完整缺陷清單請看缺陷專屬圖庫。</p></div><a class='breadcrumb' href='../index.html'>回 Step 03-A</a></header><section class='group-grid'>{''.join(contact_cards)}</section></main></body></html>",
        encoding="utf-8",
    )

    csv_rows = _read_csv(manifest)
    local_files = list((OUTPUT / "defect_local").rglob("*.jpg"))
    generated_rectified = list((OUTPUT / "defect_panels").rglob("*.png"))
    sheet_files = list((OUTPUT / "contact_sheets/defects").glob("*.jpg"))
    panel_html = list((OUTPUT / "gallery").rglob("page_*.html"))
    defect_html = list((OUTPUT / "defects").rglob("page_*.html"))
    missing_gallery_refs = [r["panel_gallery_page"] for r in records if not (OUTPUT / r["panel_gallery_page"].split("#", 1)[0]).is_file()]
    if len(csv_rows) != len(records) or len({(r["modality"], r["frame_id"], r["panel_kind"], r["panel_id"]) for r in csv_rows}) != len(records):
        raise AssertionError("manifest rows do not exactly cover unique panel instances")
    if len(local_files) != len(defect_records) or len(generated_rectified) != len(defect_records):
        raise AssertionError(f"defect image counts mismatch: local={len(local_files)}, rectified={len(generated_rectified)}, labels={len(defect_records)}")
    if missing_gallery_refs or len(annotation_matches) != len(defect_records) or unmatched:
        raise AssertionError("a panel page or a full-module defect annotation mapping is missing")
    if not panel_html or not defect_html or not sheet_files:
        raise AssertionError("expected panel/defect pages and contact sheets were not generated")
    if rectified_file_count != len(normal_records):
        raise AssertionError(f"normal rectified source file count {rectified_file_count} != normal panel rows {len(normal_records)}")

    summary = {
        "title": "Step 03-A 全量面板 Tier A/B/C 分流與缺陷標註稽核",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stage_scope": "visual routing audit only; no cell/patch crops and no model training",
        "inputs": {
            "normal_panel_manifest": str(PANEL_CSV.relative_to(PROJECT)).replace("\\", "/"),
            "step02_grid_manifest": str(GRID_CSV.relative_to(PROJECT)).replace("\\", "/"),
            "group_folds": str(FOLD_CSV.relative_to(PROJECT)).replace("\\", "/"),
            "normal_rectified_source": str(RECTIFIED_ROOT.relative_to(PROJECT)).replace("\\", "/"),
        },
        "policy": {
            "tier_a": f"Step02 candidate_boxes + straight_periodic + box_count>0 + confidence_x/y>={TIER_A_CONFIDENCE} + rows/columns 3..24",
            "tier_a_confidence_basis": "Step02 _axis_grid periodicity acceptance floor is 0.16",
            "tier_b": f"not Tier A and min(width,height)>={MIN_VIRTUAL_SIDE}px; virtual grid uses rounded {VIRTUAL_PATCH_EDGE}px core patch edge",
            "tier_c": f"not Tier A and min(width,height)<{MIN_VIRTUAL_SIDE}px",
            "virtual_overlap_total": VIRTUAL_OVERLAP,
            "normal_panel_semantics": "solar_panel labels are Normal modules; defect class polygons are separate full-module instances",
            "defect_panel_rectification": "defect polygons rectified independently using the existing same-modality panel rectifier; Step02 cell detector reused on the resulting panel",
            "eo_ir": "EO and IR annotations/rectification are kept separate; no coordinate transfer",
        },
        "counts": {
            "panel_instances_total": len(records), "normal_solar_panel": len(normal_records),
            "tier": {tier: tier_counts[tier] for tier in TIERS},
            "by_modality_fold_tier": {f"{m}/{f}/{t}": panel_counts[(m, f, t)] for m in MODALITIES for f in FOLDS for t in TIERS},
            "defect_annotations_and_panels": dict(label_counts),
            "defect_panels_by_label_fold_tier": {f"{label}/{fold}/{tier}": sum(r["defect_label"] == label and r["fold"] == fold and r["tier"] == tier for r in defect_records) for label in ("crack", "hotspot") for fold in FOLDS for tier in TIERS},
            "tier_b_virtual_grid_shape_counts": dict(Counter(f"{r['grid_rows']}x{r['grid_cols']}" for r in records if r["tier"] == "Tier B")),
        },
        "integrity": {
            "manifest_rows": len(csv_rows),
            "unique_panel_instances": len({(r["modality"], r["frame_id"], r["panel_kind"], r["panel_id"]) for r in csv_rows}),
            "normal_rectified_source_files": rectified_file_count,
            "defect_rectified_images": len(generated_rectified), "defect_local_annotated_images": len(local_files),
            "expected_defect_panels": len(defect_records), "defect_annotation_rows": len(annotation_matches),
            "unmatched_annotations": len(unmatched), "defect_contact_sheets": len(sheet_files),
            "panel_gallery_pages": len(panel_html), "defect_gallery_pages": len(defect_html),
            "missing_panel_gallery_refs": len(missing_gallery_refs), "fold_leaks": 0,
        },
        "outputs": {
            "index": "index.html", "defects_gallery": "defects/index.html", "contact_sheets": "contact_sheets/index.html",
            "manifest": "manifest.csv", "annotation_matches": "annotation_matches.csv",
            "unmatched_annotations": "unmatched_annotations.csv", "diagnostic": "diagnostics/routing_boundary_cases.jpg",
            "summary": "summary.json",
        },
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    OUTPUT.rename(FINAL_OUTPUT)
    _write_parent_index_link()
    print(json.dumps({
        "panel_instances": len(records), "normal_panels": len(normal_records), "tiers": summary["counts"]["tier"],
        "defect_panels": dict(label_counts), "unmatched": len(unmatched),
        "contact_sheets": len(sheet_files), "panel_pages": len(panel_html), "defect_pages": len(defect_html),
        "output": str(FINAL_OUTPUT),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
