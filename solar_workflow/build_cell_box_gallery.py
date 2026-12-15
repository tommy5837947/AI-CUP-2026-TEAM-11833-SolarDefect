from __future__ import annotations

import csv
import html
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
INPUT_ROOT = PROJECT / "visualizations/panel_pipeline/step_01_crops/annotation_rectangles/perspective_rectified"
INPUT_CSV = INPUT_ROOT / "manifest.csv"
OUTPUT_ROOT = PROJECT / "visualizations/panel_pipeline/step_02_cell_boxes"
MODALITIES = ("EO", "IR")
FOLDS = ("F0", "F1", "F2")
PAGE_SIZE = 96

REVIEW_STYLES = """<style>
:root{color-scheme:light;--ink:#142033;--muted:#526174;--line:#d9e1eb;--surface:#fff;--canvas:#f3f6fa;--accent:#1d4ed8;--accent-hover:#1e40af;--warm:#c2410c;--success:#166534;--success-bg:#dcfce7;--warning:#92400e;--warning-bg:#fef3c7;--shadow:0 8px 24px rgba(15,23,42,.07)}
*{box-sizing:border-box}body{margin:0;background:var(--canvas);color:var(--ink);font:16px/1.55 system-ui,"Noto Sans TC","Microsoft JhengHei",sans-serif}a{color:var(--accent);text-underline-offset:3px}a:hover{color:var(--accent-hover)}a:focus-visible,summary:focus-visible{outline:3px solid #f97316;outline-offset:3px;border-radius:5px}.shell{width:min(100% - 36px,1500px);margin:0 auto;padding:32px 0 48px}.hero{padding:clamp(22px,4vw,42px);border:1px solid var(--line);border-radius:18px;background:linear-gradient(135deg,#fff 0%,#fff7ed 100%);box-shadow:var(--shadow)}.eyebrow{margin:0 0 8px;color:var(--warm);font-size:.78rem;font-weight:750;letter-spacing:.09em;text-transform:uppercase}.hero h1{margin:0;font-size:clamp(1.7rem,3vw,2.5rem);line-height:1.2;letter-spacing:-.025em}.hero-copy{max-width:78ch;margin:14px 0 0;color:var(--muted)}.actions,.card-actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:20px}.button,.action-link{display:inline-flex;min-height:44px;align-items:center;justify-content:center;padding:9px 14px;border:1px solid var(--line);border-radius:10px;background:#fff;color:var(--ink);font-weight:650;text-decoration:none}.button-primary{border-color:var(--accent);background:var(--accent);color:#fff}.button-primary:hover{background:var(--accent-hover);color:#fff}.button:hover,.action-link:hover{border-color:#94a3b8;background:#f8fafc}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:20px 0}.kpi,.group-card,.panel-card,.notice{border:1px solid var(--line);border-radius:14px;background:var(--surface);box-shadow:var(--shadow)}.kpi{padding:16px 18px}.kpi span{display:block;color:var(--muted);font-size:.9rem}.kpi strong{display:block;margin-top:4px;font-size:1.55rem;font-variant-numeric:tabular-nums}.notice{padding:16px 18px;margin:18px 0;color:#334155}.notice strong{color:var(--ink)}.section-heading{display:flex;align-items:end;justify-content:space-between;gap:16px;margin:28px 0 12px}.section-heading h2{margin:0;font-size:1.35rem}.section-heading p{margin:0;color:var(--muted);font-size:.93rem}.group-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:16px}.group-card{padding:18px}.group-title{display:flex;align-items:center;justify-content:space-between;gap:12px}.group-title h3{margin:0;font-size:1.15rem}.tag{display:inline-flex;align-items:center;min-height:28px;padding:3px 10px;border:1px solid #fed7aa;border-radius:999px;background:#fff7ed;color:#9a3412;font-size:.82rem;font-weight:700}.group-count{display:flex;align-items:baseline;gap:8px;margin-top:14px}.group-count strong{font-size:1.45rem;font-variant-numeric:tabular-nums}.group-count span{color:var(--muted)}.progress{height:8px;margin:10px 0 15px;overflow:hidden;border-radius:999px;background:#e8edf3}.progress span{display:block;height:100%;border-radius:inherit;background:linear-gradient(90deg,#ea580c,#f59e0b)}.link-list{display:flex;flex-wrap:wrap;gap:8px}.link-list a{display:inline-flex;min-height:40px;align-items:center;padding:7px 11px;border:1px solid var(--line);border-radius:9px;background:#fff;text-decoration:none;font-size:.92rem}.link-list a:hover{border-color:#93c5fd;background:#eff6ff}.footer{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px;color:var(--muted)}.footer a{padding:4px 0}.page-heading{display:flex;flex-wrap:wrap;align-items:end;justify-content:space-between;gap:14px;margin:0 0 16px}.page-heading h1{margin:2px 0 0;font-size:clamp(1.45rem,2.7vw,2.1rem);line-height:1.25}.page-heading p{margin:4px 0 0;color:var(--muted)}.breadcrumb{display:inline-flex;min-height:42px;align-items:center;padding:8px 12px;border:1px solid var(--line);border-radius:10px;background:#fff;text-decoration:none;font-weight:650}.legend{display:flex;flex-wrap:wrap;gap:8px 18px;padding:12px 15px;margin:0 0 18px;border:1px solid var(--line);border-radius:12px;background:#fff;color:#334155}.legend span{display:flex;align-items:center;gap:8px}.legend-mark{width:12px;height:12px;border:2px solid #16a34a;border-radius:3px}.card-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));align-items:start;gap:16px}.panel-card{overflow:hidden}.card-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;padding:15px 16px 10px}.card-head h2{margin:0;font-size:1.1rem;line-height:1.35}.card-head .eyebrow{margin-bottom:4px}.status{flex:0 0 auto;display:inline-flex;align-items:center;min-height:28px;padding:3px 9px;border-radius:999px;font-size:.8rem;font-weight:700}.status-candidate{background:var(--success-bg);color:var(--success)}.status-missing{background:var(--warning-bg);color:var(--warning)}.preview{display:flex;align-items:center;justify-content:center;margin:0 12px;overflow:hidden;border:1px solid #d5dce5;border-radius:10px;background-color:#f8fafc;background-image:linear-gradient(45deg,#e8edf3 25%,transparent 25%),linear-gradient(-45deg,#e8edf3 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#e8edf3 75%),linear-gradient(-45deg,transparent 75%,#e8edf3 75%);background-size:16px 16px;background-position:0 0,0 8px,8px -8px,-8px 0}.preview img{display:block;width:100%;height:clamp(260px,30vw,400px);object-fit:contain}.card-content{padding:12px 16px 16px}.primary-metric{margin:0 0 10px;font-weight:700}.meta-grid{display:grid;grid-template-columns:auto 1fr;gap:5px 12px;margin:0;font-size:.92rem}.meta-grid dt{color:var(--muted)}.meta-grid dd{margin:0;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}.extra-details{margin-top:12px;border-top:1px solid #e8edf3;padding-top:10px}.extra-details summary{min-height:36px;cursor:pointer;color:#334155;font-weight:650}.extra-details p{margin:8px 0;color:#475569;font-size:.9rem;overflow-wrap:anywhere}.pagination{display:flex;flex-wrap:wrap;align-items:center;gap:7px;margin:16px 0}.pagination a,.pagination .page-current,.pagination .page-gap,.pagination .page-disabled{display:inline-flex;min-width:42px;min-height:42px;align-items:center;justify-content:center;padding:7px 10px;border:1px solid var(--line);border-radius:9px;background:#fff;text-decoration:none;font-variant-numeric:tabular-nums}.pagination a:hover{border-color:#93c5fd;background:#eff6ff}.pagination .page-current{border-color:#1d4ed8;background:#1d4ed8;color:#fff;font-weight:750}.pagination .page-gap,.pagination .page-disabled{border-color:transparent;background:transparent;color:#64748b}.small-note{margin:14px 0;color:var(--muted);font-size:.92rem}details{line-height:1.55}@media(max-width:640px){.shell{width:min(100% - 24px,1500px);padding:16px 0 32px}.hero{border-radius:14px}.section-heading{align-items:flex-start;flex-direction:column}.group-card{padding:15px}.card-grid{grid-template-columns:1fr}.preview img{height:280px}.page-heading{align-items:flex-start;flex-direction:column}}
@media(prefers-reduced-motion:no-preference){a,.button,.action-link{transition:color .15s ease,background-color .15s ease,border-color .15s ease,box-shadow .15s ease}.group-card:hover,.panel-card:hover{box-shadow:0 12px 28px rgba(15,23,42,.1)}}
</style>"""


def _profile(gray: np.ndarray, alpha: np.ndarray, axis: int) -> np.ndarray:
    valid = cv2.erode((alpha > 0).astype(np.uint8), np.ones((3, 3), dtype=np.uint8))
    dx, dy = (1, 0) if axis == 0 else (0, 1)
    gradient = np.abs(cv2.Sobel(gray, cv2.CV_32F, dx, dy, ksize=3))
    denominator = np.maximum(valid.sum(axis=axis), 1)
    values = (gradient * valid).sum(axis=axis) / denominator
    return cv2.GaussianBlur(values.astype(np.float32).reshape(1, -1), (0, 0), 0.7).ravel()


def _axis_grid(profile: np.ndarray) -> tuple[list[int], float, float, float]:
    length = len(profile)
    if length < 48:
        return [], 0.0, 0.0, 0.0
    margin = max(2, int(round(length * 0.04)))
    signal = profile.astype(np.float64).copy()
    signal[:margin] = np.mean(signal[margin : length - margin])
    signal[length - margin :] = np.mean(signal[margin : length - margin])
    signal -= signal.mean()
    fft_size = 1 << (2 * length - 1).bit_length()
    spectrum = np.fft.rfft(signal, fft_size)
    autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), fft_size)[:length]
    if autocorrelation[0] <= 1e-9:
        return [], 0.0, 0.0, 0.0
    autocorrelation /= autocorrelation[0]

    low = max(8, int(math.ceil(length * 0.06)))
    high = min(int(length * 0.22), length // 3)
    peaks = [
        lag
        for lag in range(low + 1, high)
        if autocorrelation[lag] >= autocorrelation[lag - 1]
        and autocorrelation[lag] >= autocorrelation[lag + 1]
    ]
    if not peaks:
        return [], 0.0, 0.0, 0.0
    pitch = float(max(peaks, key=lambda lag: autocorrelation[lag]))
    periodicity = float(autocorrelation[int(pitch)])
    if periodicity < 0.16:
        return [], pitch, periodicity, 0.0

    radius = max(1, min(2, int(round(pitch * 0.03))))
    best_score, phase = -1.0, 0.0
    for candidate in np.arange(0.0, pitch, 0.25):
        first_k = math.ceil((margin - candidate) / pitch)
        last_k = math.floor((length - 1 - margin - candidate) / pitch)
        expected = candidate + np.arange(first_k, last_k + 1) * pitch
        if len(expected) < 3:
            continue
        scores = []
        for position in expected:
            center = int(round(position))
            start, end = max(margin, center - radius), min(length - margin, center + radius + 1)
            scores.append(float(np.max(profile[start:end])))
        score = float(np.mean(scores))
        if score > best_score:
            best_score, phase = score, float(candidate)

    if best_score < 0:
        return [], pitch, periodicity, 0.0
    phase_contrast = best_score / max(float(np.median(profile[margin : length - margin])), 1.0)
    positions = []
    first_k = math.ceil(-phase / pitch)
    last_k = math.floor((length - 1 - phase) / pitch)
    for k in range(first_k, last_k + 1):
        center = int(round(phase + k * pitch))
        start, end = max(0, center - radius), min(length, center + radius + 1)
        positions.append(start + int(np.argmax(profile[start:end])))
    positions = sorted(set(positions))
    if positions and positions[0] >= pitch * 0.55:
        positions.insert(0, 0)
    if positions and length - 1 - positions[-1] >= pitch * 0.55:
        positions.append(length - 1)
    positions = [positions[0]] + [
        current
        for previous, current in zip(positions, positions[1:])
        if current - previous >= pitch * 0.55
    ] if positions else []
    if len(positions) < 4:
        return [], pitch, periodicity, phase_contrast
    return positions, pitch, periodicity, phase_contrast


def _detect_cells(image: np.ndarray) -> tuple[list[int], list[int], float, float, float, float]:
    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"expected an RGBA perspective crop, got shape {image.shape}")
    alpha = image[:, :, 3]
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    x_lines, pitch_x, conf_x, phase_x = _axis_grid(_profile(gray, alpha, axis=0))
    y_lines, pitch_y, conf_y, phase_y = _axis_grid(_profile(gray, alpha, axis=1))
    if not x_lines or not y_lines:
        return [], [], pitch_x, pitch_y, conf_x, conf_y
    rows, columns = len(y_lines) - 1, len(x_lines) - 1
    if not (3 <= rows <= 24 and 3 <= columns <= 24):
        return [], [], pitch_x, pitch_y, conf_x, conf_y
    return x_lines, y_lines, pitch_x, pitch_y, min(conf_x, phase_x), min(conf_y, phase_y)


def _draw_boxes(image: np.ndarray, x_lines: list[int], y_lines: list[int]) -> np.ndarray:
    output = image.copy()
    if x_lines and y_lines:
        for y1, y2 in zip(y_lines, y_lines[1:]):
            for x1, x2 in zip(x_lines, x_lines[1:]):
                cv2.rectangle(output, (x1, y1), (x2, y2), (40, 240, 80, 255), 1, cv2.LINE_AA)
    output[:, :, 3] = image[:, :, 3]
    return output


def _flatten(image: np.ndarray, width: int, height: int) -> np.ndarray:
    alpha = image[:, :, 3:4].astype(np.float32) / 255.0
    image = (image[:, :, :3].astype(np.float32) * alpha + 248.0 * (1.0 - alpha)).astype(np.uint8)
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    scale = min((width - 8) / image.shape[1], (height - 28) / image.shape[0])
    resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    x, y = (width - resized.shape[1]) // 2, 4 + (height - 28 - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def _write_contact_sheet(rows: list[dict], output: Path) -> None:
    columns, row_count, tile_w, tile_h = 4, 6, 210, 250
    canvas = np.full((row_count * tile_h, columns * tile_w, 3), 248, dtype=np.uint8)
    if not rows:
        return
    indices = np.linspace(0, len(rows) - 1, min(24, len(rows)), dtype=int)
    for index, row_index in enumerate(indices):
        row = rows[int(row_index)]
        path = OUTPUT_ROOT / row["overlay_path"] if row.get("overlay_path") else INPUT_ROOT / row["rectified_path"]
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)
        tile = _flatten(image, tile_w, tile_h - 24)
        x, y = (index % columns) * tile_w, (index // columns) * tile_h
        canvas[y : y + tile_h - 24, x : x + tile_w] = tile
        count = int(row["rows"]) * int(row["columns"])
        label = f"{row['frame_id']} M{int(row['panel_id']):03d} | {row['rows']}x{row['columns']}={count}"
        cv2.putText(canvas, label[:45], (x + 4, y + tile_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (30, 30, 30), 1, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"could not write contact sheet: {output}")


def _write_group_pages(group: list[dict], page_dir: Path, modality: str, fold: str, view: str) -> int:
    if not group:
        return 0
    page_dir.mkdir(parents=True, exist_ok=True)
    page_count = math.ceil(len(group) / PAGE_SIZE)
    back = Path(os.path.relpath(OUTPUT_ROOT / "index.html", page_dir)).as_posix()

    def render_pagination(page_num: int) -> str:
        visible = sorted({1, page_count, *range(max(1, page_num - 2), min(page_count, page_num + 2) + 1)})
        items = []
        if page_num > 1:
            items.append(f"<a href='page_{page_num - 1:03d}.html' rel='prev' aria-label='上一頁'>上一頁</a>")
        else:
            items.append("<span class='page-disabled' aria-disabled='true'>上一頁</span>")
        previous = 0
        for page in visible:
            if previous and page - previous > 1:
                items.append("<span class='page-gap' aria-hidden='true'>…</span>")
            if page == page_num:
                items.append(f"<span class='page-current' aria-current='page'>{page}</span>")
            else:
                items.append(f"<a href='page_{page:03d}.html' aria-label='第 {page} 頁'>{page}</a>")
            previous = page
        if page_num < page_count:
            items.append(f"<a href='page_{page_num + 1:03d}.html' rel='next' aria-label='下一頁'>下一頁</a>")
        else:
            items.append("<span class='page-disabled' aria-disabled='true'>下一頁</span>")
        return f"<nav class='pagination' aria-label='圖庫分頁'>{''.join(items)}</nav>"

    for start in range(0, len(group), PAGE_SIZE):
        page_num = start // PAGE_SIZE + 1
        cards = []
        for row in group[start : start + PAGE_SIZE]:
            display_path = OUTPUT_ROOT / row["overlay_path"] if row.get("overlay_path") else INPUT_ROOT / row["rectified_path"]
            overlay = html.escape(Path(os.path.relpath(display_path, page_dir)).as_posix(), quote=True)
            original = html.escape(Path(os.path.relpath(INPUT_ROOT / row["rectified_path"], page_dir)).as_posix(), quote=True)
            box_count = int(row.get("box_count") or 0)
            if box_count > 0:
                details = f"候選格線 {html.escape(str(row.get('rows', '—')))} 列 × {html.escape(str(row.get('columns', '—')))} 欄，共 {box_count:,} 框"
                status = "有候選框"
                status_class = "status-candidate"
            else:
                details = "格線未檢出；顯示未標框透視校正圖"
                status = "未檢出格線"
                status_class = "status-missing"
            frame_id = html.escape(str(row.get("frame_id", "unknown")))
            panel_id = int(row.get("panel_id") or 0)
            width, height = int(float(row.get("width") or 0)), int(float(row.get("height") or 0))
            dimensions = f"width='{width}' height='{height}'" if width > 0 and height > 0 else ""
            pitch = f"{html.escape(str(row.get('pitch_x', '—')))} × {html.escape(str(row.get('pitch_y', '—')))} px"
            confidence = html.escape(str(row.get("confidence", "—")))
            dot_details = []
            if "dot_count" in row:
                dot_details.append(
                    f"<p>交叉點：{html.escape(str(row.get('dot_count')))} / {html.escape(str(row.get('dot_total')))}；"
                    f"對齊：{html.escape(str(row.get('dot_alignment', '—')))}；極性：{html.escape(str(row.get('dot_polarity', '—')))}</p>"
                )
            if "dot_volume_sum" in row:
                dot_details.append(
                    f"<p>點位積分體積：{html.escape(str(row.get('dot_volume_sum')))}；"
                    f"中位面積：{html.escape(str(row.get('dot_area_median')))} px²；"
                    f"點位核：{html.escape(str(row.get('dot_kernel_size', '—')))} px</p>"
                )
            if "phase_x_status" in row:
                dot_details.append(
                    f"<p>全列相位 X：{html.escape(str(row.get('phase_x_status')))}，偏移 {html.escape(str(row.get('phase_x_offset')))} px "
                    f"（響應 {html.escape(str(row.get('phase_x_response_gain')))}×／點位 {html.escape(str(row.get('phase_x_anchor_gain')))}×）；"
                    f"Y：{html.escape(str(row.get('phase_y_status')))}，偏移 {html.escape(str(row.get('phase_y_offset')))} px "
                    f"（響應 {html.escape(str(row.get('phase_y_response_gain')))}×／點位 {html.escape(str(row.get('phase_y_anchor_gain')))}×）</p>"
                )
            extras = f"<details class='extra-details'><summary>查看交叉點與相位細節</summary>{''.join(dot_details)}</details>" if dot_details else ""
            cards.append(
                "<article class='panel-card'>"
                f"<div class='card-head'><div><p class='eyebrow'>{modality} · {fold}</p><h2>{frame_id} · M{panel_id:03d}</h2></div>"
                f"<span class='status {status_class}'>{status}</span></div>"
                f"<a class='preview' href='{overlay}' aria-label='開啟 {modality} {frame_id} M{panel_id:03d} 格線候選圖'>"
                f"<img loading='lazy' decoding='async' {dimensions} src='{overlay}' alt='{modality} {frame_id} M{panel_id:03d} 的 cell 格線候選疊圖'></a>"
                f"<div class='card-content'><p class='primary-metric'>{details}</p>"
                f"<dl class='meta-grid'><dt>格線週期</dt><dd>{pitch}</dd><dt>信心度</dt><dd>{confidence}</dd></dl>"
                f"{extras}<div class='card-actions'><a class='action-link' href='{original}'>查看未標框透視圖</a></div></div></article>"
            )
        nav = render_pagination(page_num)
        (page_dir / f"page_{page_num:03d}.html").write_text(
            "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{modality}/{fold} {view}</title>"
            f"{REVIEW_STYLES}</head><body><main class='shell'>"
            f"<header class='page-heading'><div><p class='eyebrow'>AI CUP 2026 · 太陽能視覺檢查</p><h1>{modality} / {fold} · {view}</h1>"
            f"<p>第 {page_num} / {page_count} 頁 · 本頁 {len(cards)} 張面板</p></div><a class='breadcrumb' href='{html.escape(back, quote=True)}'>回圖庫總覽</a></header>"
            "<aside class='legend' aria-label='圖例'><span><i class='legend-mark' aria-hidden='true'></i>綠線：自動估計的 cell 候選格線</span>"
            "<span>候選框只供目視確認，不是人工標註或 Ground Truth；未檢出影像仍保留在圖庫中。</span></aside>"
            f"{nav}<section class='card-grid' aria-label='面板影像'>{''.join(cards)}</section>{nav}</main></body></html>",
            encoding="utf-8",
        )
    return page_count


def _write_gallery(rows: list[dict]) -> None:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["modality"], row["fold"])].append(row)
    volume_mode = any("dot_volume_sum" in row for row in rows)
    phase_mode = any("phase_x_status" in row for row in rows)
    method_note = (
        "先以跨列／欄積分亮／暗響應提出整體格線相位，通過間距一致性及局部點體積驗證後才採用；再以緊湊連通區體積與圓整度微調交叉點。"
        if phase_mode else "以緊湊亮／暗連通區的積分體積與圓整度挑交叉點，並抑制長條紋干擾。"
        if volume_mode else "以白帽／黑帽形態學偵測亮／暗交叉點，降低長條紋干擾。"
    )
    comparison_title = "週期／全列相位體積對照" if phase_mode else "週期／點體積對照" if volume_mode else "週期／交叉點對照"
    total_panels = len(rows)
    total_detected = sum(int(row.get("box_count") or 0) > 0 for row in rows)
    total_undetected = total_panels - total_detected
    total_weak_dots = sum(row.get("dot_alignment") == "insufficient_dot_evidence" for row in rows)
    index = [
        "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>太陽能 cell 候選框檢視台</title>",
        REVIEW_STYLES,
        "</head><body><main class='shell'>",
        "<header class='hero'><p class='eyebrow'>AI CUP 2026 · SOLAR REVIEW</p><h1>透視校正面板的 cell 候選框</h1>",
        f"<p class='hero-copy'>此頁集中瀏覽 EO／IR 與 F0–F2 的格線候選結果。{method_note} EO 依亮點、IR 依暗點，各自獨立處理；未檢出格線時不畫框，透明留白沿用原 alpha 遮罩。</p>",
        "<div class='actions'><a class='button button-primary' href='gallery/EO/F0/page_001.html'>從 EO / F0 開始檢視</a><a class='button' href='../step_01_crops/index.html'>回逐階段總覽</a></div></header>",
        "<section class='kpis' aria-label='資料摘要'>",
        f"<div class='kpi'><span>面板總數</span><strong>{total_panels:,}</strong></div>",
        f"<div class='kpi'><span>有候選格線</span><strong>{total_detected:,}</strong></div>",
        f"<div class='kpi'><span>格線未檢出</span><strong>{total_undetected:,}</strong></div>",
        f"<div class='kpi'><span>交叉點證據不足</span><strong>{total_weak_dots:,}</strong></div>",
        "</section>",
        "<aside class='notice'><strong>檢視提醒</strong><br>候選格線是自動估計結果，不是人工標註或 Ground Truth。可先開啟未檢出與交叉點證據不足的影像；綠線代表候選 cell 邊界，需以原圖判斷格線是否偏移、黏連或拆分錯誤。</aside>",
        f"<div class='section-heading'><h2>依模態與 Fold 瀏覽</h2><p>{comparison_title}與拼圖可快速比較每組影像。</p></div><section class='group-grid' aria-label='EO 與 IR 圖庫'>",
    ]
    stats = {}
    for modality in MODALITIES:
        for fold in FOLDS:
            group = groups[(modality, fold)]
            detected = sum(int(row["box_count"]) > 0 for row in group)
            page_count = math.ceil(len(group) / PAGE_SIZE)
            undetected = len(group) - detected
            undetected_pages = math.ceil(undetected / PAGE_SIZE)
            weak_dots = [row for row in group if row.get("dot_alignment") == "insufficient_dot_evidence"]
            weak_dot_pages = math.ceil(len(weak_dots) / PAGE_SIZE)
            stats[f"{modality}/{fold}"] = {"panels": len(group), "detected": detected, "not_detected": len(group) - detected, "insufficient_dot_evidence": len(weak_dots)}
            comparison_link = f"<a href='contact_sheets/{modality}_{fold}_comparison.jpg'>前後對照</a>" if any("dot_count" in row for row in group) else ""
            undetected_link = f"<a href='gallery/{modality}/{fold}/undetected/page_001.html'>未檢出格線 <span>({undetected_pages} 頁)</span></a>" if undetected else ""
            weak_dot_link = f"<a href='gallery/{modality}/{fold}/weak_dots/page_001.html'>交叉點證據不足 <span>({weak_dot_pages} 頁)</span></a>" if weak_dots else ""
            percent = round(100 * detected / len(group)) if group else 0
            index.append(
                f"<article class='group-card'><div class='group-title'><h3>{modality} / {fold}</h3><span class='tag'>{len(group):,} 張面板</span></div>"
                f"<div class='group-count'><strong>{detected:,} / {len(group):,}</strong><span>有候選框 · {percent}%</span></div>"
                f"<div class='progress' role='img' aria-label='有候選框 {percent}%'><span style='width:{percent}%'></span></div>"
                f"<div class='link-list'><a href='gallery/{modality}/{fold}/page_001.html'>開啟完整圖庫 · {page_count} 頁</a>"
                f"<a href='contact_sheets/{modality}_{fold}.jpg'>框線拼圖</a>{undetected_link}{weak_dot_link}{comparison_link}</div></article>"
            )
    index.extend([
        "</section><footer class='footer'><a href='manifest.csv'>面板格線與框索引 CSV</a><a href='summary.json'>摘要 JSON</a><a href='../step_01_crops/index.html'>回前一階段總覽</a></footer>",
        "</main></body></html>",
    ])
    (OUTPUT_ROOT / "index.html").write_text("\n".join(index), encoding="utf-8")

    for (modality, fold), group in groups.items():
        _write_group_pages(group, OUTPUT_ROOT / "gallery" / modality / fold, modality, fold, "cell 候選框")
        undetected = [row for row in group if int(row["box_count"]) == 0]
        _write_group_pages(undetected, OUTPUT_ROOT / "gallery" / modality / fold / "undetected", modality, fold, "格線未檢出")
        weak_dots = [row for row in group if row.get("dot_alignment") == "insufficient_dot_evidence"]
        _write_group_pages(weak_dots, OUTPUT_ROOT / "gallery" / modality / fold / "weak_dots", modality, fold, "交叉點證據不足")
            
    for modality in MODALITIES:
        for fold in FOLDS:
            group = groups[(modality, fold)]
            candidates = [row for row in group if int(row["box_count"]) > 0]
            _write_contact_sheet(candidates or group, OUTPUT_ROOT / "contact_sheets" / f"{modality}_{fold}.jpg")
    return stats


def main() -> int:
    if OUTPUT_ROOT.exists():
        allowed = {"annotated", "gallery", "contact_sheets", "index.html", "manifest.csv", "summary.json"}
        if any(path.name not in allowed for path in OUTPUT_ROOT.iterdir()):
            raise SystemExit(f"refusing to overwrite unexpected files in: {OUTPUT_ROOT}")
        for path in OUTPUT_ROOT.rglob("*"):
            if not path.is_file():
                continue
            allowed_suffixes = {".png"} if "annotated" in path.parts else {".html"} if "gallery" in path.parts or path.name == "index.html" else {".jpg"} if "contact_sheets" in path.parts else {".csv"} if path.name == "manifest.csv" else {".json"}
            if path.suffix.lower() not in allowed_suffixes:
                raise SystemExit(f"refusing to overwrite unexpected output file: {path}")

    with INPUT_CSV.open(newline="", encoding="utf-8-sig") as stream:
        input_rows = list(csv.DictReader(stream))
    if len(input_rows) != 55810:
        raise ValueError(f"expected 55810 perspective-rectified panels, got {len(input_rows)}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)

    fields = [
        "modality", "fold", "frame_id", "panel_id", "rectified_path", "overlay_path",
        "width", "height", "rows", "columns", "box_count", "pitch_x", "pitch_y",
        "confidence_x", "confidence_y", "confidence", "status", "x_lines_json", "y_lines_json",
    ]
    output_rows = []
    counters = Counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(input_rows), 512):
            batch = input_rows[start : start + 512]

            def process(row: dict) -> dict:
                source = INPUT_ROOT / row["rectified_path"]
                image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise FileNotFoundError(source)
                x_lines, y_lines, pitch_x, pitch_y, conf_x, conf_y = _detect_cells(image)
                boxes = max(0, len(x_lines) - 1) * max(0, len(y_lines) - 1)
                overlay_rel = Path("annotated") / row["modality"] / row["fold"] / f"{row['frame_id']}_panel_{int(row['panel_id']):03d}.png"
                overlay_path = OUTPUT_ROOT / overlay_rel
                overlay_path.parent.mkdir(parents=True, exist_ok=True)
                annotated = _draw_boxes(image, x_lines, y_lines)
                if not cv2.imwrite(str(overlay_path), annotated, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                    raise OSError(f"could not write overlay: {overlay_path}")
                height, width = image.shape[:2]
                rows, columns = max(0, len(y_lines) - 1), max(0, len(x_lines) - 1)
                confidence = math.sqrt(max(0.0, conf_x) * max(0.0, conf_y)) if boxes else 0.0
                return {
                    "modality": row["modality"], "fold": row["fold"], "frame_id": row["frame_id"],
                    "panel_id": row["panel_id"], "rectified_path": row["rectified_path"],
                    "overlay_path": overlay_rel.as_posix(), "width": width, "height": height,
                    "rows": rows, "columns": columns, "box_count": boxes,
                    "pitch_x": round(pitch_x, 1), "pitch_y": round(pitch_y, 1),
                    "confidence_x": round(conf_x, 3), "confidence_y": round(conf_y, 3),
                    "confidence": round(confidence, 3),
                    "status": "candidate_boxes" if boxes else "insufficient_grid_evidence",
                    "x_lines_json": json.dumps(x_lines, separators=(",", ":")),
                    "y_lines_json": json.dumps(y_lines, separators=(",", ":")),
                }

            for result in pool.map(process, batch):
                output_rows.append(result)
                counters[(result["modality"], result["fold"], result["status"])] += 1
            if (start + len(batch)) % 4096 == 0 or start + len(batch) == len(input_rows):
                print(f"cell 框處理 {start + len(batch):,}/{len(input_rows):,}", flush=True)

    with (OUTPUT_ROOT / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    stats = _write_gallery(output_rows)
    summary = {
        "title": "透視校正太陽能面板 cell 候選框",
        "created_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input_panels": len(input_rows),
        "method": "independent per-image gradient-profile autocorrelation and periodic line phase; no EO/IR coordinate transfer",
        "box_semantics": "automatic visual candidates only; not manual ground truth",
        "counts": {f"{mod}/{fold}/{status}": value for (mod, fold, status), value in counters.items()},
        "groups": stats,
        "csv_manifest": "manifest.csv",
        "html_gallery": "index.html",
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(output_rows) == 55810 and (OUTPUT_ROOT / "index.html").is_file()
    assert all((OUTPUT_ROOT / row["overlay_path"]).is_file() for row in output_rows)
    print(f"完成：{len(output_rows):,} 張面板檢視圖 · 有候選框 {sum(row['box_count'] > 0 for row in output_rows):,} 張")
    print(f"圖庫：{OUTPUT_ROOT / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
