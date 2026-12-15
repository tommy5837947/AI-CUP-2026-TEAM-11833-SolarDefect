# AI CUP 2026 TEAM_11833 (CPGicecream) — v8 模型權重說明

本目錄包含 `v8`（Wave-5 Super）端到端推論所需的 **26 個自訓練模型權重（共約 3.75 GiB / 4,021,361,686 bytes）**。為符合 GitHub 單檔限制，權重檔獨立託管於 Google Drive 公開連結（下載後請解壓或放置於 `../TEAM_11833_v8_weights/` 或透過 `--weights-dir` 指定）。

## 1. 權重清單與結構

- **Stage-1 EO 分割（3 顆）**
  - `wave5_stage1/yolo11m-seg/full/EO/weights/best.pt`（@1536 及 @1280 共用，43.12 MB）
  - `stage1_module_seg/yolo11s-seg/full/EO/weights/best.pt`（@1280，19.62 MB）
  - `stage1_module_seg/yolo26s-seg/full/EO/weights/best.pt`（@1280，22.32 MB）
- **Stage-1 IR 分割（2 顆）**
  - `wave5_stage1/yolo11m-seg/full/IR/weights/best.pt`（@960，43.10 MB）
  - `stage1_module_seg/yolo11s-seg/full/IR/weights/best.pt`（@640，19.55 MB）
- **Stage-2 EO 裂紋分類（3 顆）**
  - `stage2_eo_cls/yolo11s-cls/full/weights/last.pt`（Base ROI，10.51 MB；full split 無 val 故使用 `last.pt`）
  - `stage2_eo_hr_cls/yolo11s-cls/full/weights/last.pt`（High-Res ROI，10.51 MB；同上）
  - `wave4_eo_context/convnext_small/full/best.pt`（上下文分支，188.75 MB）
- **Stage-2 IR Round-1 5 通道熱點分類（9 顆：3 架構 × 3 折）**
  - `wave2_ir_context/{convnext_small,efficientnet_v2_m,swin_v2_s}/{F0,F1,F2}/best.pt`
- **Stage-2 IR Round-2 6 通道領域自適應（9 顆：3 架構 × 3 折）**
  - `wave3_ir_round2/{convnext_small,efficientnet_v2_m,swin_v2_s}/{F0,F1,F2}/best.pt`
- **官方 Baseline VLM 權重（未重複打包）**
  - `qwen_reason`（958 MB，Qwen2.5-0.5B architecture）屬於大會官方釋出之預訓練基準資源，未重複封裝；若需自頭解碼 EO 文字請將官方 `qwen_reason` 放置於 `official/aicup_pv_baseline/weights/qwen_reason`。

## 2. 完整性驗證

於權重目錄執行：
```bash
sha256sum -c SHA256SUMS.txt
```
