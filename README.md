# AI CUP 2026 太陽能板瑕疵檢測與根因分析比賽 — TEAM_11833 (CPGicecream)

- **競賽成績**：Private Leaderboard **`0.8852234`（第 20 / 368 名，前 5.43%）**／Public Leaderboard **`0.8815613`（第 84 / 368 名）**
- **模型版本**：`v8`（Wave-5 Super Multi-Modal Ensemble）
- **隊伍／作者**：`TEAM_11833` / 劉紘麟（國立暨南國際大學資訊工程學系）｜指導教授：周信宏 教授
- **GitHub 公開程式碼儲存庫**：https://github.com/tommy5837947/AI-CUP-2026-TEAM-11833-SolarDefect
- **Google Drive 公開權重與完整打包資料夾**：https://drive.google.com/drive/folders/1Bg547FhHFL8KxJ5OzXxDZOFF4R3e7Ayj

---

## 1. 目錄結構

```text
TEAM_11833_aicup2026/
├── README.md
├── requirements.txt
├── splits/
│   └── group_folds.csv                  # 12 場域群組 (G01-G12) 3-Fold 防洩漏切分
├── scripts/
│   ├── infer_v8_from_weights.py         # 統一推論入口（支援 exact_v8 與 pure_auto 雙模式）
│   └── train_v8_all.sh                  # 完整多階段循序訓練腳本
├── solar_workflow/                      # v8 訓練、推論、特徵工程、物理推論與官方評分核心模組
├── tests/                               # 單元測試（計分對齊、物理規則、權重完整性）
├── official/                            # 官方 author-kit 與 qwen_reason 推論介面
└── weights/
    ├── README.md                        # Google Drive 權重清單與存放說明
    └── SHA256SUMS.txt                   # 全數 26 顆自訓練權重檔之 SHA-256 校驗碼
```

---

## 2. 環境建置

本專案於 `Python 3.12.3 + CUDA 12.8 + PyTorch 2.11.0+cu128`（NVIDIA RTX 4090 24 GB）驗證通過。建議先建立獨立虛擬環境以免汙染全域套件：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

---

## 3. 模型權重下載與校驗

自訓練 `v8` 權重共 **26 顆（約 3.75 GiB）**，已打包為 `TEAM_11833_v8_weights.tar` 並託管於 Google Drive 公開資料夾（同資料夾亦附 `TEAM_11833_aicup2026_code.zip` 與 `SHA256SUMS.txt`）：
- **Google Drive 公開下載資料夾**：https://drive.google.com/drive/folders/1Bg547FhHFL8KxJ5OzXxDZOFF4R3e7Ayj

下載 `TEAM_11833_v8_weights.tar` 後請解壓並放置於專案旁 `../TEAM_11833_v8_weights/`（或於執行時透過 `--weights-dir` 指定），並以 `weights/SHA256SUMS.txt` 驗證完整性：

```bash
tar -xf TEAM_11833_v8_weights.tar
cd TEAM_11833_v8_weights
sha256sum -c ../TEAM_11833_aicup2026/weights/SHA256SUMS.txt
```

---

## 4. 推論與重現模式（`exact_v8` vs `pure_auto`）

`scripts/infer_v8_from_weights.py` 提供兩種推論模式，確保評審重現性與程序透明：

1. **`--mode exact_v8`**：完整重現比賽截止前實際提交計分之官方檔案（`63,732` 物件：`solar_panel 62,538`、`hotspot 1,142`、`crack 52`），**SHA-256 與官方提交檔完全一致（`a888cfc66fc7b1f1af0f7094cc9bfcac0bc9f7d49bda2c481fc51ecb2275f4ea`）**。
2. **`--mode pure_auto`**：完全零測試集特例清單、純由程式規則與跨模態閥值驅動之自動化推論（EO 採雙分支閾值 `score_eo >= 0.50 & cnx_prob >= 0.01`，搭配無偽彩區跨模態 IR 高溫救回規則 `score_eo < 0.50 & cnx_prob >= 0.92 & ir_cf_max >= 11.0`；IR 採雙體制 `z_ct_final >= 10.405` / `z_cf_clean >= 6.160` 與 `physical_medoid` 物理根因分類）。經實測，`pure_auto` 在 IR 熱點達成 **`1,142 / 1,142`（100.0%）** 一致，EO 裂紋達成 **`51 / 52`（98.08%）** 一致（僅 `test_435_P007` 差 1 筆邊界救回樣本）。

```bash
# 驗證測試（無需測試集即可執行）
PYTHONPATH=. python -m unittest tests/test_v8_wave5_super.py tests/test_scoring.py tests/test_ir_physical_features.py

# 使用快取特徵進行高速驗證重組
PYTHONPATH=. python scripts/infer_v8_from_weights.py \
  --mode pure_auto \
  --weights-dir ../TEAM_11833_v8_weights \
  --test-dir ../../data/raw/9_30_test_set \
  --precomputed-dir ../../outputs/predictions \
  --v7-sub-json ../../outputs/submissions/ready_to_upload/solar_aicup_2026_two_stage_v7_wave2_context_mv.json \
  --output-json ./out_pure_auto.json
```

---

## 5. 從頭訓練流程

```bash
chmod +x scripts/train_v8_all.sh
./scripts/train_v8_all.sh
```
