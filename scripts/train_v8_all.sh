#!/usr/bin/env bash
# Sequential training pipeline for AI CUP 2026 TEAM_11833 (CPGicecream) - v8 (Wave-5 Super)
# Assumes active Python virtualenv with dependencies from requirements.txt
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-.}"

echo "[1/5] Preparing Stage-1 EO/IR multi-fold YOLO datasets..."
python -m solar_workflow.run_stage1_module_seg --prepare-only || true

echo "[2/5] Training Stage-1 EO & IR models (yolo11m-seg, yolo11s-seg, yolo26s-seg)..."
python -m solar_workflow.run_wave5_stage1_eo --no-skip --batch 2 --device 0
python -m solar_workflow.run_wave5_stage1_ir --no-skip --device 0

echo "[3/5] Preparing & training Stage-2 IR Round-1 (5ch context, 3 arch x 3 folds = 9 models)..."
python -m solar_workflow.prepare_wave2_ir_context
python -m solar_workflow.run_wave2_ir_context_cls --force

echo "[4/5] Preparing OOC pseudo-labels & training Stage-2 IR Round-2 (6ch adapt, 9 models)..."
python -m solar_workflow.prepare_wave3_ir_round2
python -m solar_workflow.run_wave3_ir_round2_adapt --force

echo "[5/5] Training Stage-2 EO branches & assembling v8..."
python -m solar_workflow.prepare_wave4_eo_context
python -m solar_workflow.run_wave4_eo_context_cls --archs convnext_small --splits F0 F1 F2 full
python -m solar_workflow.score_wave5_ir_with_wave3
python -m solar_workflow.run_stage3_v8_wave5_super
