#!/usr/bin/env python3
"""
快速测试 train_predict_v2.py 的可运行性
- 小模型 (distilroberta-base, 82M)
- 小数据集 (debug mode, 3000 样本)
- 短序列 (max_length=256)
- 少 epoch (3)
"""
import os, sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("=== 测试环境 ===")
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

# 导入配置并覆盖
print("\n=== 覆盖配置 ===")
from train_predict_v2 import Config, set_seed, config

config.debug = True
config.debug_samples = 2000
config.model_name = "distilroberta-base"
config.max_length = 256
config.num_epochs = 3
config.batch_size = 8
config.grad_accum = 1
config.early_stop_patience = 2
config.use_awp = True
config.tta_samples = 2
config.scl_weight = 0.1
config.output_dir = "output_v2_test"
config.submit_path = "submit_v2_test.jsonl"
config.num_workers = 0

print(f"Model: {config.model_name}")
print(f"Batch: {config.batch_size}, Epochs: {config.num_epochs}")
print(f"MaxLen: {config.max_length}, AWP: {config.use_awp}")
print(f"Device: {config.device}")

# 运行训练
print("\n=== 开始训练 ===")
from train_predict_v2 import train
score = train()
print(f"\n=== 完成: best_score={score:.4f} ===")

# 检查输出
import json
if os.path.exists(config.submit_path):
    with open(config.submit_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    print(f"Submit: {len(lines)} predictions")
    if lines:
        print(f"Sample: {json.loads(lines[0])}")
