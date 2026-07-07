"""验证GPU环境的完整测试"""
import os, sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
sys.path.insert(0, '.')

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")

from train_predict import Config, MultiTaskClassifier

config = Config()
config.model_name = 'microsoft/deberta-v3-large'

model = MultiTaskClassifier(config)
model.to(config.device)
total = sum(p.numel() for p in model.parameters())
print(f"Model params: {total/1e6:.1f}M")

# Test forward pass
dummy_input = torch.randint(0, 1000, (2, 512)).to(config.device)
dummy_mask = torch.ones(2, 512).to(config.device)
with torch.no_grad():
    d, s = model(dummy_input, dummy_mask)
print(f"Forward pass OK: detect={d.shape}, source={s.shape}")

# Test memory
mem = torch.cuda.memory_allocated() / 1024**3
print(f"GPU memory used: {mem:.2f} GB")
print("All checks passed!")
