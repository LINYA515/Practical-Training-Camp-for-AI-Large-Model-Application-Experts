"""测试GPU环境和模型加载"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from train_predict import Config, MultiTaskClassifier
import torch

config = Config()
config.model_name = 'microsoft/deberta-v3-large'
print(f'Device: {config.device}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB')

model = MultiTaskClassifier(config)
model.to(config.device)
total = sum(p.numel() for p in model.parameters())
print(f'Parameters: {total/1e6:.1f}M')

# 测试前向
dummy_input = torch.randint(0, 1000, (2, 512)).to(config.device)
dummy_mask = torch.ones(2, 512).to(config.device)
d, s = model(dummy_input, dummy_mask)
print(f'Detect shape: {d.shape}, Source shape: {s.shape}')
print('All OK - model loaded successfully')
