# CCKS2026 训练日志 — 2026-05-24

## 当前状态

### 服务器
- 地址: ssh -p PORT root@YOUR_SERVER_IP (密码: YOUR_PASSWORD)
- GPU: RTX PRO 6000 Blackwell (96GB)
- 正在运行: roberta-large + R-Drop + FocalLoss + EMA, 8 epochs, batch=32, max_len=768
- 预计完成: 约1.5小时
- 工作目录: /root/autodl-tmp/ccks2026/
- 监控命令: `tail -f /root/autodl-tmp/ccks2026/train.log`

### 已完成结果
- distilroberta-base: score=0.9414 (detect=0.9628, source=0.8558, epoch4)
- 提交文件: submit.jsonl (已下载到本地)

### 优化后预期
- roberta-large + R-Drop + FocalLoss + EMA → 预计 score ~0.96+

## 关键文件

| 文件 | 路径 |
|------|------|
| 训练脚本(优化版) | train_predict.py |
| 提交文件 | submit.jsonl |
| 远程脚本 | s.py (paramiko连接服务器) |
| 模型 | output/best_model/ |

## 环境
- 本地: python.exe (conda env), RTX 4070 Laptop (8GB)
- 代理: 127.0.0.1:7897
- HF镜像: https://hf-mirror.com

## 注意事项
- 服务器 HF 缓存已清理，重新下载 roberta-large
- 训练输出 → train.log, 结果 → submit.jsonl
- 服务器用完记得关机（不扣费）
