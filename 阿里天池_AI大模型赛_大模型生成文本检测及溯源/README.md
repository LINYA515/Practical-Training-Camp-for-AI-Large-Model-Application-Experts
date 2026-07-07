# CCKS2026 — 大模型生成文本检测及溯源

**目录:** `阿里天池_AI大模型赛_大模型生成文本检测及溯源/`

## 🏆 排名: 46 / 345

CCKS2026 评测任务六：大模型生成文本检测及溯源。

## 项目说明

使用 RoBERTa 系列模型进行大模型生成文本的二分类检测与溯源分析。

- **模型:** distilroberta-base → roberta-large
- **优化策略:** R-Drop, Focal Loss, EMA
- **训练框架:** PyTorch + Transformers

## 文件结构

| 文件 | 说明 |
|------|------|
| `train_predict.py` / `train_predict_v2.py` | 训练与预测脚本 |
| `predict_only.py` | 仅推理脚本 |
| `connect_server.py` 等 | 远程服务器部署脚本 |
| `output/best_model/` | 模型权重（已通过.gitignore排除大文件） |
| `TRAINING_LOG.md` | 训练日志与实验记录 |

## 环境

- Python 3.10+
- PyTorch 2.x
- transformers 4.48.3
- scikit-learn, tqdm

> ⚠️ 注意：连接远程服务器的脚本中的密码已脱敏替换为 `YOUR_PASSWORD`，使用前请替换为实际凭据或改用环境变量。
