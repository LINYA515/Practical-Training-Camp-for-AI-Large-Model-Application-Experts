# AI大模型应用专家实训营 — 项目合集

本仓库汇集了在「AI大模型应用专家实训营」期间完成的项目，涵盖大模型安全攻防、文本检测与溯源、机器学习竞赛等多个方向。

---

## 项目列表

### 1. OpenClaw Security Attack‑Defense Challenge @ IJCAI 2026

本项目在仿真环境下评估智能体对不可信输入的处理能力，涉及智能家居、电商和办公场景。公开版仅保留赛题概述与评测结果。

- **排名: 73 / 258**

---

### 2. CCKS2026 大模型生成文本检测及溯源

**目录:** `阿里天池_AI大模型赛_大模型生成文本检测及溯源/`

CCKS2026 评测任务：大模型生成文本检测与溯源。

- **排名: 46 / 345**
- 使用 RoBERTa 系列模型进行文本二分类检测
- 集成 R-Drop、Focal Loss、EMA 等优化策略
- 支持模型：distilroberta-base、roberta-large
- 包含完整的训练、预测、部署脚本

---

### 3. Kaggle: House Prices — Advanced Regression Techniques

**目录:** `kaggle_House Prices - Advanced Regression Techniques/`

Kaggle 经典房价预测竞赛。

- 特征工程：数值/类别特征处理、缺失值填充、偏度修正
- 模型集成：XGBoost、LightGBM、CatBoost、Ridge 等多模型 Stacking
- Leaderboard: **Top 5.1%** (272/5292)

---

### 4. Kaggle: ROGII — Wellbore Geology Prediction

**目录:** `kaggle_ROGII - Wellbore Geology Prediction/`

Kaggle 钻井地质预测竞赛。

- 基于 SP45 测井数据的岩性分类
- 改进 v8 版本，集成预训练模型
- XGBoost / 深度学习混合方法

---

## 使用说明

各项目均有独立的说明文档或 Notebook，详情请进入对应目录查看。

### 环境要求

- Python 3.10+
- PyTorch（AI大模型项目）
- scikit-learn、XGBoost、LightGBM、CatBoost（Kaggle项目）

### 快速开始

```bash
# 克隆仓库
git clone https://github.com/LINYA515/Practical-Training-Camp-for-AI-Large-Model-Application-Experts.git
cd Practical-Training-Camp-for-AI-Large-Model-Application-Experts

# 进入具体项目目录查看详情
```

---

## 脱敏说明

为保护隐私安全，本仓库已对以下信息进行脱敏处理：
- SSH 服务器密码 → `YOUR_PASSWORD`
- Kaggle API 密钥 → `YOUR_KAGGLE_API_KEY`
- 个人本地路径 → 替换为相对路径或占位符

在 Kaggle 发布前，请将 kernel-metadata.json 中的 YOUR_KAGGLE_USERNAME 替换为自己的用户名。
