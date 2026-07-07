# Kaggle House Prices — Advanced Regression Techniques

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-CUDA-00BFFF)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6-32CD32)](https://lightgbm.readthedocs.io/)
[![GPU](https://img.shields.io/badge/GPU-RTX%204090-76B900?logo=nvidia)](https://www.nvidia.com/)
[![Score](https://img.shields.io/badge/Public%20Score-0.11930-success)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
[![Rank](https://img.shields.io/badge/Rank-272%2F5292-blue)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

> **Kaggle Getting Started 竞赛** — 基于 Ames 住宅数据集预测房屋售价。
> 评估指标：**Root Mean Squared Logarithmic Error (RMSLE)**

---

## 📊 成绩

| 版本 | 模型 | 得分 | 排名 |
|------|------|------|------|
| 🥈 **GPU 完整版** | XGBoost CUDA + LightGBM + PyTorch NN + 10-model ensemble | **0.11930** | 272 / 5292 |
| 🥉 GPU 加速版 | XGBoost CUDA + LightGBM + 9-model ensemble | 0.12175 | — |
| — CPU 基线版 | 8-model weighted ensemble | 0.12175 | — |

---

## 🗂 项目结构

```
kaggle-house-prices-advanced-regression/
├── house_prices_solution.ipynb    # Jupyter Notebook（完整流程 + 注释）
├── house_prices_solution.py       # CPU 基线版（8 模型集成）
├── house_prices_v2.py             # GPU 加速版（XGBoost CUDA + LightGBM GPU）
├── run.py                         # 服务器完整版（含 PyTorch NN, RTX 4090）
├── .gitignore                     # Git 忽略规则
└── README.md                      # 本文件
```

> ⚠️ 数据文件（`train.csv` / `test.csv`）需从 Kaggle 下载后放入同目录。

---

## 🚀 快速开始

### 1. 获取数据

```bash
kaggle competitions download -c house-prices-advanced-regression-techniques
unzip house-prices-advanced-regression-techniques.zip
```

### 2. 安装依赖

```bash
pip install pandas numpy scipy scikit-learn xgboost lightgbm torch
```

### 3. 运行

```bash
# CPU 基线版（无需 GPU）
python house_prices_solution.py

# GPU 加速版（需要 CUDA GPU）
python house_prices_v2.py

# 服务器完整版（需要 CUDA GPU + 较大显存）
python run.py
```

---

## 🧠 技术方案

### 特征工程

| 类别 | 方法 |
|------|------|
| 缺失值处理 | 语义填充（NA→None / mode / median / 0） |
| 有序编码 | 质量评级映射（Ex=5 → Po=1） |
| 新特征 | TotalSF, HouseAge, 交互项, 平方项, 布尔特征等 15+ |
| 目标编码 | Neighborhood 5 折交叉目标编码 |
| 分布变换 | Box-Cox（λ=0.15）处理偏态特征 |
| 编码 | One-Hot 编码所有分类变量 → ~275 维特征 |

### 模型池

| 模型 | 类型 | 加速 |
|------|------|------|
| Ridge | 线性 | CPU |
| Lasso | 线性 | CPU |
| ElasticNet | 线性 | CPU |
| KernelRidge | 核方法 | CPU |
| RandomForest | 树集成 | CPU (n_jobs=-1) |
| GradientBoosting | 树集成 | CPU |
| ExtraTrees | 树集成 | CPU (n_jobs=-1) |
| **XGBoost** | GBDT | **CUDA GPU** |
| **LightGBM** | GBDT | GPU / CPU |
| **PyTorch NN** | 神经网络 | **CUDA GPU** |

### 集成策略

**加权平均**：每个模型的权重 = 1 / CV_RMSE（归一化后）

$$
w_i = \frac{1/\text{RMSE}_i}{\sum_j 1/\text{RMSE}_j}
$$

### PyTorch 神经网络

```
Linear(dim→512) → BatchNorm → GELU → Dropout(0.25)
Linear(512→256) → BatchNorm → GELU → Dropout(0.25)
Linear(256→128) → BatchNorm → GELU → Dropout(0.15)
Linear(128→64)  → GELU → Dropout(0.1)
Linear(64→1)
```

- 优化器：AdamW (lr=1e-3, weight_decay=1e-4)
- 调度器：CosineAnnealingWarmRestarts
- 早停：patience=40
- 训练：10 折 CV

---

## 📈 典型输出

```
--- XGBoost CUDA ---
  CV: 0.122948 (+/-0.018911) [17s]
--- LightGBM ---
  CV: 0.121981 (+/-0.017937) [7s]
--- Ridge ---
  CV: 0.126140 [0s]
--- Lasso ---
  CV: 0.123393 [3s]
--- EN ---
  CV: 0.123544 [2s]
--- KR ---
  CV: 0.133444 [1s]
--- RF ---
  CV: 0.136072 [8s]
--- GBR ---
  CV: 0.120048 [53s]
--- ET ---
  CV: 0.130273 [8s]

Ensemble weights:
  GBR     : w=0.256  cv=0.120048
  LGB     : w=0.251  cv=0.121981
  Lasso   : w=0.249  cv=0.123393
  EN      : w=0.248  cv=0.123544
  XGB     : w=0.250  cv=0.122948
  Ridge   : w=0.243  cv=0.126140
  ...

submission.csv saved | Range: 43916~516399
```

---

## 📊 提交到 Kaggle

```bash
kaggle competitions submit \
  -c house-prices-advanced-regression-techniques \
  -f submission.csv \
  -m "Your submission message"
```

---

## 📄 License

MIT License

---

## 🔗 相关链接

- [Kaggle 竞赛页面](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- [数据说明 (data_description.txt)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
- [Ames Housing Dataset 论文](http://jse.amstat.org/v19n3/decock.pdf)
