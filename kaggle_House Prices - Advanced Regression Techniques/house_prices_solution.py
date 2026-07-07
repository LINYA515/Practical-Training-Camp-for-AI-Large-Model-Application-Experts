#!/usr/bin/env python
"""
Kaggle House Prices — CPU Baseline
评估指标: Root Mean Squared Logarithmic Error (RMSLE)
"""
import numpy as np, pandas as pd
from scipy.stats import skew; from scipy.special import boxcox1p
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor; from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error

# ===================== 1. 数据加载 =====================
train = pd.read_csv("train.csv"); test = pd.read_csv("test.csv")
train_id, test_id = train["Id"].copy(), test["Id"].copy()
ntrain = train.shape[0]; y = train["SalePrice"]
all_data = pd.concat([train, test], axis=0, ignore_index=True)
all_data.drop("Id", axis=1, inplace=True)
y_all = all_data["SalePrice"].copy(); all_data.drop("SalePrice", axis=1, inplace=True)

# ===================== 2. 特征工程 =====================
# 缺失值
for c in ["PoolQC","MiscFeature","Alley","Fence","FireplaceQu","GarageType","GarageFinish",
          "GarageQual","GarageCond","BsmtQual","BsmtCond","BsmtExposure","BsmtFinType1","BsmtFinType2"]:
    if c in all_data.columns: all_data[c] = all_data[c].fillna("None")
if "GarageYrBlt" in all_data.columns: all_data["GarageYrBlt"] = all_data["GarageYrBlt"].fillna(0)
for c in ["MSZoning","Utilities","Exterior1st","Exterior2nd","MasVnrType","KitchenQual","Functional","SaleType","Electrical"]:
    if c in all_data.columns: all_data[c] = all_data[c].fillna(all_data[c].mode()[0])
if "LotFrontage" in all_data.columns:
    all_data["LotFrontage"] = all_data.groupby("Neighborhood")["LotFrontage"].transform(lambda x: x.fillna(x.median()))
    all_data["LotFrontage"] = all_data["LotFrontage"].fillna(all_data["LotFrontage"].median())
for c in ["MasVnrArea","BsmtFinSF1","BsmtFinSF2","BsmtUnfSF","TotalBsmtSF","BsmtFullBath","BsmtHalfBath","GarageCars","GarageArea"]:
    if c in all_data.columns: all_data[c] = all_data[c].fillna(0)
all_data["MSSubClass"] = all_data["MSSubClass"].astype(str); all_data = all_data.fillna(0)

# 有序编码
qmap = {"Ex":5,"Gd":4,"TA":3,"Fa":2,"Po":1,"None":0}
for c in ["ExterQual","ExterCond","BsmtQual","BsmtCond","HeatingQC","KitchenQual","FireplaceQu","GarageQual","GarageCond","PoolQC"]:
    if c in all_data.columns: all_data[c] = all_data[c].map(qmap).fillna(0)
if "BsmtExposure" in all_data.columns: all_data["BsmtExposure"] = all_data["BsmtExposure"].map({"Gd":4,"Av":3,"Mn":2,"No":1,"None":0}).fillna(0)
for c in ["BsmtFinType1","BsmtFinType2"]:
    if c in all_data.columns: all_data[c] = all_data[c].map({"GLQ":6,"ALQ":5,"BLQ":4,"Rec":3,"LwQ":2,"Unf":1,"None":0}).fillna(0)
if "GarageFinish" in all_data.columns: all_data["GarageFinish"] = all_data["GarageFinish"].map({"Fin":3,"RFn":2,"Unf":1,"None":0}).fillna(0)
if "Fence" in all_data.columns: all_data["Fence"] = all_data["Fence"].map({"GdPrv":4,"MnPrv":3,"GdWo":2,"MnWw":1,"None":0}).fillna(0)

# 新特征
all_data["TotalSF"] = all_data["TotalBsmtSF"]+all_data["1stFlrSF"]+all_data["2ndFlrSF"]
all_data["TotalBath"] = all_data["FullBath"]+0.5*all_data["HalfBath"]+all_data["BsmtFullBath"]+0.5*all_data["BsmtHalfBath"]
all_data["HouseAge"] = all_data["YrSold"]-all_data["YearBuilt"]
all_data["RemodAge"] = all_data["YrSold"]-all_data["YearRemodAdd"]
all_data["GarageAge"] = (all_data["YrSold"]-all_data["GarageYrBlt"]).clip(lower=0)
all_data["HasRemod"] = (all_data["YearRemodAdd"]!=all_data["YearBuilt"]).astype(int)
for n,c in [("HasPool","PoolArea"),("Has2ndFloor","2ndFlrSF"),("HasGarage","GarageArea"),
            ("HasBsmt","TotalBsmtSF"),("HasFireplace","Fireplaces")]:
    all_data[n] = (all_data[c]>0).astype(int)
all_data["LotArea_OQ"] = all_data["LotArea"]*all_data["OverallQual"]
all_data["GrLivArea_OQ"] = all_data["GrLivArea"]*all_data["OverallQual"]
all_data["TotalSF_OQ"] = all_data["TotalSF"]*all_data["OverallQual"]
all_data["OQ_Sq"] = all_data["OverallQual"]**2
all_data["TotalQuality"] = all_data["OverallQual"]+all_data["ExterQual"]+all_data["KitchenQual"]+all_data["HeatingQC"]+all_data["BsmtQual"]

# Neighborhood 目标编码
yl = y_all[:ntrain]; ntr = all_data["Neighborhood"][:ntrain]; nte = all_data["Neighborhood"][ntrain:]
kf2 = KFold(5, shuffle=True, random_state=42); ne = np.zeros(ntrain)
for ti, vi in kf2.split(ntr):
    gm = yl.iloc[ti].mean(); nm = yl.iloc[ti].groupby(ntr.iloc[ti]).mean()
    ne[vi] = ntr.iloc[vi].map(nm).fillna(gm)
all_data["Neighborhood_Med"] = np.concatenate([ne, nte.map(yl.groupby(ntr).mean()).fillna(yl.mean()).values])

# Box-Cox + One-Hot
nf = all_data.select_dtypes(include=[np.number]).columns.tolist()
sk = all_data[nf].apply(lambda x: skew(x.dropna())).sort_values(ascending=False)
for f in sk[abs(sk)>0.5].index: all_data[f] = boxcox1p(all_data[f].clip(lower=0)+1, 0.15)
all_data = pd.get_dummies(all_data, dummy_na=False)

train_df = all_data[:ntrain].copy(); test_df = all_data[ntrain:].copy()
scaler = StandardScaler(); X = scaler.fit_transform(train_df); X_test = scaler.transform(test_df)
y_log = np.log1p(y)

# ===================== 3. 模型训练 (10 折 CV) =====================
kf = KFold(n_splits=10, shuffle=True, random_state=42)
models, cv_scores = {}, {}

for name, m in [
    ("Ridge", Ridge(alpha=10, random_state=42)),
    ("Lasso", Lasso(alpha=0.0003, max_iter=200000, random_state=42)),
    ("EN", ElasticNet(alpha=0.0003, l1_ratio=0.85, max_iter=200000, random_state=42)),
    ("KR", KernelRidge(alpha=0.2, kernel="polynomial", degree=2, coef0=2.5)),
    ("RF", RandomForestRegressor(n_estimators=500, max_depth=15, min_samples_leaf=3, n_jobs=-1, random_state=42)),
    ("GBR", GradientBoostingRegressor(n_estimators=500, learning_rate=0.02, max_depth=4, subsample=0.8, random_state=42)),
    ("XGB", XGBRegressor(n_estimators=1000, learning_rate=0.01, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=42)),
    ("LGB", LGBMRegressor(n_estimators=1000, learning_rate=0.01, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=42)),
]:
    s = np.sqrt(-cross_val_score(m, X, y_log, cv=kf, scoring="neg_mean_squared_error"))
    print(f"{name:8s}  CV: {s.mean():.6f} (+/-{s.std():.6f})")
    m.fit(X, y_log); models[name] = m; cv_scores[name] = s.mean()

# ===================== 4. 加权集成 & 提交 =====================
wsum = sum(1/s for s in cv_scores.values())
weights = {n: 1/s/wsum for n, s in cv_scores.items()}
print("\nEnsemble weights:")
for n, w in sorted(weights.items(), key=lambda x: -x[1]): print(f"  {n:8s}: {w:.4f}")

final = np.sum([weights[n]*models[n].predict(X_test) for n in models], axis=0)
final_pred = np.maximum(np.expm1(final), 0)
pd.DataFrame({"Id": test_id, "SalePrice": final_pred}).to_csv("submission.csv", index=False)
print(f"\nsubmission.csv saved | Range: {final_pred.min():.0f}~{final_pred.max():.0f}")

# 提交
import subprocess
subprocess.run(["kaggle","competitions","submit","-c","house-prices-advanced-regression-techniques",
                "-f","submission.csv","-m","CPU-Baseline: 8-model weighted ensemble"], shell=True)
