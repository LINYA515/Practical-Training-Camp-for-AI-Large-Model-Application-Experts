#!/usr/bin/env python
"""
Kaggle House Prices — 服务器完整版 (RTX 4090)
XGBoost CUDA + LightGBM + PyTorch NN + 10模型加权集成
"""
import os; os.environ["OMP_NUM_THREADS"] = "8"
import time, numpy as np, pandas as pd
from scipy.stats import skew; from scipy.special import boxcox1p
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import KFold; from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
import xgboost as xgb, lightgbm as lgb
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda")
print(f"GPU: {torch.cuda.get_device_name(0)}  VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

# ===================== 1. 数据加载 =====================
train = pd.read_csv("train.csv"); test = pd.read_csv("test.csv")
train_id, test_id = train["Id"].copy(), test["Id"].copy()
ntrain = train.shape[0]; y = train["SalePrice"]
all_data = pd.concat([train, test], axis=0, ignore_index=True)
all_data.drop("Id", axis=1, inplace=True)
y_all = all_data["SalePrice"].copy(); all_data.drop("SalePrice", axis=1, inplace=True)

# ===================== 2. 特征工程 =====================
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

qmap = {"Ex":5,"Gd":4,"TA":3,"Fa":2,"Po":1,"None":0}
for c in ["ExterQual","ExterCond","BsmtQual","BsmtCond","HeatingQC","KitchenQual","FireplaceQu","GarageQual","GarageCond","PoolQC"]:
    if c in all_data.columns: all_data[c] = all_data[c].map(qmap).fillna(0)
if "BsmtExposure" in all_data.columns: all_data["BsmtExposure"] = all_data["BsmtExposure"].map({"Gd":4,"Av":3,"Mn":2,"No":1,"None":0}).fillna(0)
for c in ["BsmtFinType1","BsmtFinType2"]:
    if c in all_data.columns: all_data[c] = all_data[c].map({"GLQ":6,"ALQ":5,"BLQ":4,"Rec":3,"LwQ":2,"Unf":1,"None":0}).fillna(0)
if "GarageFinish" in all_data.columns: all_data["GarageFinish"] = all_data["GarageFinish"].map({"Fin":3,"RFn":2,"Unf":1,"None":0}).fillna(0)
if "Fence" in all_data.columns: all_data["Fence"] = all_data["Fence"].map({"GdPrv":4,"MnPrv":3,"GdWo":2,"MnWw":1,"None":0}).fillna(0)

all_data["TotalSF"] = all_data["TotalBsmtSF"]+all_data["1stFlrSF"]+all_data["2ndFlrSF"]
all_data["TotalBath"] = all_data["FullBath"]+0.5*all_data["HalfBath"]+all_data["BsmtFullBath"]+0.5*all_data["BsmtHalfBath"]
all_data["HouseAge"] = all_data["YrSold"]-all_data["YearBuilt"]
all_data["RemodAge"] = all_data["YrSold"]-all_data["YearRemodAdd"]
all_data["GarageAge"] = (all_data["YrSold"]-all_data["GarageYrBlt"]).clip(lower=0)
for n,c1,c2 in [("HasRemod","YearRemodAdd","YearBuilt"),("IsNew","YearBuilt","YrSold")]:
    all_data[n] = (all_data[c1]!=all_data[c2]).astype(int)
for n,c in [("HasPool","PoolArea"),("Has2ndFloor","2ndFlrSF"),("HasGarage","GarageArea"),
            ("HasBsmt","TotalBsmtSF"),("HasFireplace","Fireplaces"),("HasMasVnr","MasVnrArea")]:
    all_data[n] = (all_data[c]>0).astype(int)
all_data["LotArea_OQ"] = all_data["LotArea"]*all_data["OverallQual"]
all_data["GrLivArea_OQ"] = all_data["GrLivArea"]*all_data["OverallQual"]
all_data["TotalSF_OQ"] = all_data["TotalSF"]*all_data["OverallQual"]
all_data["GarageArea_OQ"] = all_data["GarageArea"]*all_data["OverallQual"]
all_data["TotalBsmtSF_OQ"] = all_data["TotalBsmtSF"]*all_data["OverallQual"]
all_data["OQ_Sq"] = all_data["OverallQual"]**2; all_data["GrLivArea_Sq"] = all_data["GrLivArea"]**2
all_data["TotalQuality"] = all_data["OverallQual"]+all_data["ExterQual"]+all_data["KitchenQual"]+all_data["HeatingQC"]+all_data["BsmtQual"]

yl = y_all[:ntrain]; ntr = all_data["Neighborhood"][:ntrain]; nte = all_data["Neighborhood"][ntrain:]
kf2 = KFold(5, shuffle=True, random_state=42); ne = np.zeros(ntrain)
for ti, vi in kf2.split(ntr):
    gm = yl.iloc[ti].mean(); nm = yl.iloc[ti].groupby(ntr.iloc[ti]).mean()
    ne[vi] = ntr.iloc[vi].map(nm).fillna(gm)
all_data["Neighborhood_Med"] = np.concatenate([ne, nte.map(yl.groupby(ntr).mean()).fillna(yl.mean()).values])

nf = all_data.select_dtypes(include=[np.number]).columns.tolist()
sk = all_data[nf].apply(lambda x: skew(x.dropna())).sort_values(ascending=False)
for f in sk[abs(sk)>0.5].index: all_data[f] = boxcox1p(all_data[f].clip(lower=0)+1, 0.15)
all_data = pd.get_dummies(all_data, dummy_na=False)
print(f"Features: {all_data.shape[1]}")

train_df = all_data[:ntrain].copy(); test_df = all_data[ntrain:].copy()
scaler = RobustScaler(); X = scaler.fit_transform(train_df); X_test = scaler.transform(test_df)
y_log = np.log1p(y); print(f"X: {X.shape}  X_test: {X_test.shape}")

# ===================== 3. CV 工具 =====================
NFOLDS = 10; kf = KFold(n_splits=NFOLDS, shuffle=True, random_state=42)

def cv_rmse(model, X, y):
    s = []
    for tr, va in kf.split(X):
        m = model.__class__(**{k:v for k,v in model.get_params().items()
                                if not (k=="device" and isinstance(v,str))})
        m.fit(X[tr], y[tr]); s.append(np.sqrt(mean_squared_error(y[va], m.predict(X[va]))))
    return np.array(s)

# ===================== 4. GPU 模型 =====================
models, cv_scores = {}, {}

print("--- XGBoost CUDA ---"); t0 = time.time()
m = xgb.XGBRegressor(n_estimators=3000, max_depth=3, learning_rate=0.008, subsample=0.88,
    colsample_bytree=0.87, min_child_weight=4, gamma=0.002, reg_alpha=1.37, reg_lambda=0.17,
    device="cuda", random_state=42, verbosity=0)
s = cv_rmse(m, X, y_log); print(f"  CV: {s.mean():.6f} ({time.time()-t0:.0f}s)")
m.fit(X, y_log); models["XGB"] = m; cv_scores["XGB"] = s.mean()

print("--- LightGBM ---"); t0 = time.time()
m = lgb.LGBMRegressor(n_estimators=2300, max_depth=3, learning_rate=0.047, subsample=0.93,
    colsample_bytree=0.68, min_child_samples=13, num_leaves=149, reg_alpha=0.37, reg_lambda=0.61,
    verbose=-1, random_state=42, n_jobs=-1)
s = cv_rmse(m, X, y_log); print(f"  CV: {s.mean():.6f} ({time.time()-t0:.0f}s)")
m.fit(X, y_log); models["LGB"] = m; cv_scores["LGB"] = s.mean()

# ===================== 5. CPU 模型 =====================
for name, m in [
    ("Ridge", Ridge(alpha=10, random_state=42)),
    ("Lasso", Lasso(alpha=0.0003, max_iter=200000, random_state=42)),
    ("EN", ElasticNet(alpha=0.0003, l1_ratio=0.85, max_iter=200000, random_state=42)),
    ("KR", KernelRidge(alpha=0.2, kernel="polynomial", degree=2, coef0=2.5)),
    ("RF", RandomForestRegressor(n_estimators=500, max_depth=15, min_samples_leaf=3, n_jobs=-1, random_state=42)),
    ("GBR", GradientBoostingRegressor(n_estimators=500, learning_rate=0.02, max_depth=4, subsample=0.8, random_state=42)),
    ("ET", ExtraTreesRegressor(n_estimators=500, max_depth=15, min_samples_leaf=3, n_jobs=-1, random_state=42)),
]:
    print(f"--- {name} ---"); t0 = time.time()
    s = cv_rmse(m, X, y_log); print(f"  CV: {s.mean():.6f} ({time.time()-t0:.0f}s)")
    m.fit(X, y_log); models[name] = m; cv_scores[name] = s.mean()

# ===================== 6. PyTorch NN =====================
print("--- PyTorch NN GPU ---")
class HouseNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim,512),nn.BatchNorm1d(512),nn.GELU(),nn.Dropout(0.25),
            nn.Linear(512,256),nn.BatchNorm1d(256),nn.GELU(),nn.Dropout(0.25),
            nn.Linear(256,128),nn.BatchNorm1d(128),nn.GELU(),nn.Dropout(0.15),
            nn.Linear(128,64),nn.GELU(),nn.Dropout(0.1),
            nn.Linear(64,1))
    def forward(self, x): return self.net(x).squeeze()

def train_nn(Xtr, ytr, Xv, yv, dim):
    model = HouseNet(dim).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=50, T_mult=2)
    crit = nn.MSELoss()
    Xtr_t = torch.FloatTensor(Xtr).to(DEVICE)
    ytr_t = torch.FloatTensor(np.asarray(ytr, dtype=np.float32)).to(DEVICE)
    Xv_t = torch.FloatTensor(Xv).to(DEVICE)
    yv_t = torch.FloatTensor(np.asarray(yv, dtype=np.float32)).to(DEVICE)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=128, shuffle=True)
    best, best_state, no_imp = float('inf'), None, 0
    for ep in range(200):
        model.train()
        for bx, by in loader:
            opt.zero_grad(); crit(model(bx), by).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad(): vl = crit(model(Xv_t), yv_t).item()
        sch.step()
        if vl < best: best, best_state, no_imp = vl, model.state_dict(), 0
        else: no_imp += 1
        if no_imp >= 40: break
    model.load_state_dict(best_state); return model

nn_oof = np.zeros(ntrain); nn_test = np.zeros(X_test.shape[0]); t0 = time.time()
for i, (tr, va) in enumerate(kf.split(X)):
    print(f"  Fold {i+1}/{NFOLDS}...", end=" ", flush=True)
    m = train_nn(X[tr], y_log[tr], X[va], y_log[va], X.shape[1]); m.eval()
    with torch.no_grad():
        nn_oof[va] = m(torch.FloatTensor(X[va]).to(DEVICE)).cpu().numpy()
        nn_test += m(torch.FloatTensor(X_test).to(DEVICE)).cpu().numpy().ravel() / NFOLDS
    print("done")
nn_score = np.sqrt(mean_squared_error(y_log, nn_oof))
print(f"  NN CV: {nn_score:.6f} ({time.time()-t0:.0f}s)")

# ===================== 7. 加权集成 & 提交 =====================
print("\n--- Weighted Ensemble ---")
w_map = {**cv_scores, "NN": nn_score}
wsum = sum(1/s for s in w_map.values())
weights = {n: 1/s/wsum for n, s in w_map.items()}
for n, w in sorted(weights.items(), key=lambda x: -x[1]):
    print(f"  {n:8s}: w={w:.4f}  cv={w_map[n]:.6f}")

final = np.zeros(X_test.shape[0])
for n, m in models.items(): final += weights[n] * m.predict(X_test)
final += weights["NN"] * nn_test
final_pred = np.maximum(np.expm1(final), 0)

pd.DataFrame({"Id": test_id, "SalePrice": final_pred}).to_csv("submission.csv", index=False)
print(f"\nsubmission.csv saved | Range: {final_pred.min():.0f}~{final_pred.max():.0f}")

import subprocess
subprocess.run("kaggle competitions submit -c house-prices-advanced-regression-techniques "
               "-f submission.csv -m 'GPU-RTX4090: XGBoost+LGBM+PyTorchNN+10model-ensemble'", shell=True)
