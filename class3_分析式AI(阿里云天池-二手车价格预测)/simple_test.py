import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split

# 设置列名
column_names = [
    'SaleID', 'name', 'regDate', 'model', 'brand', 'bodyType', 'fuelType', 
    'gearbox', 'power', 'kilometer', 'notRepairedDamage', 'regionCode', 
    'seller', 'offerType', 'creatDate', 'price', 'v_0', 'v_1', 'v_2', 'v_3',
    'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14'
]

test_column_names = [
    'SaleID', 'name', 'regDate', 'model', 'brand', 'bodyType', 'fuelType', 
    'gearbox', 'power', 'kilometer', 'notRepairedDamage', 'regionCode', 
    'seller', 'offerType', 'creatDate', 'v_0', 'v_1', 'v_2', 'v_3',
    'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14'
]

print("正在加载训练集...")
train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', names=column_names, header=0)
print(f"训练集形状: {train_df.shape}")

print("正在加载测试集...")
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=r'\s+', names=test_column_names, header=0)
print(f"测试集形状: {test_df.shape}")

# 准备特征
features = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'power', 'kilometer', 
            'notRepairedDamage', 'regionCode', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 
            'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14']

X = train_df[features]
y = train_df['price']
X_test = test_df[features]
test_SaleID = test_df['SaleID']

# 处理缺失值
X = X.fillna(-1)
X_test = X_test.fillna(-1)

# 转换为数值类型
X = X.apply(pd.to_numeric, errors='coerce').fillna(-1)
X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(-1)

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"训练集大小: {X_train.shape[0]}")
print(f"验证集大小: {X_val.shape[0]}")

# 创建DMatrix
dtrain = xgb.DMatrix(X_train, label=y_train)
dval = xgb.DMatrix(X_val, label=y_val)
dtest = xgb.DMatrix(X_test)

# 配置参数
params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'mae',
    'max_depth': 6,
    'learning_rate': 0.01,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42
}

# 早停法训练
print("\n开始训练XGBoost模型（带早停法）...")
best_mae = float('inf')
best_model = None
max_rounds = 1000
early_stop_rounds = 50

model = None
for i in range(max_rounds):
    if model is None:
        model = xgb.train(params, dtrain, num_boost_round=1)
    else:
        model = xgb.train(params, dtrain, num_boost_round=1, xgb_model=model)
    
    val_pred = model.predict(dval)
    val_mae = np.mean(np.abs(val_pred - y_val))
    
    if i % 100 == 0:
        print(f"轮数 {i+1}: 验证MAE = {val_mae:.2f}")
    
    if val_mae < best_mae:
        best_mae = val_mae
        best_model = model.copy()
    else:
        early_stop_rounds -= 1
        if early_stop_rounds == 0:
            print(f"早停触发！最佳MAE: {best_mae:.2f}")
            break

# 预测测试集
print("\n正在预测测试集...")
test_predictions = best_model.predict(dtest)
test_predictions = np.maximum(test_predictions, 0)

# 创建提交文件
submission = pd.DataFrame({
    'SaleID': test_SaleID,
    'price': test_predictions
})

output_path = 'used_car_xgb_submission_optimized.csv'
submission.to_csv(output_path, index=False)
print(f"\n预测完成！结果已保存到 {output_path}")
print(f"提交文件前5行:")
print(submission.head())