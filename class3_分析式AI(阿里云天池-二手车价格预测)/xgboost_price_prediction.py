import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split

# 定义列名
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

# 加载训练集
print("正在加载训练集...")
train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', names=column_names, header=0)

# 加载测试集
print("正在加载测试集...")
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=r'\s+', names=test_column_names, header=0)

print(f"训练集形状: {train_df.shape}")
print(f"测试集形状: {test_df.shape}")

# 数据预处理函数
def preprocess_data(df, is_train=True):
    data = df.copy()

    numeric_cols = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox',
                    'power', 'kilometer', 'regionCode', 'seller', 'offerType',
                    'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7',
                    'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14']

    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')

    data['notRepairedDamage'] = data['notRepairedDamage'].replace('-', np.nan)
    data['notRepairedDamage'] = pd.to_numeric(data['notRepairedDamage'], errors='coerce')

    for col in numeric_cols:
        if data[col].isnull().sum() > 0:
            if col in ['bodyType', 'fuelType', 'gearbox', 'notRepairedDamage', 'seller', 'offerType']:
                mode_val = data[col].mode().iloc[0] if not data[col].mode().empty else 0
                data[col].fillna(mode_val, inplace=True)
            else:
                data[col].fillna(data[col].median(), inplace=True)

    if 'power' in data.columns:
        data['power'] = data['power'].clip(lower=0, upper=600)
    if 'kilometer' in data.columns:
        data['kilometer'] = data['kilometer'].clip(lower=0, upper=150000)

    data['regDate'] = pd.to_datetime(data['regDate'], format='%Y%m%d', errors='coerce')
    data['creatDate'] = pd.to_datetime(data['creatDate'], format='%Y%m%d', errors='coerce')

    data['car_age_months'] = ((data['creatDate'] - data['regDate']).dt.days / 30).fillna(0).astype(int)
    data['car_age_months'] = data['car_age_months'].clip(lower=0)

    return data

# 预处理训练集和测试集
print("正在预处理数据...")
train_processed = preprocess_data(train_df, is_train=True)
test_processed = preprocess_data(test_df, is_train=False)

# 准备特征和目标变量
features = [col for col in train_processed.columns if col not in ['SaleID', 'price', 'regDate', 'creatDate', 'name']]

X = train_processed[features]
y = train_processed['price']

X_test = test_processed[features]
test_SaleID = test_processed['SaleID']

print(f"\n特征列数量: {len(features)}")
print(f"特征列: {features}")

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\n训练集大小: {X_train.shape[0]}")
print(f"验证集大小: {X_val.shape[0]}")

# 构建XGBoost模型
print("\n正在构建XGBoost模型...")
model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='reg:squarederror',
    eval_metric='mae',
    random_state=42,
    n_jobs=-1
)

# 训练模型，使用验证集监控MAE
print("\n开始训练XGBoost模型...")
print("-" * 60)
print(f"{'Epoch':>6} | {'训练MAE':>12} | {'验证MAE':>12}")
print("-" * 60)

model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=20
)

print("-" * 60)
print("训练完成！")

# 在训练集和验证集上评估
train_pred = model.predict(X_train)
val_pred = model.predict(X_val)

train_mae = np.mean(np.abs(train_pred - y_train))
val_mae = np.mean(np.abs(val_pred - y_val))

print(f"\n最终结果:")
print(f"训练集 MAE: {train_mae:.2f}")
print(f"验证集 MAE: {val_mae:.2f}")

# 对测试集进行预测
print("\n正在预测测试集...")
test_predictions = model.predict(X_test)
test_predictions = np.maximum(test_predictions, 0)

# 创建提交结果DataFrame
submission = pd.DataFrame({
    'SaleID': test_SaleID,
    'price': test_predictions
})

# 保存为CSV文件
output_path = 'used_car_xgb_submission.csv'
submission.to_csv(output_path, index=False)

print(f"\n预测完成！结果已保存到 {output_path}")
print(f"提交文件前5行:")
print(submission.head())