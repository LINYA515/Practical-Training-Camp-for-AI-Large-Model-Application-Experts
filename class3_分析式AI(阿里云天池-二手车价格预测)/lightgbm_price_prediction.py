import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import sys

print("=" * 80)
print("Step 1: Import libraries")
print("=" * 80)
sys.stdout.flush()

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
print("\n" + "=" * 80)
print("Step 2: Loading training data...")
print("=" * 80)
sys.stdout.flush()

train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', names=column_names, header=0)

# 加载测试集
print("\n" + "=" * 80)
print("Step 3: Loading test data...")
print("=" * 80)
sys.stdout.flush()

test_df = pd.read_csv('used_car_testB_20200421.csv', sep=r'\s+', names=test_column_names, header=0)

print(f"训练集形状: {train_df.shape}")
print(f"测试集形状: {test_df.shape}")
sys.stdout.flush()

# 特征工程优化函数
def preprocess_data(df, is_train=True, train_data=None):
    data = df.copy()
    
    # 转换为数值类型
    numeric_cols = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox',
                    'power', 'kilometer', 'regionCode', 'seller', 'offerType',
                    'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7',
                    'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14']
    
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    
    data['notRepairedDamage'] = data['notRepairedDamage'].replace('-', np.nan)
    data['notRepairedDamage'] = pd.to_numeric(data['notRepairedDamage'], errors='coerce')
    
    # 处理缺失值
    for col in numeric_cols:
        if data[col].isnull().sum() > 0:
            if col in ['bodyType', 'fuelType', 'gearbox', 'notRepairedDamage', 'seller', 'offerType']:
                mode_val = train_data[col].mode().iloc[0] if (not is_train and train_data is not None) else (data[col].mode().iloc[0] if not data[col].mode().empty else 0)
                data[col] = data[col].fillna(mode_val)
            else:
                median_val = train_data[col].median() if (not is_train and train_data is not None) else data[col].median()
                data[col] = data[col].fillna(median_val)
    
    # 异常值处理
    if 'power' in data.columns:
        data['power'] = data['power'].clip(lower=0, upper=300)
    if 'kilometer' in data.columns:
        data['kilometer'] = data['kilometer'].clip(lower=0, upper=150000)
    
    # 时间特征
    data['regDate'] = pd.to_datetime(data['regDate'], format='%Y%m%d', errors='coerce')
    data['creatDate'] = pd.to_datetime(data['creatDate'], format='%Y%m%d', errors='coerce')
    
    data['car_age_months'] = ((data['creatDate'] - data['regDate']).dt.days / 30).fillna(0).astype(int)
    data['car_age_months'] = data['car_age_months'].clip(lower=0)
    
    data['reg_year'] = data['regDate'].dt.year.fillna(0).astype(int)
    data['reg_month'] = data['regDate'].dt.month.fillna(0).astype(int)
    data['reg_day'] = data['regDate'].dt.day.fillna(0).astype(int)
    
    data['creat_year'] = data['creatDate'].dt.year.fillna(0).astype(int)
    data['creat_month'] = data['creatDate'].dt.month.fillna(0).astype(int)
    data['creat_day'] = data['creatDate'].dt.day.fillna(0).astype(int)
    
    # 车牌信息特征
    if is_train:
        data['name_count'] = data['name'].map(data['name'].value_counts())
    else:
        name_counts = train_data['name'].value_counts()
        data['name_count'] = data['name'].map(name_counts).fillna(0)
    
    # 非线性特征
    data['car_age_sqrt'] = np.sqrt(data['car_age_months'] + 1)
    data['car_age_log'] = np.log1p(data['car_age_months'])
    data['power_log'] = np.log1p(data['power'])
    data['power_sqrt'] = np.sqrt(data['power'] + 1)
    data['kilometer_log'] = np.log1p(data['kilometer'])
    data['kilometer_sqrt'] = np.sqrt(data['kilometer'] + 1)
    
    # 比率特征
    data['power_per_year'] = data['power'] / (data['car_age_months'] / 12 + 1)
    data['km_per_year'] = data['kilometer'] / (data['car_age_months'] / 12 + 1)
    data['power_km_ratio'] = data['power'] / (data['kilometer'] + 1)
    
    # 组合特征
    data['brand_model'] = data['brand'] * 1000 + data['model']
    data['brand_bodytype'] = data['brand'] * 10 + data['bodyType']
    data['fuel_gearbox'] = data['fuelType'] * 10 + data['gearbox']
    
    # 分箱特征
    power_bins = [-1e10, 30, 60, 90, 120, 150, 200, 300, 1e10]
    kilometer_bins = [-1e10, 2, 5, 8, 10, 12, 15, 20, 1e10]
    age_bins = [-1e10, 12, 24, 36, 60, 120, 240, 1e10]
    
    data['power_bin'] = pd.cut(data['power'], bins=power_bins, labels=False).fillna(-1).astype(int)
    data['kilometer_bin'] = pd.cut(data['kilometer'], bins=kilometer_bins, labels=False).fillna(-1).astype(int)
    data['age_bin'] = pd.cut(data['car_age_months'], bins=age_bins, labels=False).fillna(-1).astype(int)
    
    # 地区频率特征
    if is_train:
        region_counts = data['regionCode'].value_counts()
        data['region_freq'] = data['regionCode'].map(region_counts)
        brand_counts = data['brand'].value_counts()
        data['brand_freq'] = data['brand'].map(brand_counts)
        model_counts = data['model'].value_counts()
        data['model_freq'] = data['model'].map(model_counts)
    else:
        region_counts = train_data['regionCode'].value_counts()
        data['region_freq'] = data['regionCode'].map(region_counts).fillna(0)
        brand_counts = train_data['brand'].value_counts()
        data['brand_freq'] = data['brand'].map(brand_counts).fillna(0)
        model_counts = train_data['model'].value_counts()
        data['model_freq'] = data['model'].map(model_counts).fillna(0)
    
    # v特征统计
    v_cols = [f'v_{i}' for i in range(15)]
    data['v_mean'] = data[v_cols].mean(axis=1)
    data['v_std'] = data[v_cols].std(axis=1).fillna(0)
    data['v_max'] = data[v_cols].max(axis=1)
    data['v_min'] = data[v_cols].min(axis=1)
    data['v_sum'] = data[v_cols].sum(axis=1)
    data['v_range'] = data['v_max'] - data['v_min']
    data['v_median'] = data[v_cols].median(axis=1)
    
    # 特定v特征的组合
    data['v0_v1'] = data['v_0'] * data['v_1']
    data['v2_v3'] = data['v_2'] * data['v_3']
    data['v4_v5'] = data['v_4'] * data['v_5']
    data['v6_v7'] = data['v_6'] * data['v_7']
    data['v8_v9'] = data['v_8'] * data['v_9']
    
    # 交互特征
    data['power_age_interaction'] = data['power'] * data['car_age_months']
    data['power_kilometer_interaction'] = data['power'] * data['kilometer']
    data['kilometer_age_interaction'] = data['kilometer'] * data['car_age_months']
    data['brand_power_interaction'] = data['brand'] * data['power']
    data['model_power_interaction'] = data['model'] * data['power']
    data['body_kilometer_interaction'] = data['bodyType'] * data['kilometer']
    
    # 更多高级特征
    data['v_mean_power'] = data['v_mean'] * data['power']
    data['v_mean_age'] = data['v_mean'] * data['car_age_months']
    
    return data

# 预处理训练集和测试集
print("\n" + "=" * 80)
print("Step 5: Preprocessing training data...")
print("=" * 80)
sys.stdout.flush()

train_processed = preprocess_data(train_df, is_train=True)

print("\n" + "=" * 80)
print("Step 6: Preprocessing test data...")
print("=" * 80)
sys.stdout.flush()

test_processed = preprocess_data(test_df, is_train=False, train_data=train_processed)

# 准备特征和目标变量
features = [col for col in train_processed.columns if col not in ['SaleID', 'price', 'regDate', 'creatDate', 'name']]

X = train_processed[features]
y = train_processed['price']

X_test = test_processed[features]
test_SaleID = test_processed['SaleID']

print(f"\n特征列数量: {len(features)}")
sys.stdout.flush()

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"训练集大小: {X_train.shape[0]}")
print(f"验证集大小: {X_val.shape[0]}")
sys.stdout.flush()

# 构建优化的LightGBM模型 - 先用较少轮数快速测试
print("\n" + "=" * 80)
print("Step 7: Building optimized LightGBM model (quick test)...")
print("=" * 80)
sys.stdout.flush()

model = lgb.LGBMRegressor(
    n_estimators=1500,
    max_depth=10,
    num_leaves=128,
    learning_rate=0.015,
    subsample=0.85,
    subsample_freq=1,
    colsample_bytree=0.75,
    reg_alpha=0.3,
    reg_lambda=1.5,
    min_child_samples=25,
    min_child_weight=0.001,
    min_split_gain=0.0,
    objective='regression',
    metric='mae',
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

# 训练模型，使用早停法
print("\n" + "=" * 80)
print("Step 8: Training model with early stopping...")
print("=" * 80)
print("-" * 60)
print(f"{'Epoch':>6} | {'训练MAE':>12} | {'验证MAE':>12}")
print("-" * 60)
sys.stdout.flush()

model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=True), lgb.log_evaluation(period=100)]
)

print("-" * 60)
print("训练完成！")
print(f"最佳迭代轮数: {model.best_iteration_}")
sys.stdout.flush()

# 在训练集和验证集上评估
train_pred = model.predict(X_train, start_iteration=0, num_iteration=model.best_iteration_)
val_pred = model.predict(X_val, start_iteration=0, num_iteration=model.best_iteration_)

train_mae = np.mean(np.abs(train_pred - y_train))
val_mae = np.mean(np.abs(val_pred - y_val))

print("\n" + "=" * 80)
print("最终结果:")
print("=" * 80)
print(f"训练集 MAE: {train_mae:.2f}")
print(f"验证集 MAE: {val_mae:.2f}")
print(f"改进幅度: {(860.06 - val_mae):.2f}")
print(f"改进百分比: {((860.06 - val_mae)/860.06*100):.2f}%")
sys.stdout.flush()

# 对测试集进行预测
print("\n" + "=" * 80)
print("Step 9: Predicting test data...")
print("=" * 80)
sys.stdout.flush()

test_predictions = model.predict(X_test, start_iteration=0, num_iteration=model.best_iteration_)
test_predictions = np.maximum(test_predictions, 0)

# 创建提交结果DataFrame
submission = pd.DataFrame({
    'SaleID': test_SaleID,
    'price': test_predictions
})

# 保存为CSV文件
output_path = 'used_car_lgb_submission_optimized.csv'
submission.to_csv(output_path, index=False)

print(f"\n预测完成！结果已保存到 {output_path}")
print(f"提交文件前5行:")
print(submission.head())
sys.stdout.flush()
