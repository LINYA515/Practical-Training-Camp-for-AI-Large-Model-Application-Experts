import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder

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
    # 复制数据以避免修改原始数据
    data = df.copy()
    
    # 将数值列转换为数值类型
    numeric_cols = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 
                    'power', 'kilometer', 'regionCode', 'seller', 'offerType',
                    'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7', 
                    'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14']
    
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    
    # 处理 notRepairedDamage 列
    data['notRepairedDamage'] = data['notRepairedDamage'].replace('-', np.nan)
    data['notRepairedDamage'] = pd.to_numeric(data['notRepairedDamage'], errors='coerce')
    
    # 填充缺失值
    for col in numeric_cols:
        if data[col].isnull().sum() > 0:
            if col in ['bodyType', 'fuelType', 'gearbox', 'notRepairedDamage', 'seller', 'offerType']:
                # 类别特征用众数填充
                mode_val = data[col].mode().iloc[0] if not data[col].mode().empty else 0
                data[col].fillna(mode_val, inplace=True)
            else:
                # 数值特征用中位数填充
                data[col].fillna(data[col].median(), inplace=True)
    
    # 处理异常值（power 和 kilometer）
    if 'power' in data.columns:
        data['power'] = data['power'].clip(lower=0, upper=600)
    if 'kilometer' in data.columns:
        data['kilometer'] = data['kilometer'].clip(lower=0, upper=150000)
    
    # 从日期计算车龄特征
    data['regDate'] = pd.to_datetime(data['regDate'], format='%Y%m%d', errors='coerce')
    data['creatDate'] = pd.to_datetime(data['creatDate'], format='%Y%m%d', errors='coerce')
    
    # 计算车龄（以月为单位）
    data['car_age_months'] = ((data['creatDate'] - data['regDate']).dt.days / 30).fillna(0).astype(int)
    data['car_age_months'] = data['car_age_months'].clip(lower=0)
    
    return data

# 预处理训练集和测试集
print("正在预处理数据...")
train_processed = preprocess_data(train_df, is_train=True)
test_processed = preprocess_data(test_df, is_train=False)

# 准备特征和目标变量
# 去掉 SaleID 列
features = [col for col in train_processed.columns if col not in ['SaleID', 'price', 'regDate', 'creatDate', 'name']]

X_train = train_processed[features]
y_train = train_processed['price']

X_test = test_processed[features]
test_SaleID = test_processed['SaleID']

print(f"\n特征列数量: {len(features)}")
print(f"特征列: {features}")

# 构建决策树回归模型
print("\n正在构建决策树模型...")
model = DecisionTreeRegressor(
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

# 训练模型
print("正在训练模型...")
model.fit(X_train, y_train)

# 在训练集上进行预测（用于评估）
train_predictions = model.predict(X_train)
train_rmse = np.sqrt(np.mean((train_predictions - y_train) ** 2))
print(f"训练集 RMSE: {train_rmse:.2f}")

# 对测试集进行预测
print("正在预测测试集...")
test_predictions = model.predict(X_test)

# 确保预测价格不为负数
test_predictions = np.maximum(test_predictions, 0)

# 创建提交结果DataFrame
submission = pd.DataFrame({
    'SaleID': test_SaleID,
    'price': test_predictions
})

# 保存为CSV文件
output_path = 'used_car_submission.csv'
submission.to_csv(output_path, index=False)

print(f"\n预测完成！结果已保存到 {output_path}")
print(f"提交文件前5行:")
print(submission.head())