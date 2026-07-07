import pandas as pd
import numpy as np

# 读取已清洗的数据
df = pd.read_pickle('eda_train_data.pkl')

print("--- 主要特征分析 (修正版) ---")

# --- 1. 修正数据类型 ---
# 首先检查 'power' 和 'kilometer' 列的唯一值，了解其构成
print("power 列的唯一值 (前10): ", df['power'].unique()[:10])
print("kilometer 列的唯一值 (前10): ", df['kilometer'].unique()[:10])
print("notRepairedDamage 列的唯一值: ", df['notRepairedDamage'].unique())

# 将 'power', 'kilometer' 转换为数值型，非数字部分转为 NaN
df['power'] = pd.to_numeric(df['power'], errors='coerce')
df['kilometer'] = pd.to_numeric(df['kilometer'], errors='coerce')

# 将 'notRepairedDamage' 中的 '-' 视为 NaN
df['notRepairedDamage'] = df['notRepairedDamage'].replace('-', np.nan)

# 再次检查数据类型
print("\n修正后的数据类型 (power, kilometer, notRepairedDamage):")
print(df[['power', 'kilometer', 'notRepairedDamage']].dtypes)

# --- 2. 分析数值型特征 ---
numeric_columns = ['model', 'brand', 'bodyType', 'fuelType', 'regionCode', 'power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14']

print("\n1. 数值型特征统计 (前10个):")
print(df[numeric_columns[:10]].describe())

# 检查数值型特征的异常值 (以 'power' 和 'kilometer' 为例)
print("\n2. 关键数值特征异常值分析:")

# power (功率)
power_outliers = df[(df['power'] < df['power'].quantile(0.01)) | (df['power'] > df['power'].quantile(0.99))]
print(f"  - power 异常值数量: {len(power_outliers.dropna())} (如0, >20000等)")

# kilometer (里程)
km_outliers = df[(df['kilometer'] < df['kilometer'].quantile(0.01)) | (df['kilometer'] > df['kilometer'].quantile(0.99))]
print(f"  - kilometer 异常值数量: {len(km_outliers.dropna())} (如0, >100000等)")
print(f"  - kilometer 中的特殊值 ('100000' 通常代表未知): \n{df['kilometer'].value_counts(dropna=False).head(5)}")

# --- 3. 分析类别型特征 ---
categorical_columns = ['gearbox', 'notRepairedDamage', 'seller', 'offerType']

print(f"\n3. 类别型特征值分布:")
for col in categorical_columns:
    print(f"\n  {col} 的值分布:")
    print(df[col].value_counts(dropna=False))

# --- 4. 分析时间相关特征 ---
print(f"\n4. 时间相关特征分析:")
# 将日期列转换为 datetime
df['regDate'] = pd.to_datetime(df['regDate'], format='%Y%m%d', errors='coerce')
df['creatDate'] = pd.to_datetime(df['creatDate'], format='%Y%m%d', errors='coerce')

print(f"  - regDate (注册日期) 范围: {df['regDate'].min()} 到 {df['regDate'].max()}")
print(f"  - creatDate (创建日期) 范围: {df['creatDate'].min()} 到 {df['creatDate'].max()}")

# 计算车龄
current_year = df['creatDate'].dt.year
car_age = current_year - df['regDate'].dt.year
print(f"  - 车龄统计 (估算):")
print(car_age.describe())

# --- 5. 特征与目标变量的初步关联性分析 ---
print(f"\n5. 部分特征与价格的相关性 (Pearson, 仅数值型):")
# 只计算数值型特征之间的相关性
correlation_with_price = df[numeric_columns + ['price']].corr()['price'].drop('price').abs().sort_values(ascending=False)
print(correlation_with_price.head(10))

print("\n--- 主要特征分析完成 ---")