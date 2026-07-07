import pandas as pd
import numpy as np

# 定义正确的列名
column_names = [
    'SaleID', 'name', 'regDate', 'model', 'brand', 'bodyType', 'fuelType',
    'gearbox', 'power', 'kilometer', 'notRepairedDamage', 'regionCode',
    'seller', 'offerType', 'creatDate', 'price', 'v_0', 'v_1', 'v_2', 'v_3',
    'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14'
]

# 使用空格作为分隔符，并传入列名来加载数据
df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', names=column_names, header=0)

print(f"数据集已正确加载，形状为: {df.shape}")
print(f"列名: {df.columns.tolist()}")

# 保存修正后的数据
df.to_pickle('eda_train_data.pkl')

# 输出基本信息
print("\\n--- 数据集基本信息 ---")
print(f"数据形状: {df.shape}")
print(f"\\n各列数据类型: ")
print(df.dtypes)

# 检查缺失值
print("\\n--- 缺失值统计 (仅显示有缺失的列) ---")
missing_values = df.isnull().sum()
missing_percent = 100 * missing_values / len(df)
missing_table = pd.DataFrame({'缺失数量': missing_values, '缺失百分比': missing_percent})
print(missing_table[missing_table['缺失数量'] > 0])

print("\\n--- 数据加载完成，已保存为 eda_train_data.pkl ---")