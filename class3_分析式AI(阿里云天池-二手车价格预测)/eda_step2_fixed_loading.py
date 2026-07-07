import pandas as pd
import numpy as np

# 重新加载数据，明确指定分隔符
df = pd.read_csv('used_car_train_20200313.csv', sep=',', engine='python')

print(f"数据集已重新加载，形状为: {df.shape}")
print(f"列名: {df.columns.tolist()}")

# 保存修正后的数据
df.to_pickle('eda_train_data.pkl')

# 输出基本信息
print("\\n--- 数据集基本信息 ---")
print(f"数据形状: {df.shape}")
print(f"\\n数据类型预览: ")
print(df.dtypes.head(10)) # 只打印前10个，避免过多输出

# 检查缺失值
print("\\n--- 缺失值统计 (仅显示有缺失的列) ---")
missing_values = df.isnull().sum()
missing_percent = 100 * missing_values / len(df)
missing_table = pd.DataFrame({'缺失数量': missing_values, '缺失百分比': missing_percent})
print(missing_table[missing_table['缺失数量'] > 0])