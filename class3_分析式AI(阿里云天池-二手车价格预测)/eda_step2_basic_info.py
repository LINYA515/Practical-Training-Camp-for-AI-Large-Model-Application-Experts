import pandas as pd
import numpy as np

# 读取上一步保存的数据
df = pd.read_pickle('eda_train_data.pkl')

# 1. 检查数据基本信息
print("--- 数据集基本信息 ---")
print(f"数据形状: {df.shape}")
print(f"\n列名: \n{df.columns.tolist()}")
print(f"\n数据类型: ")
print(df.dtypes)
print(f"\n内存使用: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# 2. 检查缺失值
print("\n--- 缺失值统计 ---")
missing_values = df.isnull().sum()
missing_percent = 100 * missing_values / len(df)
missing_table = pd.DataFrame({'缺失数量': missing_values, '缺失百分比': missing_percent})
print(missing_table[missing_table['缺失数量'] > 0])

# 3. 检查唯一值，识别ID类、类别类和数值类特征
print("\n--- 特征类型初步判断 ---")
for col in df.columns:
    unique_count = df[col].nunique()
    if unique_count == len(df):
        print(f"{col}: ID类特征 (唯一值数量={unique_count})")
    elif unique_count < 20:
        print(f"{col}: 类别类特征 (唯一值数量={unique_count})")
    else:
        print(f"{col}: 数值类特征 (唯一值数量={unique_count})")

# 4. 对数值型特征进行基本统计
print("\n--- 数值型特征基本统计 ---")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if numeric_cols:
    print(df[numeric_cols].describe())
else:
    print("未找到数值型列。")
    print("尝试重新加载数据以检查列分割问题...")
    # 由于之前的输出显示所有列名连在一起，说明CSV解析可能有问题
    df_raw = pd.read_csv('used_car_train_20200313.csv', sep=',', engine='python')
    print(f"重新加载后数据形状: {df_raw.shape}")
    print(f"列名: {df_raw.columns.tolist()}")
    df_raw.to_pickle('eda_train_data.pkl')
    df = df_raw
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print(f"\n--- 重新加载后的数值型特征基本统计 ---")
    print(df[numeric_cols].describe())