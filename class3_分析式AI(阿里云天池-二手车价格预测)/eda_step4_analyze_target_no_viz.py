import pandas as pd
import numpy as np

# 读取已清洗的数据
df = pd.read_pickle('eda_train_data.pkl')

# --- 4. 分析目标变量 'price' 的分布 ---
print("--- 目标变量 'price' 分析 ---")
target_col = 'price'

# 基本统计信息
print(f"'{target_col}' 基本统计:")
print(df[target_col].describe())

# 检查异常值（使用IQR方法）
Q1 = df[target_col].quantile(0.25)
Q3 = df[target_col].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = df[(df[target_col] < lower_bound) | (df[target_col] > upper_bound)]

print(f"\n'{target_col}' 异常值数量: {len(outliers)} ({len(outliers)/len(df)*100:.2f}% of data)")
print(f"异常值范围: < {lower_bound:.2f} 或 > {upper_bound:.2f}")

# 分布形态分析
skewness = df[target_col].skew()
kurtosis = df[target_col].kurtosis()
print(f"\n'{target_col}' 分布偏度 (Skewness): {skewness:.2f} ({'右偏' if skewness > 0 else '左偏' if skewness < 0 else '对称'})")
print(f"'{target_col}' 分布峰度 (Kurtosis): {kurtosis:.2f} ({'尖峰' if kurtosis > 0 else '平峰' if kurtosis < 0 else '正态峰'})")

# 价格为0或负数的异常情况检查
zero_or_negative_price = df[df[target_col] <= 0]
print(f"\n价格 <= 0 的记录数: {len(zero_or_negative_price)}")

# 价格分段统计
price_ranges = pd.cut(df[target_col], bins=[0, 1000, 5000, 10000, 20000, float('inf')], labels=['0-1k', '1k-5k', '5k-10k', '10k-20k', '20k+'])
print(f"\n价格区间分布:\n{price_ranges.value_counts().sort_index()}")

print("\n--- 目标变量分析完成 ---")