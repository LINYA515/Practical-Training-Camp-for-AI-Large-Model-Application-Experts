import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 设置中文字体和图形样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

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

# 绘制分布图
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle(f"目标变量 '{target_col}' 分布分析", fontsize=16)

# 直方图
sns.histplot(data=df, x=target_col, kde=True, ax=axes[0, 0])
axes[0, 0].set_title(f'{target_col} 分布直方图')

# 箱线图
sns.boxplot(y=df[target_col], ax=axes[0, 1])
axes[0, 1].set_title(f'{target_col} 箱线图')

# 对数变换后的直方图 (如果原分布偏斜严重)
if df[target_col].skew() > 1:
    log_target = np.log1p(df[target_col])
    sns.histplot(log_target, kde=True, ax=axes[1, 0])
    axes[1, 0].set_title(f'{target_col} (Log-Scaled) 分布直方图')
    
    sns.boxplot(y=log_target, ax=axes[1, 1])
    axes[1, 1].set_title(f'{target_col} (Log-Scaled) 箱线图')
else:
    axes[1, 0].axis('off')  # 关闭空的子图
    axes[1, 1].axis('off')

plt.tight_layout()
plt.savefig('price_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\n'{target_col}' 分布偏度 (Skewness): {df[target_col].skew():.2f}")
print(f"'{target_col}' 分布峰度 (Kurtosis): {df[target_col].kurtosis():.2f}")