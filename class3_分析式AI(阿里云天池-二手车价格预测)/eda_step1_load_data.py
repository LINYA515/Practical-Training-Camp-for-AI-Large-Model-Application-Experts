import pandas as pd

# 加载训练数据集
df = pd.read_csv('used_car_train_20200313.csv')

# 保存到全局变量，供后续脚本使用
df.to_pickle('eda_train_data.pkl')

print(f"数据集已加载，形状为: {df.shape}")
print("前5行数据:")
print(df.head())