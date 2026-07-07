import pandas as pd

# 读取 CSV 文件
test_df = pd.read_csv('used_car_testB_20200421.csv', nrows=5)
train_df = pd.read_csv('used_car_train_20200313.csv', nrows=5)

print("=== used_car_testB_20200421.csv 的前5行 ===")
print(test_df.to_string())
print("\\n=== used_car_train_20200313.csv 的前5行 ===")
print(train_df.to_string())