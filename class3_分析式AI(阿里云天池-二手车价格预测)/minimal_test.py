import pandas as pd
import numpy as np

print("Test 1: Import successful")

# 测试文件读取
try:
    train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', nrows=100)
    print(f"Test 2: Read training data - shape: {train_df.shape}")
except Exception as e:
    print(f"Error reading data: {e}")

# 测试创建提交文件
submission = pd.DataFrame({
    'SaleID': [1, 2, 3, 4, 5],
    'price': [10000, 20000, 30000, 40000, 50000]
})
submission.to_csv('test_submission.csv', index=False)
print("Test 3: Created test submission file")

print("All tests completed!")