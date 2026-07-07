try:
    print("Test 1: Starting script")
    
    import pandas as pd
    print("Test 2: Import pandas successful")
    
    import numpy as np
    print("Test 3: Import numpy successful")
    
    try:
        import xgboost as xgb
        print("Test 4: Import xgboost successful")
    except Exception as e:
        print(f"Test 4 failed: {e}")
    
    # 测试文件读取
    train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', nrows=100)
    print(f"Test 5: Read training data - shape: {train_df.shape}")
    
    # 测试XGBoost
    X = train_df.drop(['price', 'SaleID'], axis=1).fillna(-1)
    y = train_df['price']
    dtrain = xgb.DMatrix(X, label=y)
    
    params = {'objective': 'reg:squarederror', 'max_depth': 3}
    model = xgb.train(params, dtrain, num_boost_round=10)
    print("Test 6: XGBoost training successful")
    
    print("All tests completed successfully!")
    
except Exception as e:
    print(f"Error occurred: {e}")
    import traceback
    print("Traceback:")
    traceback.print_exc()