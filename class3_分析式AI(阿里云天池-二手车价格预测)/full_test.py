print("Step 1: Import libraries")
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
print("Import completed")

print("\nStep 2: Load data")
column_names = [
    'SaleID', 'name', 'regDate', 'model', 'brand', 'bodyType', 'fuelType', 
    'gearbox', 'power', 'kilometer', 'notRepairedDamage', 'regionCode', 
    'seller', 'offerType', 'creatDate', 'price', 'v_0', 'v_1', 'v_2', 'v_3',
    'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14'
]

test_column_names = [
    'SaleID', 'name', 'regDate', 'model', 'brand', 'bodyType', 'fuelType', 
    'gearbox', 'power', 'kilometer', 'notRepairedDamage', 'regionCode', 
    'seller', 'offerType', 'creatDate', 'v_0', 'v_1', 'v_2', 'v_3',
    'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14'
]

train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\s+', names=column_names, header=0)
test_df = pd.read_csv('used_car_testB_20200421.csv', sep=r'\s+', names=test_column_names, header=0)
print(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

print("\nStep 3: Prepare features")
features = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'power', 'kilometer', 
            'notRepairedDamage', 'regionCode', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 
            'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14']

X = train_df[features].fillna(-1)
y = train_df['price']
X_test = test_df[features].fillna(-1)
test_SaleID = test_df['SaleID']

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape}, Val: {X_val.shape}")

print("\nStep 4: Create DMatrix")
dtrain = xgb.DMatrix(X_train, label=y_train)
dval = xgb.DMatrix(X_val, label=y_val)
dtest = xgb.DMatrix(X_test)
print("DMatrix created")

print("\nStep 5: Train model with early stopping")
params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'mae',
    'max_depth': 6,
    'learning_rate': 0.01,
    'random_state': 42
}

best_mae = float('inf')
best_model = None
max_rounds = 500
early_stop_rounds = 50

for i in range(max_rounds):
    if best_model is None:
        model = xgb.train(params, dtrain, num_boost_round=1)
    else:
        model = xgb.train(params, dtrain, num_boost_round=1, xgb_model=best_model)
    
    val_pred = model.predict(dval)
    val_mae = np.mean(np.abs(val_pred - y_val))
    
    if i % 100 == 0:
        print(f"Round {i+1}: Val MAE = {val_mae:.2f}")
    
    if val_mae < best_mae:
        best_mae = val_mae
        best_model = model.copy()
    else:
        early_stop_rounds -= 1
        if early_stop_rounds == 0:
            print(f"Early stopping at round {i+1}, best MAE: {best_mae:.2f}")
            break

print("\nStep 6: Predict test data")
test_predictions = best_model.predict(dtest)
test_predictions = np.maximum(test_predictions, 0)
print(f"Predictions shape: {test_predictions.shape}")

print("\nStep 7: Create submission")
submission = pd.DataFrame({
    'SaleID': test_SaleID,
    'price': test_predictions
})
submission.to_csv('used_car_xgb_submission_optimized.csv', index=False)
print("Submission file created")

print("\nStep 8: Show results")
print(f"Best validation MAE: {best_mae:.2f}")
print("Submission preview:")
print(submission.head())

print("\nAll steps completed successfully!")