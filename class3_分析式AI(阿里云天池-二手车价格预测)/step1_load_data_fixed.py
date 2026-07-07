import pandas as pd

# 正确加载训练集和测试集
# 使用 \\s+ 作为分隔符，它可以匹配一个或多个空白字符
train_df = pd.read_csv('used_car_train_20200313.csv', sep=r'\\s+', engine='python', names=[
    'SaleID', 'name', 'regDate', 'model', 'brand', 'bodyType', 'fuelType',
    'gearbox', 'power', 'kilometer', 'notRepairedDamage', 'regionCode',
    'seller', 'offerType', 'creatDate', 'price', 'v_0', 'v_1', 'v_2', 'v_3',
    'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14'
], header=0)

test_df = pd.read_csv('used_car_testB_20200421.csv', sep=r'\\s+', engine='python', names=[
    'SaleID', 'name', 'regDate', 'model', 'brand', 'bodyType', 'fuelType',
    'gearbox', 'power', 'kilometer', 'notRepairedDamage', 'regionCode',
    'seller', 'offerType', 'creatDate', 'v_0', 'v_1', 'v_2', 'v_3',
    'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14'
], header=0)

print("训练集形状:", train_df.shape)
print("测试集形状:", test_df.shape)
print("\\n训练集列名 (前5):", train_df.columns.tolist()[:5])
print("测试集列名 (前5):", test_df.columns.tolist()[:5])

# 保存加载的数据以供后续使用
train_df.to_pickle('train_processed.pkl')
test_df.to_pickle('test_processed.pkl')

print("\\n数据已保存为 train_processed.pkl 和 test_processed.pkl")