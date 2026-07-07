"""
Boston Housing Price Prediction with PyTorch
单隐藏层神经网络 (隐藏层 16 个神经元)
"""

import torch
import torch.nn as nn
import numpy as np

# -------------------- 1. 加载数据 --------------------
data = np.loadtxt("housing.csv")  # (506, 14)

X = data[:, :13]   # 前 13 列为特征
y = data[:, 13:14]  # 最后一列为房价，保持 2D 方便广播

# 转为 PyTorch Tensor
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

# -------------------- 2. 训练/测试拆分 (80/20) --------------------
n = len(X)
n_train = int(n * 0.8)

# 打乱索引
torch.manual_seed(42)
idx = torch.randperm(n)

X_train = X[idx[:n_train]]
y_train = y[idx[:n_train]]
X_test  = X[idx[n_train:]]
y_test  = y[idx[n_train:]]

# -------------------- 3. 标准化 (Z-score) --------------------
mean = X_train.mean(dim=0)
std  = X_train.std(dim=0)

X_train = (X_train - mean) / std
X_test  = (X_test  - mean) / std

# 目标值也标准化（可选，但有助于收敛）
y_mean = y_train.mean()
y_std  = y_train.std()

y_train = (y_train - y_mean) / y_std
y_test  = (y_test  - y_mean) / y_std

# -------------------- 4. 定义神经网络 --------------------
class HousingNet(nn.Module):
    def __init__(self, input_dim=13, hidden_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)

model = HousingNet()

# -------------------- 5. 损失函数 & 优化器 --------------------
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# -------------------- 6. 训练 --------------------
num_epochs = 200

for epoch in range(1, num_epochs + 1):
    model.train()

    # 前向传播
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.6f}")

# -------------------- 7. 测试 --------------------
model.eval()
with torch.no_grad():
    y_pred_test = model(X_test)
    test_loss = criterion(y_pred_test, y_test)

    # 还原到原始尺度便于理解
    y_pred_orig = y_pred_test * y_std + y_mean
    y_test_orig = y_test * y_std + y_mean

    # RMSE
    rmse = torch.sqrt(((y_pred_orig - y_test_orig) ** 2).mean())

print(f"\n====== Test Results ======")
print(f"MSE  (标准化): {test_loss.item():.6f}")
print(f"RMSE (原始尺度): ${rmse.item():.2f}k")

# 打印几条预测对比
print("\n前 5 条预测 vs 真实值:")
for i in range(5):
    pred = y_pred_orig[i].item()
    real = y_test_orig[i].item()
    print(f"  预测: ${pred:.2f}k | 真实: ${real:.2f}k | 误差: ${abs(pred-real):.2f}k")
