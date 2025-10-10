import numpy as np
import plotly.graph_objects as go
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel, Matern
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import pandas as pd
import ast


# # 读数据并指定列名
df = pd.read_csv('/root/rapport-master/total_values.csv', header=None, names=['state', 'action', 'value'])

target_state_str = "State({'x': 0.8641408920288086, 'y': 0.021125302314758263, 'vel_x': 0.2460264205932617, 'vel_y': -0.7573616663614909, 'angle': 0.05283893644809723, 'vel_angular': -0.13689875602722168, 'left_contact': 0.0, 'right_contact': 0.0, 'game_over': False, 'awake': True})"
matched = df[df['state'] == target_state_str]


# 转换为数组
X_train = np.array([np.array(ast.literal_eval(a), dtype=np.float64) for a in matched['action']])
y_train = matched['value'].astype(np.float64).values

print("X_train:", X_train)
print("y_train:", y_train)

# # 构造训练数据
# X_base = np.array([
#     # [0.0, 0.0],
#     # [1.0, 1.0],
#     # [2.0, 0.5],
#     # [3.0, 3.0],
# ])
# Y_samples = [
#     # [1.0, 1.2, 0.9],
#     # [2.0, 2.1],
#     # [1.4, 1.5, 1.6, 1.5],
#     # [2.3],
# ]

# # # 展开数据
# X_train, y_train = [], []
# for x, ys in zip(X_base, Y_samples):
#     for y in ys:
#         X_train.append(x)
#         y_train.append(y)
# X_train = np.array(X_train)
# y_train = np.array(y_train)
# print("X_train:", X_train)
# print("y_train:", y_train)
# 数据预处理
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
print("y_train_scaled:", y_train_scaled)
# 模型训练
kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[4.0, 4.0])
# kernel = ConstantKernel(1.0, (1e-2, 1e3)) * RBF(length_scale=[0.5, 0.5], length_scale_bounds=(0.05, 5.0)
# kernel = ConstantKernel(1.0) * Matern(length_scale=[8.0, 8.0], nu=1.5) 
gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
# gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=10)

# gpr.fit(X_train, y_train)
gpr.fit(X_train_scaled, y_train_scaled)

# 目标函数：负的预测值
def objective(x):
    x = np.array(x).reshape(1, -1)  # 转为二维
    y_pred = gpr.predict(x)
    # the situation for considering the upper confidence bound.
    mean, std = gpr.predict(x, return_std=True)
    return -(mean[0] + 2.0 * std[0])

# 设置起点（可以多起点尝试更稳定）
x0 = np.zeros(X_train.shape[1])  # 起点为归一化空间中心点

# 设置边界，例如标准化后的空间一般在 [-3, 3]
# random telepoter env.
# bounds_orig = [(-2, 4), (0, 4)]
# lunar lander env.
bounds_orig = [(-1, 1), (-1, 1)]
bounds_scaled = []

for i, (low, high) in enumerate(bounds_orig):
    mean = scaler_X.mean_[i]
    # print("mean:", mean)
    scale = scaler_X.scale_[i]
    # print("scale:", scale)
    low_scaled = (low - mean) / scale
    high_scaled = (high - mean) / scale
    bounds_scaled.append((min(low_scaled, high_scaled), max(low_scaled, high_scaled)))
# print("bounds_scaled:", bounds_scaled)
# 执行优化
res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')

# 最优点（归一化空间）
x_opt_scaled = res.x

# 反标准化回原始空间
x_opt = scaler_X.inverse_transform([x_opt_scaled])[0]

# 先取负号还原预测值（在标准化空间）
y_opt_pred_scaled = -res.fun

# 再反标准化为原始 y 空间（比如还原为真实单位）
y_opt_pred = scaler_y.inverse_transform([[y_opt_pred_scaled]])[0, 0]


distances = np.linalg.norm(X_train - x_opt, axis=1)
nearest_idx = np.argmin(distances)
nearest_point = X_train[nearest_idx]

print("是否成功优化:", res.success)
print("最优点（原始空间）:", x_opt)
print("最优点对应的训练点:", nearest_point)
print("最大预测值:", y_opt_pred)
print(gpr.kernel_)

# 网格预测
# random telepoter env.
# x1 = np.linspace(-2, 4.5, 50)
# x2 = np.linspace(0, 4.5, 50)
# lunar lander env.
x1 = np.linspace(-1, 1, 50)
x2 = np.linspace(-1, 1, 50)
X1, X2 = np.meshgrid(x1, x2)
X_test = np.column_stack([X1.ravel(), X2.ravel()])
X_test_scaled = scaler_X.transform(X_test)
# y_pred, y_std = gpr.predict(X_test, return_std=True)
y_pred_scaled, y_std_scaled = gpr.predict(X_test_scaled, return_std=True)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
y_std = y_std_scaled * scaler_y.scale_[0]  # 标准差也要放缩回来

Y_mean = y_pred.reshape(X1.shape)
Y_upper = (y_pred + 2*y_std).reshape(X1.shape)
Y_lower = (y_pred - 2*y_std).reshape(X1.shape)

# 交互式图：Plotly
fig = go.Figure()

# 预测均值表面
fig.add_trace(go.Surface(z=Y_mean, x=X1, y=X2, colorscale='Viridis', name='Mean'))

# 上置信界
fig.add_trace(go.Surface(z=Y_upper, x=X1, y=X2, colorscale='Blues', showscale=False, opacity=0.4, name='Mean + 2σ'))

# 下置信界
fig.add_trace(go.Surface(z=Y_lower, x=X1, y=X2, colorscale='Blues', showscale=False, opacity=0.4, name='Mean - 2σ'))

# 训练点
fig.add_trace(go.Scatter3d(
    x=X_train[:, 0], y=X_train[:, 1], z=y_train,
    mode='markers',
    marker=dict(size=5, color='red'),
    name='Training Samples'
))

# 设置图像属性
fig.update_layout(
    title='3D Gaussian Process Regression with Confidence Intervals',
    scene=dict(
        xaxis_title='x1',
        yaxis_title='x2',
        zaxis_title='y'
    ),
    width=900,
    height=700
)

fig.show()
