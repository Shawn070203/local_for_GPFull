"""Use GP to predict and visualize action values (2D Cartesian actions)."""

import numpy as np
import plotly.graph_objects as go
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel, Matern
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import pandas as pd
import ast


# Read data and assign column names.
df = pd.read_csv('/root/continuous-MCTS-aggregate-methods/gp_multi.csv', header=None, names=['state', 'action', 'value'])

target_state_str = "State({'x': 0.011974143981933593, 'y': 1.4103215312957762, 'vel_x': 1.212839412689209, 'vel_y': -0.026666676998138426, 'angle': -0.013868276961147785, 'vel_angular': -0.2747261762619019, 'left_contact': 0.0, 'right_contact': 0.0, 'game_over': False, 'awake': True})"
matched = df[df['state'] == target_state_str]


# Convert to arrays.
X_train = np.array([np.array(ast.literal_eval(a), dtype=np.float64) for a in matched['action']])
y_train = matched['value'].astype(np.float64).values

print("X_train:", X_train)
print("y_train:", y_train)

# Data preprocessing.
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
print("y_train_scaled:", y_train_scaled)
# Model training.
kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[4.0, 4.0])
# kernel = ConstantKernel(1.0, (1e-2, 1e3)) * RBF(length_scale=[0.5, 0.5], length_scale_bounds=(0.05, 5.0)
kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e1))
gpr = GaussianProcessRegressor(kernel=kernel)
# gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=10)

# gpr.fit(X_train, y_train)
gpr.fit(X_train_scaled, y_train_scaled)

# Objective function: negative predicted value.
def objective(x):
    x = np.array(x).reshape(1, -1)  # Convert to 2D.
    y_pred = gpr.predict(x)
    # the situation for considering the upper confidence bound.
    mean, std = gpr.predict(x, return_std=True)
    return -(mean[0] + 2.0 * std[0])

# Set the starting point. Multiple starting points can make the search more stable.
x0 = np.zeros(X_train.shape[1])  # Start at the center of the normalized space.

# Set bounds. For example, standardized spaces are usually within [-3, 3].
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
# Run optimization.
res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')

# Optimal point in normalized space.
x_opt_scaled = res.x

# Inverse-transform back to the original space.
x_opt = scaler_X.inverse_transform([x_opt_scaled])[0]

# Negate first to recover the predicted value in standardized space.
y_opt_pred_scaled = -res.fun

# Then inverse-transform back to the original y space, such as real units.
y_opt_pred = scaler_y.inverse_transform([[y_opt_pred_scaled]])[0, 0]


distances = np.linalg.norm(X_train - x_opt, axis=1)
nearest_idx = np.argmin(distances)
nearest_point = X_train[nearest_idx]

print("Optimization successful:", res.success)
print("Optimal point (original space):", x_opt)
print("Training point corresponding to the optimal point:", nearest_point)
print("Maximum predicted value:", y_opt_pred)
print(gpr.kernel_)

# Grid prediction.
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
y_std = y_std_scaled * scaler_y.scale_[0]  # Scale the standard deviation back as well.

Y_mean = y_pred.reshape(X1.shape)
Y_upper = (y_pred + 2*y_std).reshape(X1.shape)
Y_lower = (y_pred - 2*y_std).reshape(X1.shape)

# Interactive Plotly figure.
fig = go.Figure()

# Predicted mean surface.
fig.add_trace(go.Surface(z=Y_mean, x=X1, y=X2, colorscale='Viridis', name='Mean'))

# Upper confidence bound.
fig.add_trace(go.Surface(z=Y_upper, x=X1, y=X2, colorscale='Blues', showscale=False, opacity=0.4, name='Mean + 2σ'))

# Lower confidence bound.
fig.add_trace(go.Surface(z=Y_lower, x=X1, y=X2, colorscale='Blues', showscale=False, opacity=0.4, name='Mean - 2σ'))

# Training points.
fig.add_trace(go.Scatter3d(
    x=X_train[:, 0], y=X_train[:, 1], z=y_train,
    mode='markers',
    marker=dict(size=5, color='red'),
    name='Training Samples'
))

# Set figure properties.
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
