"""Use GP to predict and visualize action values (polar/action-distance style actions)."""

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

target_state_str = "State({'x': 0, 'y': 0})"
matched = df[df['state'] == target_state_str]

actions_train = np.array([np.array(ast.literal_eval(a), dtype=np.float64) for a in matched['action']])
values_train = matched['value'].astype(np.float64).values
scaler_actions = StandardScaler()
scaler_values = StandardScaler()

actions_train_scaled = scaler_actions.fit_transform(actions_train)
values_train_scaled = scaler_values.fit_transform(values_train.reshape(-1, 1)).ravel()
# print("y_train_scaled:", y_train_scaled)
# kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[1.1, 1.1]) #0.5, 2.0 2.0 for single; 0.5, 4.0 4.0 for multi
# kernel = ConstantKernel(1.0) * Matern(length_scale=[8.0, 8.0], nu=1.5) 
kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e1))
gpr = GaussianProcessRegressor(kernel=kernel)
# gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
# gpr.fit(X_train, y_train)
gpr.fit(actions_train_scaled, values_train_scaled)

magnitudes = np.sqrt(actions_train[:, 0]**2 + actions_train[:, 1]**2)
mean_r = np.mean(magnitudes)
scale_r = np.std(magnitudes)

def objective_polar(params):
    r_scaled, theta = params  # Use the scaled value for r and keep theta in its original units.

    r = r_scaled * scale_r + mean_r

    x = r * np.cos(theta)
    y = r * np.sin(theta)

    xy_scaled = (np.array([[x, y]]) - scaler_actions.mean_) / scaler_actions.scale_
    y_pred = gpr.predict(xy_scaled)
    return -y_pred[0] 

x0 = [2.0, np.pi/2]  
# for random telepoter env.
# bounds_orig = [(0, 5), (0, np.pi)]
# for lunar lander env.
bounds_orig = [(-1, 1), (-1, 1)]

# Compute magnitude statistics.
magnitudes = np.sqrt(actions_train[:, 0]**2 + actions_train[:, 1]**2)
mean_r = np.mean(magnitudes)
scale_r = np.std(magnitudes)
low_scaled = (bounds_orig[0][0] - mean_r) / scale_r
high_scaled = (bounds_orig[0][1] - mean_r) / scale_r
bounds_scaled = [(min(low_scaled, high_scaled), max(low_scaled, high_scaled)),  # For r.
                bounds_orig[1]] 

x0_scaled = [(x0[0] - mean_r) / scale_r, x0[1]]
res = minimize(objective_polar, x0=x0_scaled, bounds=bounds_scaled, method='L-BFGS-B')

r_opt_scaled, theta_opt = res.x
r_opt = r_opt_scaled * scale_r + mean_r  # Inverse-normalize.
x_opt = r_opt * np.cos(theta_opt)
y_opt = r_opt * np.sin(theta_opt)

action_x, action_y = float(x_opt), float(y_opt)
# For random teleporter env.
magnitude = np.sqrt(action_x**2 + action_y**2)
delta = np.arctan2(action_y, action_x)
action_vector = np.array([magnitude, delta])


# distances = np.linalg.norm(values_train - np.array(x_opt, y_opt), axis=1)
# nearest_idx = np.argmin(distances)
# nearest_point = values_train[nearest_idx]

# print("Optimization successful:", res.success)
# print("Optimal point (original space):", x_opt)
# print("Training point corresponding to the optimal point:", nearest_point)
print(gpr.kernel_)

r_vals = np.linspace(0, 5, 50)         # magnitude
theta_vals = np.linspace(0, np.pi, 50) # direction
R, Theta = np.meshgrid(r_vals, theta_vals)

# === Convert to Cartesian coordinates. ===
X = R * np.cos(Theta)
Y = R * np.sin(Theta)

# === Concatenate and standardize. ===
XY = np.column_stack([X.ravel(), Y.ravel()])
XY_scaled = scaler_actions.transform(XY)

# === GPR prediction. ===
y_pred_scaled, y_std_scaled = gpr.predict(XY_scaled, return_std=True)
y_pred = scaler_values.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
y_std = y_std_scaled * scaler_values.scale_[0]

# === Reshape back to grid format. ===
Y_mean = y_pred.reshape(R.shape)
Y_upper = (y_pred + 2*y_std).reshape(R.shape)
Y_lower = (y_pred - 2*y_std).reshape(R.shape)

# Interactive Plotly figure.
fig = go.Figure()

# Predicted mean surface.
fig.add_trace(go.Surface(z=Y_mean, x=X, y=Y, colorscale='Viridis', name='Mean'))

# Upper confidence bound.
fig.add_trace(go.Surface(z=Y_upper, x=X, y=Y, colorscale='Blues', showscale=False, opacity=0.4, name='Mean + 2σ'))

# Lower confidence bound.
fig.add_trace(go.Surface(z=Y_lower, x=X, y=Y, colorscale='Blues', showscale=False, opacity=0.4, name='Mean - 2σ'))

# Training points.
fig.add_trace(go.Scatter3d(
    x=actions_train[:, 0], y=actions_train[:, 1], z=values_train,
    mode='markers',
    marker=dict(size=5, color='red'),
    name='Training Samples'
))

# Set figure properties.
fig.update_layout(
    title='3D Gaussian Process Regression with Confidence Intervals',
    scene=dict(
        xaxis_title='x',
        yaxis_title='y',
        zaxis_title='z'
    ),
    width=900,
    height=700
)

fig.show()
