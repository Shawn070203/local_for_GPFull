"""Use SKIGP to predict and visualize action values."""

import numpy as np
import pandas as pd
import ast
import torch
import gpytorch
import matplotlib.pyplot as plt

# Read data and assign column names.
df = pd.read_csv('/root/continuous-MCTS-aggregate-methods/gp_multi.csv', header=None, names=['state', 'action', 'value'])

target_state_str = "State({'x': 0.011974143981933593, 'y': 1.4103215312957762, 'vel_x': 1.212839412689209, 'vel_y': -0.026666676998138426, 'angle': -0.013868276961147785, 'vel_angular': -0.2747261762619019, 'left_contact': 0.0, 'right_contact': 0.0, 'game_over': False, 'awake': True})"
matched = df[df['state'] == target_state_str]


# Convert to arrays.
X_train = np.array([np.array(ast.literal_eval(a), dtype=np.float64) for a in matched['action']])
y_train = matched['value'].astype(np.float64).values

# print("y_train_scaled:", y_train_scaled)

# Convert to torch tensors
train_x = torch.tensor(X_train, dtype=torch.float32)
train_y = torch.tensor(y_train, dtype=torch.float32)
# Model training.
        # Define KISSGP model
class KISSGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(KISSGPModel, self).__init__(train_x, train_y, likelihood)
        
        # Automatically choose grid size
        grid_size = gpytorch.utils.grid.choose_grid_size(train_x)
        
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.GridInterpolationKernel(
                gpytorch.kernels.RBFKernel(), 
                grid_size=grid_size, 
                num_dims=2
            )
        )
        
        # Set kernel hyperparameters to match original implementation
        # Original: ConstantKernel(constant_value=0.233**2) * RBF(length_scale=2.71)
        # self.covar_module.outputscale = 0.233**2
        # self.covar_module.base_kernel.base_kernel.lengthscale = 2.71
        kernel = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(lengthscale=2.71)
        )
        kernel.outputscale = 0.233**2
        # WhiteKernel part.
    
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

# Initialize likelihood with noise level matching WhiteKernel
# Original: WhiteKernel(noise_level=0.899)
likelihood = gpytorch.likelihoods.GaussianLikelihood()
likelihood.noise = 0.899

# Create model
model = KISSGPModel(train_x, train_y, likelihood)

# Set to eval mode (no training/optimization)
model.eval()
likelihood.eval()
# model.train()
# likelihood.train()

# # Define optimizer (this optimizes all model parameters automatically)
# optimizer = torch.optim.Adam([
#     {'params': model.parameters()},
# ], lr=0.05)

# # Marginal Log-Likelihood loss
# mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

# # Training loop
# training_iters = 3000
# for i in range(training_iters):
#     optimizer.zero_grad()
#     output = model(train_x)
#     loss = -mll(output, train_y)
#     loss.backward()
#     print('Iter %d/%d - Loss: %.3f   lengthscale: %.3f   noise: %.3f' % (
#     i + 1, training_iters, loss.item(),
#      model.covar_module.base_kernel.base_kernel.lengthscale.item(),
#     model.likelihood.noise.item()
#     ))
#     optimizer.step()

# # Switch to eval mode for prediction
# model.eval()
# likelihood.eval()

# Define sampling resolution (n x n grid)
n = 50  # 50 means 2500 prediction points, adjust to control smoothness vs speed

# Generate test grid in (-1,1)x(-1,1)
test_x = torch.zeros(n*n, 2)
for i in range(n):
    for j in range(n):
        test_x[i*n + j][0] = -1.0 + 2.0 * (i / (n-1))  # x in [-1,1]
        test_x[i*n + j][1] = -1.0 + 2.0 * (j / (n-1))  # y in [-1,1]

# Predict
with torch.no_grad(), gpytorch.settings.fast_pred_var():
    observed_pred = likelihood(model(test_x))
    pred_mean = observed_pred.mean.view(n, n)  # reshape to grid

pred_mean_np = pred_mean.detach().numpy()

max_idx = pred_mean_np.argmax()
i_max = max_idx // n
j_max = max_idx % n

# Corresponding coordinates.
x_max = -1.0 + 2.0 * (i_max / (n-1))
y_max = -1.0 + 2.0 * (j_max / (n-1))

print("Maximum predicted value:", pred_mean_np[i_max, j_max])
print("Location (x, y):", x_max, y_max)

# Plot
plt.figure(figsize=(5, 4))
plt.imshow(pred_mean_np, extent=(-1, 1, -1, 1), origin='lower')
plt.colorbar(label="Predicted Value")
plt.title("KISSGP Predicted Surface")
plt.xlabel("x")
plt.ylabel("y")
plt.show()
save_path = "kissgp_prediction_heatmap.png"
plt.savefig(save_path, dpi=200)
print("Image saved to:", save_path)
