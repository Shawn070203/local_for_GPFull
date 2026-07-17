"""Run root-parallel MCTS in one-dimensional action-space environments using the RAPPORT MDP structure. Aggregation methods include GPR2P, Similarity Vote, Similarity Merge, and other baseline methods."""

from para_conti_algorithms.pendulum.pendulum import create_mdp as create_mdp_pendulum
from para_conti_algorithms.mountain_car.mountain_car import create_mdp as create_mdp_mount_car
from rapport_algorithms.markov.uct import UCTPW
from rapport_models.markov.state import State
from concurrent.futures import ProcessPoolExecutor, as_completed

from abc import ABC, abstractmethod
import numpy as np
import multiprocessing
from multiprocessing import Pool
import gc
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os
import random
import pandas as pd
import plotly.graph_objects as go
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import ast
import time
import torch
import gpytorch
import argparse
from typing import Dict, Any, List, Optional



class RP(ABC):
    """
        Class for Root Parallelization Algorithm.
    """
    def __init__(
            self, 
            seed: int, 
            algorithm: int, 
            jobs: int, 
            num_runs: int, 
            debug: bool = False,
            time: int = 100,
            uct_overrides: Optional[Dict[str, Any]] = None,
            algo_params: Optional[Dict[str, Any]] = None,
            pw_trials: int = 120,
        ) -> None:
            """
            Args:
                start: The start position of the agent.
                goal: The goal position of the agent.
                min_action_dist: The minimum distance an action could have.
                max_action_dist: The maximum distance a action could hace.
                seed: Control the algorithm behavior.
                algorithm: Number stands for choosing which akgorithm to run. 1->Similarity Vote, 2->Similaity Merge, 3->Max Merge, 4->Average Merge.
                jobs: How many threads to use.
                num_runs: How many parallel trees.
            """
            self._seed = seed
            self._algorithm = algorithm
            self._jobs = jobs
            self._num_runs = num_runs

            self._path = []
            self._total_steps = 0
            self._time = time
            self._rng = np.random.default_rng(seed)
            self._debug = debug
            self.agent_pool = multiprocessing.get_context("fork").Pool(processes=self._jobs)
            self._uct_overrides = uct_overrides or {}
            self._algo_params = algo_params or {}
            self._pw_trials = pw_trials
            # counters for comparing GP-ea vs Max Merge per trajectory
            self._ea_max_match_steps = 0
            self._ea_total_steps = 0

        
    def similarity_vote(self, best_actions, all_root_stats, gamma=5): 
        gamma = float(self._algo_params.get("gamma", gamma))
        q_values = []
        visit_counts = []
        action_values = []
        state = all_root_stats[0]._state
        actions=[]
        data = []
        for i in range(len(best_actions)):
            # I add 300 to make sure all q_values are positive.
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i])+300)
            actions.append(best_actions[i])
            action_str = best_actions[i]

        #     action = float(action_str.split('_')[1])
        #     data.append({
        #         'state': state,
        #         'action': action,
        #         'value': all_root_stats[i].get_Q_val(best_actions[i])
        #     })
        # filename = 'vote_best.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)

        for i in range(len(all_root_stats)):
            visit_counts.append(all_root_stats[i].num_state_action_visits(best_actions[i]))
        actions_vector = np.array([float(a.split('_')[1]) for a in actions])
        actions_vector = actions_vector.reshape(-1, 1) 
        q_values = np.array(q_values)
        visit_counts = np.array(visit_counts)

        K = np.exp(-gamma * np.linalg.norm(actions_vector[:, np.newaxis] - actions_vector, axis=2) ** 2)
        Kv = K @ np.array(q_values)
        best_index = np.argmax(Kv)
        return float(actions[best_index].split('_')[1])

    def similarity_merge(self, best_actions, all_root_stats, gamma=5): 
        gamma = float(self._algo_params.get("gamma", gamma))
        actions = []
        q_values = []
        visit_counts = []
        state = all_root_stats[0]._state
        data = []

        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                # prepare for data lists
                actions.append(action)
                q_values.append(stats.get_Q_val(action))
                visit_counts.append(stats.num_state_action_visits(action))

                # Record data.
                action_str = action
                value = stats.get_Q_val(action)
                action = float(action_str.split('_')[1])
                # data.append({
                #     'state': state,
                #     'action': action,
                #     'value': value
                # })

        actions_vector = np.array([float(a.split('_')[1]) for a in actions]) 
        q_values = np.array(q_values)
        visit_counts = np.array(visit_counts)

        # calculate similarity
        actions_vector_reshape = actions_vector.reshape(-1, 1)  # reshape to (n, 1)
        K = np.exp(-gamma * np.linalg.norm(actions_vector_reshape[:, np.newaxis] - actions_vector_reshape, axis=2) ** 2)
        N_sim = visit_counts + np.sum(K * visit_counts, axis=1) - np.diag(K) * visit_counts
        weighted_q = visit_counts * q_values + np.sum(K * (visit_counts * q_values), axis=1) - np.diag(K) * (visit_counts * q_values)
        Q_sim = weighted_q / N_sim
        best_index = np.argmax(Q_sim)

        # action_vector = actions_vector[best_index]
        # data.append({
        #     'state': state,
        #     'action': action_vector,
        # })
        # filename = 'merge.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)
        return actions_vector[best_index]
    
    def most_visited(self, best_actions, all_root_stats):
        actions = []
        visit_counts = []
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                # prepare for data lists
                actions.append(action)
                visit_counts.append(stats.num_state_action_visits(action))
        most_visited_index = np.argmax(visit_counts)
        return float(actions[most_visited_index].split('_')[1])

    def max_merge(self, best_actions, all_root_stats):
        q_values = []
        for i in range(len(best_actions)):
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i]))
        best_index = np.argmax(q_values)
        return float(best_actions[best_index].split('_')[1])

    def average_merge(self, best_actions, all_root_stats):
        actions = []
        for action in best_actions:  
            # action is a string
            actions.append(action)
        actions_vector = np.array([[float(a.split('_')[1]), float(a.split('_')[2])] for a in actions]) 
        # print(f"actions_vector: {actions_vector}")
        average_action = np.mean(actions_vector, axis=0)
        # print(f"average_action: {average_action}")
        action = f"teleport_{average_action[0]:.4f}_{average_action[1]:.4f}"
        return average_action

    def gaussian_process_best(self, best_actions, all_root_stats):
        state = all_root_stats[0]._state
        actions_xy = []
        q_values = []

        data = []
        # best actions.
        for i in range(len(best_actions)):
            action_str = best_actions[i]
            action = float(action_str.split('_')[1])
            actions_xy.append(action)
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i]))

        # GPR
        X_train = np.array(actions_xy)
        y_train = np.array(q_values)

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)  
        kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[0.8, 1.1]) # 0.5, 3.0 3.0 for lunar lander env. 0.5, 0.8 1.1 for random teleporter env.
        gpr = GaussianProcessRegressor(kernel=kernel, alpha=0.1, optimizer=None)

        gpr.fit(X_train_scaled, y_train_scaled)
        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            return -y_pred[0]
        
        x0 = np.zeros(X_train.shape[1])  
        # for pendulum env.
        bounds_orig = [(-2, 2)]
        # for lunar lander env.
        # bounds_orig = [(-1, 1), (-1, 1)]
        bounds_scaled = []
        for i, (low, high) in enumerate(bounds_orig):
            mean = scaler_X.mean_[i]
            # print("mean:", mean)
            scale = scaler_X.scale_[i]
            # print("scale:", scale)
            low_scaled = (low - mean) / scale
            high_scaled = (high - mean) / scale
            bounds_scaled.append((min(low_scaled, high_scaled), max(low_scaled, high_scaled)))
        res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')
        x_opt_scaled = res.x
        x_opt = scaler_X.inverse_transform([x_opt_scaled])[0]
        y_opt_pred_scaled = -res.fun
        y_opt_pred = scaler_y.inverse_transform([[y_opt_pred_scaled]])[0, 0]
        # print("choosen action:", x_opt)

        action_x= float(x_opt[0])
        action_vector = action_x
        # data.append({
        #     'state': state,
        #     'action': action_vector,
        # })
        # filename = 'gp_best.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)
        return action_vector

    def gaussian_process_all(self, best_actions, all_root_stats):
        state = all_root_stats[0]._state
        actions_xy = []        
        action_values = []
        data = []

        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                action_str = action
                value = stats.get_Q_val(action)
                action = float(action_str.split('_')[1])
                # recording multiple returns for an action.
                values = stats.get_action_values(action_str)
                for value in values:
                    actions_xy.append(action)
                    action_values.append(value)

        # GPR
        X_train = np.array(actions_xy).reshape(-1, 1) 
        y_train = np.array(action_values)
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)
        kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=2.5) # 0.5, 2.0 2.0 for single; 0.5, 4.0 4.0 for multi for lunar lander.
        # 0.5, 0.8 2.5 for random teleporter env. 0.5, 2.5 for mountain car env.
        # kernel = ConstantKernel(constant_value=0.233**2) * RBF(length_scale=2.71) + WhiteKernel(noise_level=0.899)
        # gpr = GaussianProcessRegressor(kernel=kernel, optimizer=None)
        gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        gpr.fit(X_train_scaled, y_train_scaled)

        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            return -y_pred[0]
        x0 = np.zeros(X_train.shape[1])  
        # for mountain car env.
        # bounds_orig = [(-1.0, 1.0)]
        # for pendulum env.
        bounds_orig = [(-2.0, 2.0)]

        bounds_scaled = []
        for i, (low, high) in enumerate(bounds_orig):
            mean = scaler_X.mean_[i]
            scale = scaler_X.scale_[i]
            low_scaled = (low - mean) / scale
            high_scaled = (high - mean) / scale
            bounds_scaled.append((min(low_scaled, high_scaled), max(low_scaled, high_scaled)))
        res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')
        x_opt_scaled = res.x
        x_opt = scaler_X.inverse_transform([x_opt_scaled])[0]
        y_opt_pred_scaled = -res.fun
        y_opt_pred = scaler_y.inverse_transform([[y_opt_pred_scaled]])[0, 0]

        action_x= float(x_opt[0])
        action_vector = action_x

        # data.append({
        #     'state': state,
        #     'action': action_vector,
        # })
        # filename = 'gp_multi.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)

        return action_vector

    def gaussian_process_all_variation(self, best_actions, all_root_stats, threshold=50):
        threshold = int(self._algo_params.get("threshold", threshold))
        state = all_root_stats[0]._state
        actions_xy = []
        q_values = []
        data = []

        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                action_str = action
                if len(stats.get_action_values(action_str)) >= threshold:
                    action = float(action_str.split('_')[1])
                    actions_xy.append(action)
                    q_values.append(stats.get_Q_val(action_str))
        # GPR
        actions_train = np.array(actions_xy).reshape(-1, 1) 
        values_train = np.array(q_values)
        
        scaler_actions = StandardScaler()
        scaler_values = StandardScaler()

        actions_train_scaled = scaler_actions.fit_transform(actions_train)
        values_train_scaled = scaler_values.fit_transform(values_train.reshape(-1, 1)).ravel()
        # kernel = ConstantKernel(constant_value=0.233**2) * RBF(length_scale=2.71) + WhiteKernel(noise_level=0.899)
        kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=2.5) # 0.5, 2.0 2.0 for single; 0.5, 4.0 4.0 for multi for lunar lander.
        # gpr = GaussianProcessRegressor(kernel=kernel, optimizer=None)
        gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        gpr.fit(actions_train_scaled, values_train_scaled)
        # print(gpr.kernel_)

        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            # the situation for considering the upper confidence bound.
            # mean, std = gpr.predict(x, return_std=True)
            # return -(mean[0] + 2.0 * std[0])
            return -y_pred[0]
        
        x0 = np.zeros(actions_train.shape[1])  
        bounds_orig = [(-2.0, 2.0)]
        # bounds_orig = [(-1.0, 1.0)]

        bounds_scaled = []
        for i, (low, high) in enumerate(bounds_orig):
            mean = scaler_actions.mean_[i]
            scale = scaler_actions.scale_[i]
            low_scaled = (low - mean) / scale
            high_scaled = (high - mean) / scale
            bounds_scaled.append((min(low_scaled, high_scaled), max(low_scaled, high_scaled)))
        res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')
        x_opt_scaled = res.x
        x_opt = scaler_actions.inverse_transform([x_opt_scaled])[0]
        y_opt_pred_scaled = -res.fun
        y_opt_pred = scaler_values.inverse_transform([[y_opt_pred_scaled]])[0, 0]

        action_x = float(x_opt[0])
        action_vector = action_x

        # data.append({
        #     'state': state,
        #     'action': action_vector,
        # })

        # filename = 'gp_multi_var.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)
        return action_vector

    def gaussian_process_kissgp(self, best_actions, all_root_stats):
        """
        KISSGP-based Gaussian Process for action selection.
        Uses GPyTorch's structured kernel interpolation for scalable exact GP inference.
        Maintains same input/output interface as gaussian_process_all.
        """
        state = all_root_stats[0]._state
        actions_xy = []
        action_values = []
        data=[]

        # Collect all actions and their values from all root stats
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:
                action_str = action
                # For lunar lander env
                action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]
                values = stats.get_action_values(action_str)
                for value in values:
                    actions_xy.append(action)
                    action_values.append(value)
                    # data.append({
                    #     'state': state,
                    #     'action': action,
                    #     'value': value
                    # })

        # Prepare training data
        actions_train = np.array(actions_xy)
        values_train = np.array(action_values)
        
        # Convert to torch tensors
        train_x = torch.tensor(actions_train, dtype=torch.float32)
        train_y = torch.tensor(values_train, dtype=torch.float32)
        
        # Define KISSGP model
        class KISSGPModel(gpytorch.models.ExactGP):
            def __init__(self, train_x, train_y, likelihood):
                super(KISSGPModel, self).__init__(train_x, train_y, likelihood)
                
                # Automatically choose grid size
                grid_size = gpytorch.utils.grid.choose_grid_size(train_x)
                
                self.mean_module = gpytorch.means.ZeroMean()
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
                kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(lengthscale=2.71))
                kernel.outputscale = 0.233**2
            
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

        # Switch to evaluation mode
        model.eval()
        likelihood.eval()
        
        n = int(self._algo_params.get("grid_n", 50))  # 50 means 2500 prediction points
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
        # Extract action components
        action_x, action_y = float(x_max), float(y_max)
        action_vector = np.array([action_x, action_y])
        # data.append({
        #     'state': state,
        #     'action': action_vector,
        # })

        # filename = 'kissgp_multi.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)
        return action_vector

    def single_MCTS(self, best_actions, all_root_stats):
        q_values = []
        for i in range(len(best_actions)):
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i]))
        # Set best_index to 0 to always choose the first tree's best action which is the same as single thread.
        best_index = 0
        # print(f"best_index: {best_index}")
        # print(f"best action: {best_actions[best_index]}")
        return float(best_actions[best_index].split('_')[1])

    def gaussian_process_all_variation_ea(self, best_actions, all_root_stats, threshold=50):
        threshold = int(self._algo_params.get("threshold", threshold))
        state = all_root_stats[0]._state
        actions_xy = []
        q_values = []
        data = []

        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                action_str = action
                if len(stats.get_action_values(action_str)) >= threshold:
                    action = float(action_str.split('_')[1])
                    actions_xy.append(action)
                    q_values.append(stats.get_Q_val(action_str))
        # GPR
        actions_train = np.array(actions_xy).reshape(-1, 1) 
        values_train = np.array(q_values)
        
        scaler_actions = StandardScaler()
        scaler_values = StandardScaler()

        actions_train_scaled = scaler_actions.fit_transform(actions_train)
        values_train_scaled = scaler_values.fit_transform(values_train.reshape(-1, 1)).ravel()
        kernel = ConstantKernel(constant_value=0.233**2) * RBF(length_scale=2.71) + WhiteKernel(noise_level=0.899)
        # kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=2.5) # 0.5, 2.0 2.0 for single; 0.5, 4.0 4.0 for multi for lunar lander.
        gpr = GaussianProcessRegressor(kernel=kernel, optimizer=None)
        # gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        gpr.fit(actions_train_scaled, values_train_scaled)
        # print(gpr.kernel_)

        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            # the situation for considering the upper confidence bound.
            # mean, std = gpr.predict(x, return_std=True)
            # return -(mean[0] + 2.0 * std[0])
            return -y_pred[0]
        
        x0 = np.zeros(actions_train.shape[1])  
        # bounds_orig = [(-2.0, 2.0)]
        bounds_orig = [(-1.0, 1.0)]

        bounds_scaled = []
        for i, (low, high) in enumerate(bounds_orig):
            mean = scaler_actions.mean_[i]
            scale = scaler_actions.scale_[i]
            low_scaled = (low - mean) / scale
            high_scaled = (high - mean) / scale
            bounds_scaled.append((min(low_scaled, high_scaled), max(low_scaled, high_scaled)))
        res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')
        x_opt_scaled = res.x
        x_opt = scaler_actions.inverse_transform([x_opt_scaled])[0]
        y_opt_pred_scaled = -res.fun
        y_opt_pred = scaler_values.inverse_transform([[y_opt_pred_scaled]])[0, 0]

        action_x = float(x_opt[0])
        target_point = action_x

        distances = np.linalg.norm(actions_train - target_point, axis=1)
        nearest_idx = np.argmin(distances)
        nearest_point = actions_train[nearest_idx]
        action_vector = nearest_point.item()


        # data.append({
        #     'state': state,
        #     'action': action_vector,
        # })

        # filename = 'gp_multi_var.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)
        return action_vector

    @staticmethod
    def instantiate_and_run(leaf_parallel_uct_args, init_state, pw_trials: int):
        pw_uct = UCTPW(**leaf_parallel_uct_args)
        pw_uct._mdp.set_initial_state(init_state)
        policy = pw_uct.run(trials=pw_trials, t=100000, initial_tree_level=0)
        
        best_action = policy[0].get_action(init_state)
        root_stats = pw_uct._node_stats[(init_state, 0)][(None, None)]
        # print(f"root_stats: {root_stats}")
        del pw_uct
        gc.collect()
        return (best_action, root_stats)

    def choose_action(self, current_state)->tuple:
        pw_uct_args_all = self.create_uctpw_args_all()
        parallel_inputs = [(pw_uct_args, current_state, self._pw_trials) for pw_uct_args in pw_uct_args_all]
        para_results = self.agent_pool.starmap(self.instantiate_and_run, parallel_inputs)
        best_actions, all_root_stats = zip(*para_results)

        swich = {
            1: self.similarity_vote,
            2: self.similarity_merge,
            3: self.max_merge,
            4: self.average_merge,
            5: self.most_visited,
            6: self.gaussian_process_best,
            7: self.gaussian_process_all,
            8: self.single_MCTS,
            9: self.gaussian_process_all_variation,  # Sparse GP version of GP all
            10: self.gaussian_process_kissgp,  # KISSGP-based GP
            11: self.gaussian_process_all_variation_ea
        }

        inference_start = time.perf_counter()
        best_action = swich[self._algorithm](best_actions, all_root_stats)
        inference_end = time.perf_counter()
        inference_time = inference_end - inference_start

        # Also compute the max-merge action for external comparison/analysis
        try:
            max_action = self.max_merge(best_actions, all_root_stats)
        except Exception:
            max_action = None

        return best_action, inference_time, max_action

    @abstractmethod
    def create_uctpw_args_all(self):
        pass

class mountain_car_RP(RP):
    def __init__(
            self,
            seed: int, 
            algorithm: int, 
            jobs: int, 
            num_runs: int, 
            debug: bool = False,
            time: int = 200
        ) -> None:
        super().__init__(seed=seed, algorithm=algorithm, jobs=jobs, num_runs=num_runs, debug=debug, time=time)
        self._mdp_example = create_mdp_mount_car(seed=seed)
        self._goal_prop = self._mdp_example.goal_proposition
        self._dead_end_prop = self._mdp_example.deadend_proposition
        self.init_state = self._mdp_example.to_state(self._mdp_example.mountainCar_model)


    def create_uctpw_args_all(self):
        seeds = self._rng.choice(np.arange(0, 100), self._num_runs, replace=False)

        pw_uct_args_all = []
        for i in range(self._num_runs):
            mdp = create_mdp_mount_car(seed=int(seeds[i]))
            obj_dict = {
                "name": "my_uct",
                "rollout": mdp.heuristic_rollout,
                # "rollout": mdp.widen_action_space,
                "reward": mdp.get_reward,
                "max": True,
                "goal_val": 0,
                "dead_end_val": 0
            }
            pw_uct_args_all.append(
                {
                    "objective": obj_dict,
                    "goal_prop": mdp.goal_proposition,
                    "dead_end_prop": mdp.deadend_proposition,
                    "mdp": mdp,
                    "uct_weight": self._uct_overrides.get("uct_weight", 2),
                    "uct_max_trial_length": self._uct_overrides.get("uct_max_trial_length", 200),
                    "black_box_sampler": mdp.sample_successor,
                    "debug": self._debug,
                    "B": self._uct_overrides.get("B", 5),
                    "C": self._uct_overrides.get("C", 1),
                    "alpha": self._uct_overrides.get("alpha", 0.2),
                    "beta": self._uct_overrides.get("beta", 1),
                    "rng": np.random.default_rng(seed=int(seeds[i])),
                    "rollout_steps": self._uct_overrides.get("rollout_steps", 100),
                    "debug": self._debug,
                }
            )

        return pw_uct_args_all

    def run(self):
        current_state = self.init_state
        # print(f"current_state: {current_state}")
        time_limit = self._time
        inference_time = 0.0
        trial_start = time.perf_counter()
        # reset EA vs Max counters for this trajectory
        self._ea_max_match_steps = 0
        self._ea_total_steps = 0
        while time_limit > 0:
            at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
            at_dead_end = self._dead_end_prop.cond.check_cond_sat(None, current_state)
            if at_goal or at_dead_end:
                self._path.append((current_state, (0, 0)))
                break
            best_action, inference_time_step, max_action = self.choose_action(current_state)
            inference_time += inference_time_step
            # Compare and update counts at each step.
            self._ea_total_steps += 1
            try:
                if max_action is not None and np.allclose(best_action, max_action, atol=1e-6):
                    self._ea_max_match_steps += 1
            except Exception:
                pass
            best_action_np = np.array([best_action])
            self._mdp_example.mountainCar_model.step(best_action_np)
            current_state = self._mdp_example.to_state(self._mdp_example.mountainCar_model)
            self._path.append((current_state, best_action))
            time_limit -= 1
            # print(f"time: {time}")
            # print(f"best_action: {best_action}")
            # print(f"curren_state: {current_state}\n")
        total_steps = self._time - time_limit
        # print(f"Total steps: {total_steps}")
        total_steps = self._time - time_limit
        trial_end = time.perf_counter()
        trial_time = trial_end - trial_start
        # report EA vs Max match percentage
        if self._ea_total_steps > 0:
            pct = self._ea_max_match_steps / self._ea_total_steps
            print(f"EA vs Max match: {self._ea_max_match_steps}/{self._ea_total_steps} ({pct:.2f})")
        else:
            print("EA vs Max match: no comparisons made this trajectory")
        return total_steps, at_goal, inference_time, trial_time

class pendulum_RP(RP):
    def __init__(
            self,
            seed: int, 
            algorithm: int, 
            jobs: int, 
            num_runs: int, 
            debug: bool = False,
            time: int = 100
        ) -> None:
        super().__init__(seed=seed, algorithm=algorithm, jobs=jobs, num_runs=num_runs, debug=debug, time=time)
        self._mdp_example = create_mdp_pendulum(seed=seed)
        self._goal_prop = self._mdp_example.goal_proposition
        self._dead_end_prop = self._mdp_example.deadend_proposition
        self.init_state = self._mdp_example.to_state(self._mdp_example.pendulum_model)

    def create_uctpw_args_all(self):
        seeds = self._rng.choice(np.arange(0, 100), self._num_runs, replace=False)

        pw_uct_args_all = []
        for i in range(self._num_runs):
            mdp = create_mdp_pendulum(seed=int(seeds[i]))
            obj_dict = {
                "name": "my_uct",
                "rollout": mdp.widen_action_space,
                "reward": mdp.get_reward,
                "max": True,
                "goal_val": 500,
                "dead_end_val":-100
            }
            pw_uct_args_all.append(
                {
                    "objective": obj_dict,
                    "goal_prop": mdp.goal_proposition,
                    "dead_end_prop": mdp.deadend_proposition,
                    "mdp": mdp,
                    "uct_weight": self._uct_overrides.get("uct_weight", 2),
                    "uct_max_trial_length": self._uct_overrides.get("uct_max_trial_length", 100),
                    # "uct_max_trial_length": 500,
                    "black_box_sampler": mdp.sample_successor,
                    "debug": self._debug,
                    "B": self._uct_overrides.get("B", 5),
                    "C": self._uct_overrides.get("C", 1),
                    "alpha": self._uct_overrides.get("alpha", 0.12),
                    # "alpha": 0.2,
                    "beta": self._uct_overrides.get("beta", 1),
                    "rng": np.random.default_rng(seed=int(seeds[i])),
                    "rollout_steps": self._uct_overrides.get("rollout_steps", 10),
                    "debug": self._debug,
                }
            )

        return pw_uct_args_all

    def run(self):
        current_state = self.init_state
        # print(f"current_state: {current_state}")
        time_limit = self._time
        inference_time = 0.0
        trial_start = time.perf_counter()
        # reset EA vs Max counters for this trajectory
        self._ea_max_match_steps = 0
        self._ea_total_steps = 0
        while time_limit > 0:
            at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
            at_dead_end = self._dead_end_prop.cond.check_cond_sat(None, current_state)
            if at_goal or at_dead_end:
                self._path.append((current_state, (0, 0)))
                break
            best_action, inference_time_step, max_action = self.choose_action(current_state)
            inference_time += inference_time_step
            # Compare and update counts at each step.
            self._ea_total_steps += 1
            try:
                if max_action is not None and np.allclose(best_action, max_action, atol=1e-6):
                    self._ea_max_match_steps += 1
            except Exception:
                pass
            best_action_np = np.array([best_action])
            self._mdp_example.pendulum_model.step(best_action_np)
            current_state = self._mdp_example.to_state(self._mdp_example.pendulum_model)
            self._path.append((current_state, best_action))
            time_limit -= 1
            # print(f"time: {time}")
            # print(f"best_action: {best_action}")
            # print(f"curren_state: {current_state}\n")
        total_steps = self._time - time_limit
        trial_end = time.perf_counter()
        trial_time = trial_end - trial_start
        # report EA vs Max match percentage
        if self._ea_total_steps > 0:
            pct = self._ea_max_match_steps / self._ea_total_steps
            print(f"EA vs Max match: {self._ea_max_match_steps}/{self._ea_total_steps} ({pct:.2f})")
        else:
            print("EA vs Max match: no comparisons made this trajectory")
        return total_steps, at_goal, inference_time, trial_time

def run_single_trial(seed, algo, env, jobs, num_runs, time_limit, uct_overrides, algo_overrides, pw_trials):
    if env == "pendulum":
        rp = pendulum_RP(seed=seed, algorithm=algo, jobs=jobs, num_runs=num_runs, time=time_limit, debug=False, )
    else:
        rp = mountain_car_RP(seed=seed, algorithm=algo, jobs=jobs, num_runs=num_runs, time=time_limit, debug=False, )
    # patch overrides
    rp._uct_overrides = uct_overrides or {}
    rp._algo_params = algo_overrides or {}
    rp._pw_trials = pw_trials
    result, at_goal, inference_time, trial_time = rp.run()
    # Return EA vs Max statistics for aggregation in the main flow.
    ea_max = getattr(rp, '_ea_max_match_steps', 0)
    ea_total = getattr(rp, '_ea_total_steps', 0)
    return result, at_goal, inference_time, trial_time, ea_max, ea_total

def algo_name(algo: int) -> str:
    if algo == 1:
        return "Similarity Vote"
    if algo == 2:
        return "Similarity Merge"
    if algo == 3:
        return "Max"
    if algo == 4:
        return "Average"
    if algo == 5:
        return "Most Visited"
    if algo == 6:
        return "GP Best"
    if algo == 7:
        return "GP Full"
    if algo == 8:
        return "Single MCTS"
    if algo == 9:
        return "GP All Variation"
    if algo == 10:
        return "GP KISSGP"
    if algo == 11:
        return "GP All Variation ea"
    return f"Algo {algo}"

def parse_overrides(kvs: List[str]) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    for kv in kvs or []:
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        k = k.strip()
        v = v.strip()
        # try to cast numeric types
        try:
            if "." in v:
                overrides[k] = float(v)
            else:
                overrides[k] = int(v)
        except ValueError:
            # keep as string/bool-like
            if v.lower() in ("true", "false"):
                overrides[k] = v.lower() == "true"
            else:
                overrides[k] = v
    return overrides

def main():
    parser = argparse.ArgumentParser(description="Root Parallel 1D experiments CLI")
    parser.add_argument("--env", choices=["mountain_car", "pendulum"], default="mountain_car", help="Environment to run")
    parser.add_argument("--algo", type=int, default=9, help="Algorithm id (1..10)")
    parser.add_argument("--trials", type=int, default=30, help="Number of trials (seeds)")
    parser.add_argument("--pw-trials", type=int, default=120, help="Number of tree-search trials inside pw_uct.run(trials=...)")
    parser.add_argument("--jobs", type=int, default=4, help="Worker processes inside each trial")
    parser.add_argument("--num-runs", type=int, default=8, help="Parallel trees per trial")
    parser.add_argument("--time", type=int, default=200, help="Time steps per episode")
    parser.add_argument("--seeds", type=str, default="", help="Comma-separated custom seed list (overrides --trials)")
    parser.add_argument("--max-workers", type=int, default=4, help="Max processes for parallel trials")
    parser.add_argument("--override", nargs="*", default=[], help="Override UCT params, e.g. B=5 C=1 alpha=0.2 uct_weight=2 rollout_steps=100 uct_max_trial_length=200")
    parser.add_argument("--algo-override", nargs="*", default=[], help="Override algorithm params, e.g. gamma=5 num_inducing_points=100 grid_n=60")
    parser.add_argument("--output", type=str, default="Mountain_car_sensitivity(11.16).csv", help="CSV output path")
    args = parser.parse_args()

    if args.env == "pendulum" and args.time == 200:
        # default time align with pendulum defaults if user didn't override explicitly
        args.time = 100

    overrides = parse_overrides(args.override)
    algo_overrides = parse_overrides(args.algo_override)

    # seeds
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        random.seed(42)
        seeds = random.sample(range(1, 101), args.trials)

    results = []
    print(f"Environment: {args.env} | Algorithm: {args.algo} ({algo_name(args.algo)})")
    print(f"Trials: {len(seeds)} | jobs: {args.jobs} | num_runs: {args.num_runs} | time: {args.time}")
    if overrides:
        print(f"Overrides: {overrides}")
    if algo_overrides:
        print(f"Algo overrides: {algo_overrides}")

    results_list = []
    success_num = 0
    count = 0
    total_inference_time = 0.0
    total_trial_time = 0.0
    total_ea_max_match_steps = 0
    total_ea_total_steps = 0
    with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(run_single_trial, seed, args.algo, "pendulum" if args.env == "pendulum" else "mountain_car",
                            args.jobs, args.num_runs, args.time, overrides, algo_overrides, args.pw_trials): seed
            for seed in seeds
        }
        for future in as_completed(futures):
            seed = futures[future]
            res = future.result()
            # Support old and new return formats. A 6-tuple includes EA stats.
            if isinstance(res, (list, tuple)) and len(res) >= 6:
                result, at_goal, inference_time, trial_time, ea_max, ea_total = res[:6]
            else:
                result, at_goal, inference_time, trial_time = res
                ea_max, ea_total = 0, 0

            total_inference_time += inference_time
            total_trial_time += trial_time
            # success criteria by env
            if args.env == "mountain_car":
                if result < args.time and at_goal:
                    success_num += 1
            else:  # pendulum
                if result < args.time and at_goal:
                    success_num += 1
            results_list.append(result)
            count += 1
            # Accumulate EA vs Max stats and record each trial's match ratio when comparison data exists.
            total_ea_max_match_steps += int(ea_max)
            total_ea_total_steps += int(ea_total)
            if ea_total > 0:
                if 'ea_match_fracs' not in locals():
                    ea_match_fracs = []
                ea_match_fracs.append(float(ea_max) / float(ea_total))
            print(f"Completed trial {count}/{len(seeds)} (seed={seed}) -> result={result}, goal={at_goal}")
    print(f"Total trials: {count}")
    print(f"Result: {results_list}\n")
    aver_inference_time = total_inference_time / count
    aver_trial_time = total_trial_time / count
    success_rate = success_num / len(seeds)
    print(f"Average inference time: {aver_inference_time:.2f} seconds")
    print(f"Average trial time: {aver_trial_time:.2f} seconds")
    print(f"Success rate: {success_rate}\n")

    # If per-seed ratio data exists, print the mean agreement rate.
    if 'ea_match_fracs' in locals() and len(ea_match_fracs) > 0:
        mean_match = float(np.mean(ea_match_fracs))
        print(f"Mean action agreement across seeds: {mean_match:.4f}")
    else:
        print("No per-seed action comparison data available to compute mean.")

    algo_str = algo_name(args.algo)
    # expose threshold (for algo=9 GP All Variation) if provided; else default to 1
    threshold_val = int(algo_overrides.get("threshold", 1)) if isinstance(algo_overrides.get("threshold", 1), (int, float, str)) else 1
    results.append({
        "threshold": threshold_val,
        "trial": args.pw_trials,
        "algorithm": algo_str,
        "success_rate": success_rate,
        "results": results_list,
        "average_inference_time": aver_inference_time,
        "average_trial_time": aver_trial_time,
    })
    df = pd.DataFrame(results)
    output_file = args.output
    df.to_csv(output_file, mode='a', index=False, header=not pd.io.common.file_exists(output_file))
    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()
