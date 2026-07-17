"""Run root-parallel MCTS in two-dimensional action-space environments using the RAPPORT MDP structure. Aggregation methods include GPR2P, Similarity Vote, Similarity Merge, and other baseline methods."""

from rapport_domains.noisy_teleporter import create_mdp as create_mdp_noisy_teleporter
from para_conti_algorithms.lunar_lander.lunar_lander import create_mdp as create_mdp_lunar, Lander_model, LunarLander
from rapport_algorithms.markov.uct import UCTPW
from rapport_models.markov.state import State
from concurrent.futures import ProcessPoolExecutor, as_completed

import os
os.environ["PYTHONHASHSEED"] = "0"
from abc import ABC, abstractmethod
import numpy as np
import multiprocessing
from multiprocessing import Pool
import gc
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime

import random
import pandas as pd
import plotly.graph_objects as go
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import time
import torch
import gpytorch
from typing import Dict, Any, Optional, List
import argparse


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
            pw_trials: int = 136,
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


        
    def similarity_vote(self, best_actions, all_root_stats, gamma=25):
        gamma = float(self._algo_params.get("gamma", gamma))
        q_values = []
        visit_counts = []
        action_values = []
        state = all_root_stats[0]._state
        actions=[]
        data = []

        # best-action version.
        for i in range(len(best_actions)):
            # I add 300 to the q_values to make sure they are all positive(lunar lander environment) 
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i])+300)
            # q_values.append(all_root_stats[i].get_Q_val(best_actions[i]))
            actions.append(best_actions[i])
            action_str = best_actions[i]
            # For random teleporter env. Record data.
            # r = float(action_str.split('_')[1])
            # theta = float(action_str.split('_')[2])
            # action = [float(r * np.cos(theta)), float(r * np.sin(theta))]
            # for lunar lander env.
            action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]

            # values = all_root_stats[i].get_action_values(action_str)
            # for value in values:
            #     data.append({
            #         'state': state,
            #         'action': action,
            #         'value': value
            #     })
            # data.append({
            #     'state': state,
            #     'action': action,
            #     'value': all_root_stats[i].get_Q_val(best_actions[i])+300
            # })
        # filename = 'vote_best_original.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)

        for i in range(len(all_root_stats)):
            visit_counts.append(all_root_stats[i].num_state_action_visits(best_actions[i]))
        # print(f"best_actions_xy: {best_actions_xy}")
        # print(f"q_values: {q_values}")
        # print(f"visit_counts: {visit_counts}")
        # print(f"action_values: {action_values}")

        # Actions transformed into xy coordinate for lunar lander env.
        actions_vector = np.array([[float(a.split('_')[1]), float(a.split('_')[2])] for a in actions]) 
        # # Actions transformed into xy coordinate for random_teleporter env.
        # actions_vector = np.array([
        #     [float(a.split('_')[1]) * np.cos(float(a.split('_')[2])),
        #     float(a.split('_')[1]) * np.sin(float(a.split('_')[2]))]
        #     for a in actions
        # ])
        q_values = np.array(q_values)
        visit_counts = np.array(visit_counts)


        # print(f"best_actions_xy: {best_actions_xy}")
        # print(f"q_values: {q_values}")
        K = np.exp(-gamma * np.linalg.norm(actions_vector[:, np.newaxis] - actions_vector, axis=2) ** 2)
        # print(f"K: {K}")
        Kv = K @ np.array(q_values)
        # print(f"Kv: {Kv}")

        best_index = np.argmax(Kv)
        # print(f"best_index: {best_index}\n")
        return np.array([float(actions[best_index].split('_')[1]), float(actions[best_index].split('_')[2])])

    def similarity_merge(self, best_actions, all_root_stats, gamma=1.5):
        gamma = float(self._algo_params.get("gamma", gamma))
        # print(f"best_actions: {best_actions}")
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

                # # For random teleporter env.
                r = float(action_str.split('_')[1])
                theta = float(action_str.split('_')[2])
                action = [float(r * np.cos(theta)), float(r * np.sin(theta))]

                # For lunar lander env.
                # action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]

        #         data.append({
        #             'state': state,
        #             'action': action,
        #             'value': value
        #         })
        # filename = 'merge_multi.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)
        # print(f"actions: {actions}")
        # print(f"q_values: {q_values}")
        # print(f"visit_counts: {visit_counts}")
        # print(f"best_actions: {best_actions}")
        # print(f"action_values: {action_values}")

        actions_vector = np.array([[float(a.split('_')[1]), float(a.split('_')[2])] for a in actions]) 
        q_values = np.array(q_values)
        visit_counts = np.array(visit_counts)
        # calculate similarity
        # For random teleporter env.
        K = np.exp(-gamma * (actions_vector[:, np.newaxis, 0]**2 + actions_vector[:, 0]**2 - 2 * actions_vector[:, np.newaxis, 0] * actions_vector[:, 0] * np.cos(actions_vector[:, np.newaxis, 1] - actions_vector[:, 1])))

        # For lunar_lander env.
        # K = np.exp(-gamma * np.linalg.norm(actions_vector[:, np.newaxis] - actions_vector, axis=2) ** 2)

        # print(f"K: {K}")
        N_sim = visit_counts + np.sum(K * visit_counts, axis=1) - np.diag(K) * visit_counts
        # print(f"N_sim: {N_sim}")
        
        weighted_q = visit_counts * q_values + np.sum(K * (visit_counts * q_values), axis=1) - np.diag(K) * (visit_counts * q_values)
        Q_sim = weighted_q / N_sim
        # print(f"Q_sim: {Q_sim}")
        # choose the best action
        best_index = np.argmax(Q_sim)
        # print(f"choosen_vector: {actions_vector[best_index]}\n")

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
        return np.array([float(actions[most_visited_index].split('_')[1]), float(actions[most_visited_index].split('_')[2])])

    def max_merge(self, best_actions, all_root_stats):
        q_values = []
        for i in range(len(best_actions)):
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i]))
            # print(f"Q value: {all_root_stats[i].get_Q_val(best_actions[i])}")
            # print(f"Action: {best_actions[i]}")
        best_index = np.argmax(q_values)
        # print(f"best_index: {best_index}")
        # print(f"best action: {best_actions[best_index]}")
        return np.array([float(best_actions[best_index].split('_')[1]), float(best_actions[best_index].split('_')[2])])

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
        action_values = []

        data = []
        # best actions.
        for i in range(len(best_actions)):
            # I add 300 to the q_values to make sure they are all positive(lunar lander environment) originally add 300, needs to be 600
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i])+300)
            # q_values.append(all_root_stats[i].get_Q_val(best_actions[i]))

            action_str = best_actions[i]
            # For random teleporter env. Record data.
            # r = float(action_str.split('_')[1])
            # theta = float(action_str.split('_')[2])
            # action = [float(r * np.cos(theta)), float(r * np.sin(theta))]

            # For lunar lander env.
            action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]

            # Comment this line when recording multiple returns for an action. 
            actions_xy.append(action)
            # # recording multiple returns for an action.
            values = all_root_stats[i].get_action_values(action_str)
            # for value in values:
            #     actions_xy.append(action)
            #     action_values.append(value)
        # GPR
        X_train = np.array(actions_xy)
        y_train = np.array(q_values)
        # y_train = np.array(action_values)
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        # print("X_train:", X_train)
        # print("y_train:", y_train)
        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)  
        kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[3.0, 3.0]) #single: 0.5, 3.0 3.0
        # kernel = ConstantKernel(1.0) * Matern(length_scale=[8.0, 8.0], nu=1.5)  

        gpr = GaussianProcessRegressor(kernel=kernel, alpha=0.1, optimizer=None)
        # gpr.fit(X_train, y_train)
        gpr.fit(X_train_scaled, y_train_scaled)
        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            return -y_pred[0]
        x0 = np.zeros(X_train.shape[1])  
        # for random telepoter env.
        # bounds_orig = [(-2, 4), (0, 4)]
        # for lunar lander env.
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
        res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')
        x_opt_scaled = res.x
        x_opt = scaler_X.inverse_transform([x_opt_scaled])[0]
        y_opt_pred_scaled = -res.fun
        y_opt_pred = scaler_y.inverse_transform([[y_opt_pred_scaled]])[0, 0]
        # print("choosen action:", x_opt)

        action_x, action_y = float(x_opt[0]), float(x_opt[1])
        # for random teleporter env.
        # magnitude = np.sqrt(action_x**2 + action_y**2)
        # delta = np.arctan2(action_y, action_x)
        # action_vector = np.array([magnitude, delta])
        # for lunar lander env.
        action_vector = np.array([action_x, action_y])
        data.append({
            'state': state,
            'action': action_vector,
        })
        filename = 'gp_best.csv'
        write_header = not os.path.exists(filename)
        df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)
        return action_vector

    def gaussian_process_all(self, best_actions, all_root_stats):
        state = all_root_stats[0]._state
        actions_xy = []
        q_values = []
        action_values = []

        data = []
        # all actions.
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                q_values.append(stats.get_Q_val(action))
                # action_values.append((action, stats.get_action_values(action)))
                action_str = action

                # For random teleporter env. Record data.
                # value = stats.get_Q_val(action)
                # r = float(action_str.split('_')[1])
                # theta = float(action_str.split('_')[2])
                # action = [float(r * np.cos(theta)), float(r * np.sin(theta))]

                # For lunar lander env.
                action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]
                values = stats.get_action_values(action_str)
                for value in values:
                    actions_xy.append(action)
                    action_values.append(value)
                    data.append({
                        'state': state,
                        'action': action,
                        'value': value
                    })

        # GPR
        actions_train = np.array(actions_xy)
        values_train = np.array(action_values)
        scaler_actions = StandardScaler()
        scaler_values = StandardScaler()

        actions_train_scaled = scaler_actions.fit_transform(actions_train)
        values_train_scaled = scaler_values.fit_transform(values_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)
        kernel = ConstantKernel(constant_value=0.233**2) * RBF(length_scale=2.71) + WhiteKernel(noise_level=0.899)
        # kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[2.5, 5.0]) # 0.5, 2.0 2.0 for single; 0.5, 2.5 5.0 for multi for lunar lander.  # 0.5, 1.1 1.1 for random teleporter env.
        # gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        gpr = GaussianProcessRegressor(kernel=kernel, optimizer=None)
        # gpr = GaussianProcessRegressor(kernel=kernel)
        gpr.fit(actions_train_scaled, values_train_scaled)
        # print(gpr.kernel_)


        def objective_polar(params):
            r_scaled, theta = params  # Use the scaled value for r and keep theta in its original units.

            r = r_scaled * scale_r + mean_r

            x = r * np.cos(theta)
            y = r * np.sin(theta)

            xy_scaled = (np.array([[x, y]]) - scaler_actions.mean_) / scaler_actions.scale_
            y_pred = gpr.predict(xy_scaled)
            return -y_pred[0] 
        
        # x0 = [2.0, np.pi/2]  
        # # for random telepoter env.
        # bounds_orig = [(0, 5), (0, np.pi)]
        # # Compute magnitude statistics.
        # magnitudes = np.sqrt(actions_train[:, 0]**2 + actions_train[:, 1]**2)
        # mean_r = np.mean(magnitudes)
        # scale_r = np.std(magnitudes)
        # low_scaled = (bounds_orig[0][0] - mean_r) / scale_r
        # high_scaled = (bounds_orig[0][1] - mean_r) / scale_r
        # bounds_scaled = [(min(low_scaled, high_scaled), max(low_scaled, high_scaled)),  # For r.
        #                 bounds_orig[1]] 
        # x0_scaled = [(x0[0] - mean_r) / scale_r, x0[1]]
        # res = minimize(objective_polar, x0=x0_scaled, bounds=bounds_scaled, method='L-BFGS-B')
        # r_opt_scaled, theta_opt = res.x
        # r_opt = r_opt_scaled * scale_r + mean_r  # Inverse-normalize.
        # x_opt = r_opt * np.cos(theta_opt)
        # y_opt = r_opt * np.sin(theta_opt)
        # action_x, action_y = float(x_opt), float(y_opt)
        # magnitude = np.sqrt(action_x**2 + action_y**2)
        # delta = np.arctan2(action_y, action_x)
        # action_vector = np.array([magnitude, delta])


        # for lunar lander env.
        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            # the situation for considering the upper confidence bound.
            # mean, std = gpr.predict(x, return_std=True)
            # return -(mean[0] + 2.0 * std[0])
            return -y_pred[0]
        x0 = [0, 0]
        bounds_orig = [(-1, 1), (-1, 1)]
        bounds_scaled = []
        for i, (low, high) in enumerate(bounds_orig):
            mean = scaler_actions.mean_[i]
            # print("mean:", mean)
            scale = scaler_actions.scale_[i]
            # print("scale:", scale)
            low_scaled = (low - mean) / scale
            high_scaled = (high - mean) / scale
            bounds_scaled.append((min(low_scaled, high_scaled), max(low_scaled, high_scaled)))
        res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')
        x_opt_scaled = res.x
        x_opt = scaler_actions.inverse_transform([x_opt_scaled])[0]
        y_opt_pred_scaled = -res.fun
        y_opt_pred = scaler_values.inverse_transform([[y_opt_pred_scaled]])[0, 0]
        # print("choosen action:", x_opt)

        action_x, action_y = float(x_opt[0]), float(x_opt[1])
        action_vector = np.array([action_x, action_y]) 

        # print(f"action_vector: {action_vector}")
        # data.append({
        #     'state': state,
        #     'action': action_vector,
        # })

        filename = 'gp_multi.csv'
        write_header = not os.path.exists(filename)
        df = pd.DataFrame(data)
        df.to_csv(filename, mode='a', header=write_header, index=False)
        return action_vector

    def gaussian_process_all_variation(self, best_actions, all_root_stats, num_inducing_points=50):
        threshold = int(self._algo_params.get("threshold", 1))  # Note: original default was 1, but root_parallel_1d uses threshold=50
        max_action_dist = float(self._algo_params.get("max_action_dist", 5.0))
        state = all_root_stats[0]._state
        actions_xy = []
        q_values = []
        action_values = []

        data = []
        # all actions.
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                action_str = action
                if len(stats.get_action_values(action_str)) >= threshold:
                    q_values.append(stats.get_Q_val(action))

                    # For random teleporter env. Record data.
                    # r = float(action_str.split('_')[1])
                    # theta = float(action_str.split('_')[2])
                    # action = [float(r * np.cos(theta)), float(r * np.sin(theta))]
                    # actions_xy.append(action)


                    # For lunar lander env.
                    action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]
                    actions_xy.append(action)

        # GPR
        actions_train = np.array(actions_xy)
        values_train = np.array(q_values)
        
        scaler_actions = StandardScaler()
        scaler_values = StandardScaler()

        actions_train_scaled = scaler_actions.fit_transform(actions_train)
        values_train_scaled = scaler_values.fit_transform(values_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)
        kernel = ConstantKernel(constant_value=0.233**2) * RBF(length_scale=2.71) + WhiteKernel(noise_level=0.899)
        # kernel = ConstantKernel(constant_value=0.533**2) * RBF(length_scale=2.61) + WhiteKernel(noise_level=0.899)
        # kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e1))
        gpr = GaussianProcessRegressor(kernel=kernel, optimizer=None)
        # gpr = GaussianProcessRegressor(kernel=kernel)
        # gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        # gpr.fit(X_train, y_train)
        gpr.fit(actions_train_scaled, values_train_scaled)
        # print(gpr.kernel_)

        # def objective_polar(params):
        #     r_scaled, theta = params  # Use the scaled value for r and keep theta in its original units.

        #     r = r_scaled * scale_r + mean_r

        #     x = r * np.cos(theta)
        #     y = r * np.sin(theta)

        #     xy_scaled = (np.array([[x, y]]) - scaler_actions.mean_) / scaler_actions.scale_
        #     y_pred = gpr.predict(xy_scaled)
        #     return -y_pred[0] 
        
        # x0 = [2.0, np.pi/2]  
        # # for random telepoter env.
        # # bounds_orig = [(0, 5), (0, np.pi)]
        # bounds_orig = [(0, max_action_dist), (0, np.pi)]
        # # Compute magnitude statistics.
        # magnitudes = np.sqrt(actions_train[:, 0]**2 + actions_train[:, 1]**2)
        # mean_r = np.mean(magnitudes)
        # scale_r = np.std(magnitudes)
        # low_scaled = (bounds_orig[0][0] - mean_r) / scale_r
        # high_scaled = (bounds_orig[0][1] - mean_r) / scale_r
        # bounds_scaled = [(min(low_scaled, high_scaled), max(low_scaled, high_scaled)),  # For r.
        #                 bounds_orig[1]] 
        # x0_scaled = [(x0[0] - mean_r) / scale_r, x0[1]]
        # res = minimize(objective_polar, x0=x0_scaled, bounds=bounds_scaled, method='L-BFGS-B')
        # r_opt_scaled, theta_opt = res.x
        # r_opt = r_opt_scaled * scale_r + mean_r  # Inverse-normalize.
        # x_opt = r_opt * np.cos(theta_opt)
        # y_opt = r_opt * np.sin(theta_opt)
        # action_x, action_y = float(x_opt), float(y_opt)
        # magnitude = np.sqrt(action_x**2 + action_y**2)
        # delta = np.arctan2(action_y, action_x)
        # action_vector = np.array([magnitude, delta])


        # for lunar lander env.
        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            # the situation for considering the upper confidence bound.
            # mean, std = gpr.predict(x, return_std=True)
            # return -(mean[0] + 2.0 * std[0])
            return -y_pred[0]
        x0 = [0, 0]
        bounds_orig = [(-1, 1), (-1, 1)]
        bounds_scaled = []
        for i, (low, high) in enumerate(bounds_orig):
            mean = scaler_actions.mean_[i]
            # print("mean:", mean)
            scale = scaler_actions.scale_[i]
            # print("scale:", scale)
            low_scaled = (low - mean) / scale
            high_scaled = (high - mean) / scale
            bounds_scaled.append((min(low_scaled, high_scaled), max(low_scaled, high_scaled)))
        res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')
        x_opt_scaled = res.x
        x_opt = scaler_actions.inverse_transform([x_opt_scaled])[0]
        y_opt_pred_scaled = -res.fun
        y_opt_pred = scaler_values.inverse_transform([[y_opt_pred_scaled]])[0, 0]
        # print("choosen action:", x_opt)

        action_x, action_y = float(x_opt[0]), float(x_opt[1])
        action_vector = np.array([action_x, action_y]) 

        # print(f"action_vector: {action_vector}")
        # data.append({
        #     'state': state,
        #     'action': action_vector,
        # })

        # filename = 'gp_multi.csv'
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
        
        n = int(self._algo_params.get("grid_n", 50))  # 50 means 2500 prediction points, adjust to control smoothness vs speed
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
            # print(f"Q value: {all_root_stats[i].get_Q_val(best_actions[i])}")
            # print(f"Action: {best_actions[i]}")
        # Set best_index to 0 to always choose the first tree's best action which is the same as single thread.
        best_index = 0
        # print(f"best_index: {best_index}")
        # print(f"best action: {best_actions[best_index]}")
        return np.array([float(best_actions[best_index].split('_')[1]), float(best_actions[best_index].split('_')[2])])

    def gaussian_process_all_variation_ea(self, best_actions, all_root_stats):
        threshold = int(self._algo_params.get("threshold", 1))  # Note: original default was 1, but root_parallel_1d uses threshold=50
        max_action_dist = float(self._algo_params.get("max_action_dist", 5.0))
        state = all_root_stats[0]._state
        actions_xy = []
        q_values = []
        action_values = []

        data = []
        # all actions.
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                action_str = action
                if len(stats.get_action_values(action_str)) >= threshold:
                    q_values.append(stats.get_Q_val(action))

                    # # For random teleporter env. Record data.
                    # r = float(action_str.split('_')[1])
                    # theta = float(action_str.split('_')[2])
                    # action = [float(r * np.cos(theta)), float(r * np.sin(theta))]
                    # actions_xy.append(action)


                    # For lunar lander env.
                    action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]
                    actions_xy.append(action)

        # GPR
        actions_train = np.array(actions_xy)
        values_train = np.array(q_values)
        
        scaler_actions = StandardScaler()
        scaler_values = StandardScaler()

        actions_train_scaled = scaler_actions.fit_transform(actions_train)
        values_train_scaled = scaler_values.fit_transform(values_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)
        kernel = ConstantKernel(constant_value=0.233**2) * RBF(length_scale=2.71) + WhiteKernel(noise_level=0.899)
        # kernel = ConstantKernel(constant_value=0.533**2) * RBF(length_scale=2.61) + WhiteKernel(noise_level=0.899)
        # kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e1))
        gpr = GaussianProcessRegressor(kernel=kernel, optimizer=None)
        # gpr = GaussianProcessRegressor(kernel=kernel)
        # gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        # gpr.fit(X_train, y_train)
        gpr.fit(actions_train_scaled, values_train_scaled)
        # print(gpr.kernel_)

        # def objective_polar(params):
        #     r_scaled, theta = params  # Use the scaled value for r and keep theta in its original units.

        #     r = r_scaled * scale_r + mean_r

        #     x = r * np.cos(theta)
        #     y = r * np.sin(theta)

        #     xy_scaled = (np.array([[x, y]]) - scaler_actions.mean_) / scaler_actions.scale_
        #     y_pred = gpr.predict(xy_scaled)
        #     return -y_pred[0] 
        
        # x0 = [2.0, np.pi/2]  
        # # for random telepoter env.
        # bounds_orig = [(0, max_action_dist), (0, np.pi)]
        # # Compute magnitude statistics.
        # magnitudes = np.sqrt(actions_train[:, 0]**2 + actions_train[:, 1]**2)
        # mean_r = np.mean(magnitudes)
        # scale_r = np.std(magnitudes)
        # low_scaled = (bounds_orig[0][0] - mean_r) / scale_r
        # high_scaled = (bounds_orig[0][1] - mean_r) / scale_r
        # bounds_scaled = [(min(low_scaled, high_scaled), max(low_scaled, high_scaled)),  # For r.
        #                 bounds_orig[1]] 
        # x0_scaled = [(x0[0] - mean_r) / scale_r, x0[1]]
        # res = minimize(objective_polar, x0=x0_scaled, bounds=bounds_scaled, method='L-BFGS-B')
        # r_opt_scaled, theta_opt = res.x
        # r_opt = r_opt_scaled * scale_r + mean_r  # Inverse-normalize.
        # x_opt = r_opt * np.cos(theta_opt)
        # y_opt = r_opt * np.sin(theta_opt)
        # action_x, action_y = float(x_opt), float(y_opt)
        # target_point = np.array([action_x, action_y])
        # print("choosen action:", x_opt)

        # for lunar lander env.
        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            # the situation for considering the upper confidence bound.
            # mean, std = gpr.predict(x, return_std=True)
            # return -(mean[0] + 2.0 * std[0])
            return -y_pred[0]
        x0 = [0, 0]
        bounds_orig = [(-1, 1), (-1, 1)]
        bounds_scaled = []
        for i, (low, high) in enumerate(bounds_orig):
            mean = scaler_actions.mean_[i]
            # print("mean:", mean)
            scale = scaler_actions.scale_[i]
            # print("scale:", scale)
            low_scaled = (low - mean) / scale
            high_scaled = (high - mean) / scale
            bounds_scaled.append((min(low_scaled, high_scaled), max(low_scaled, high_scaled)))
        res = minimize(objective, x0=x0, bounds=bounds_scaled, method='L-BFGS-B')
        x_opt_scaled = res.x
        x_opt = scaler_actions.inverse_transform([x_opt_scaled])[0]
        y_opt_pred_scaled = -res.fun
        y_opt_pred = scaler_values.inverse_transform([[y_opt_pred_scaled]])[0, 0]
        # print("choosen action:", x_opt)

        action_x, action_y = float(x_opt[0]), float(x_opt[1])
        target_point = np.array([action_x, action_y]) 

        # Case for choosing the nearest legal action.
        distances = np.linalg.norm(actions_train - target_point, axis=1)
        nearest_idx = np.argmin(distances)
        nearest_point = actions_train[nearest_idx]
        action_vector = np.array([float(nearest_point[0]), float(nearest_point[1])])
        # print(f"nearest_point: {nearest_point}\n")
        
        # For random teleporter env.
        # magnitude = np.sqrt(nearest_point[0]**2 + nearest_point[1]**2)
        # delta = np.arctan2(nearest_point[1], nearest_point[0])
        # action_vector = np.array([magnitude, delta])

        # compare with max_merge action from the same data

        # Only compute max_action here. Comparison stats are handled uniformly in run() to avoid double counting.
        max_action = self.max_merge(best_actions, all_root_stats)


        # print(f"action_vector: {action_vector}")
        # data.append({
        #     'state': state,
        #     'action': action_vector,
        # })
        # filename = 'gp_multi.csv'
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
        # Also compute the max_merge action for per-step comparison in run().
        try:
            max_action = self.max_merge(best_actions, all_root_stats)
        except Exception:
            max_action = None
        inference_end = time.perf_counter()
        inference_time = inference_end - inference_start

        return best_action, inference_time, max_action
    @abstractmethod
    def create_uctpw_args_all(self):
        pass

class noisy_teleporter_RP(RP):
    def __init__(
            self,
            start: tuple, 
            goal: tuple, 
            seed: int, 
            algorithm: int, 
            jobs: int, 
            num_runs: int, 
            min_action_dist = 1, 
            max_action_dist = 10, 
            debug = False, 
            radius = 5,
            time: int = 100
        ) -> None:
        super().__init__(seed=seed, algorithm=algorithm, jobs=jobs, num_runs=num_runs, debug=debug, time=time)
        self._start = start
        self._goal = goal
        self._min_action_dist = min_action_dist
        self._max_action_dist = max_action_dist
        self._radius = radius

        self._mdp_example = create_mdp_noisy_teleporter(noisy=False, goal_radius=self._radius, minimum_actions_per_state=0, seed=seed, goal_x=self._goal[0], goal_y=self._goal[1], max_action_dist_m=self._max_action_dist, min_action_dist_m=self._min_action_dist)
        self._goal_prop = self._mdp_example.goal_proposition
        self._dead_end_prop = self._mdp_example.deadend_proposition
        self.init_state = State({"x": self._start[0], "y": self._start[1]})
    
    def create_uctpw_args_all(self):
        seeds = self._rng.choice(np.arange(0, 100), self._num_runs, replace=False)
        pw_uct_args_all = []
        for i in range(self._num_runs):
            mdp = create_mdp_noisy_teleporter(noisy=True, goal_radius=self._radius, minimum_actions_per_state=0, seed=int(seeds[i]), max_action_dist_m=self._max_action_dist, min_action_dist_m=self._min_action_dist, goal_x=self._goal[0], goal_y=self._goal[1])
            obj_dict = {
                "name": "my_uct",
                "rollout": mdp.widen_action_space,
                "reward": mdp.get_reward,
                "max": True,
                "goal_val": 0,
                "dead_end_val":0
            }
            pw_uct_args_all.append(
                {
                    "objective": obj_dict,
                    "goal_prop": mdp.goal_proposition,
                    "dead_end_prop": mdp.deadend_proposition,
                    "mdp": mdp,
                    "uct_weight": self._uct_overrides.get("uct_weight", 10),
                    # change trial length to 100
                    "uct_max_trial_length": self._uct_overrides.get("uct_max_trial_length", 10),
                    "black_box_sampler": mdp.sample_successor,
                    "debug": self._debug,
                    "B": self._uct_overrides.get("B", 2),
                    "C": self._uct_overrides.get("C", 1.2),
                    "alpha": self._uct_overrides.get("alpha", 0.4),
                    "beta": self._uct_overrides.get("beta", 0.2),
                    "rng": np.random.default_rng(int(seeds[i])),
                    "debug": self._debug,
                    "rollout_steps": self._uct_overrides.get("rollout_steps", 100),
                }
            )

        return pw_uct_args_all

    def move_state(self, action_vector, current_state):
        action_xy = (action_vector[0] * np.cos(action_vector[1]), action_vector[0] * np.sin(action_vector[1]))
        new_state = State({"x": current_state["x"] + action_xy[0], "y": current_state["y"] + action_xy[1]})
        # apply corridor current. narrow 0.5     wide 2
        if -0.5 < new_state["x"] and new_state["x"] < 0.5:
            new_state = State({"x": current_state["x"] + action_xy[0], "y": current_state["y"] + action_xy[1] + abs((current_state["x"] + action_xy[0])) / 2})
        else:
            new_state = State({"x": current_state["x"] + action_xy[0], "y": current_state["y"] + action_xy[1] - abs((current_state["x"] + action_xy[0])) / 8})
        return new_state

    def run(self):
        current_state = self.init_state
        time_limit = self._time
        # Record time usage for inference.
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
            # Record the action match first, but only accumulate counts when this step is included in total_steps.
            matched_this_step = False
            try:
                if max_action is not None and np.allclose(best_action, max_action, atol=1e-6):
                    matched_this_step = True
            except Exception:
                matched_this_step = False
            self._path.append((current_state, best_action))
            current_state = self.move_state(best_action, current_state)
            # not adding limit to the actions.
            # time -= 1
            current_state_x = current_state["x"]
            current_state_y = current_state["y"]
            distance = ((current_state_x - self._goal[0])**2 + (current_state_y - self._goal[1])**2)**0.5
            if distance > (self._radius):
                time_limit -= 1
                # Update EA stats only when the step is included in total_steps, keeping them aligned with result.
                self._ea_total_steps += 1
                if matched_this_step:
                    self._ea_max_match_steps += 1
        total_steps = self._time - time_limit
        # print(f"Total steps: {total_steps}")
        # visualize_path(self._path, self._start[0], self._start[1], self._goal[0], self._goal[1], self._radius, get_position)
        trial_end = time.perf_counter()
        trial_time = trial_end - trial_start
        # report EA vs Max match percentage
        if self._ea_total_steps > 0:
            pct = self._ea_max_match_steps / self._ea_total_steps
            print(f"EA vs Max match: {self._ea_max_match_steps}/{self._ea_total_steps} ({pct:.2f})")
        else:
            print("EA vs Max match: no comparisons made this trajectory")
        # print(f"Inference time: {inference_time:.2f} seconds")
        # print(f"Trial time: {trial_time:.2f} seconds\n")
        # add "at_goal" to make sure the format is the same.
        return total_steps, at_goal, inference_time, trial_time

class lunar_lander_RP(RP):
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
        self._mdp_example = create_mdp_lunar(noisy=False, seed=seed)
        self._goal_prop = self._mdp_example.goal_proposition
        self._dead_end_prop = self._mdp_example.deadend_proposition
        self.init_state = self._mdp_example.to_state(self._mdp_example.lander_model)

    def create_uctpw_args_all(self):
        seeds = self._rng.choice(np.arange(0, 100), self._num_runs, replace=False)
        pw_uct_args_all = []
        for i in range(self._num_runs):
            mdp = create_mdp_lunar(noisy=False, seed=int(seeds[i]))
            obj_dict = {
                "name": "my_uct",
                "rollout": mdp.widen_action_space,
                "reward": mdp.get_reward,
                "max": True,
                "goal_val": 500,
                "dead_end_val":0
            }
            pw_uct_args_all.append(
                {
                    "objective": obj_dict,
                    "goal_prop": mdp.goal_proposition,
                    "dead_end_prop": mdp.deadend_proposition,
                    "mdp": mdp,
                    "uct_weight": self._uct_overrides.get("uct_weight", 7),
                    # "uct_max_trial_length": 200,
                    "uct_max_trial_length": self._uct_overrides.get("uct_max_trial_length", 100),
                    "black_box_sampler": mdp.sample_successor,
                    "debug": self._debug,
                    "B": self._uct_overrides.get("B", 2),
                    "C": self._uct_overrides.get("C", 1),
                    # "alpha": 0.12,
                    "alpha": self._uct_overrides.get("alpha", 0.4),
                    "beta": self._uct_overrides.get("beta", 1),
                    "rng": np.random.default_rng(seed=int(seeds[i])),
                    "debug": self._debug,
                    "rollout_steps": self._uct_overrides.get("rollout_steps", 100),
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
            best_action_np = np.array([best_action[0], best_action[1]])
            self._mdp_example.lander_model.step(best_action_np)
            current_state = self._mdp_example.to_state(self._mdp_example.lander_model)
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
            print(f"EA vs Max match: {self._ea_max_match_steps}/{self._ea_total_steps} ({pct:.2f}%)")
        else:
            print("EA vs Max match: no comparisons made this trajectory")
        # print(f"Total steps: {total_steps}")
        return total_steps, at_goal, inference_time, trial_time


def get_position(state):
    return (state.get_value('x'), state.get_value('y')) 

def visualize_path(trial_path, start_x, start_y, goal_x, goal_y, goal_size, get_position):

    """
    Visualize the trajectories for multiple trials.
    :param trial_paths: A large list where each element is one trial path, as a list of states.
    :param goal_state: The goal state.
    :param get_position: A function that accepts a state and returns (x, y) coordinates.
    """
    plt.figure(figsize=(8, 8))

    positions = [get_position(state[0]) for state in trial_path]
    x, y = zip(*positions)
    
    plt.plot(x, y, marker="o", linestyle="-", color='b', alpha=0.6, label=f"Path")

    plt.scatter(start_x, start_y, color="green", s=100, label="Start")

    goal_size *= 2
    # Mark the goal point.
    goal_rect = patches.Rectangle(
        (goal_x - goal_size / 2, goal_y - goal_size / 2),  # Compute the lower-left corner coordinates.
        goal_size, goal_size, 
        linewidth=2, edgecolor="red", facecolor="red", alpha=0.3, label="Goal Area"
    )
    plt.gca().add_patch(goal_rect)
    plt.scatter(goal_x, goal_y, color="red", s=100, label="Goal")

    plt.title("Root Parallelization path")
    plt.grid()
    plt.savefig("output.png")


def run_single_trial(seed, algo, env, jobs, num_runs, time_limit, uct_overrides, algo_overrides, pw_trials, **env_kwargs):
    if env == "lunar_lander":
        rp = lunar_lander_RP(seed=seed, algorithm=algo, jobs=jobs, num_runs=num_runs, time=time_limit, debug=False)
    elif env == "noisy_teleporter":
        start = env_kwargs.get("start", (0, 0))
        goal = env_kwargs.get("goal", (0, 150))
        radius = env_kwargs.get("radius", 15)
        max_action_dist = env_kwargs.get("max_action_dist", 5)
        min_action_dist = env_kwargs.get("min_action_dist", 1)
        rp = noisy_teleporter_RP(start=start, goal=goal, seed=seed, algorithm=algo, jobs=jobs, num_runs=num_runs, 
                                 radius=radius, max_action_dist=max_action_dist, min_action_dist=min_action_dist, 
                                 debug=False, time=time_limit)
    else:
        raise ValueError(f"Unknown environment: {env}")
    # patch overrides
    rp._uct_overrides = uct_overrides or {}
    rp._algo_params = algo_overrides or {}
    rp._pw_trials = pw_trials
    result, at_goal, inference_time, trial_time = rp.run()
    # Return additional EA vs Max statistics, counted within each trial.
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
    parser = argparse.ArgumentParser(description="Root Parallel experiments CLI")
    parser.add_argument("--env", choices=["lunar_lander", "noisy_teleporter"], default="noisy_teleporter", help="Environment to run")
    parser.add_argument("--algo", type=int, default=8, help="Algorithm id (1..10)")
    parser.add_argument("--trials", type=int, default=20, help="Number of trials (seeds)")
    parser.add_argument("--pw-trials", type=int, default=136, help="Number of tree-search trials inside pw_uct.run(trials=...)")
    parser.add_argument("--jobs", type=int, default=4, help="Worker processes inside each trial")
    parser.add_argument("--num-runs", type=int, default=8, help="Parallel trees per trial")
    parser.add_argument("--time", type=int, default=100, help="Time steps per episode")
    parser.add_argument("--seeds", type=str, default="", help="Comma-separated custom seed list (overrides --trials)")
    parser.add_argument("--max-workers", type=int, default=4, help="Max processes for parallel trials")
    parser.add_argument("--override", nargs="*", default=[], help="Override UCT params, e.g. B=5 C=1 alpha=0.2 uct_weight=2 rollout_steps=100 uct_max_trial_length=200")
    parser.add_argument("--algo-override", nargs="*", default=[], help="Override algorithm params, e.g. gamma=5 threshold=50 grid_n=60")
    parser.add_argument("--output", type=str, default="results.csv", help="CSV output path")
    # Environment-specific arguments
    parser.add_argument("--start", type=str, default="0,0", help="Start position for noisy_teleporter (x,y)")
    parser.add_argument("--goal", type=str, default="0,150", help="Goal position for noisy_teleporter (x,y)")
    parser.add_argument("--radius", type=float, default=15, help="Goal radius for noisy_teleporter")
    parser.add_argument("--max-action-dist", type=float, default=5, help="Max action distance for noisy_teleporter")
    parser.add_argument("--min-action-dist", type=float, default=1, help="Min action distance for noisy_teleporter")
    args = parser.parse_args()

    overrides = parse_overrides(args.override)
    algo_overrides = parse_overrides(args.algo_override)

    # Parse start and goal for noisy_teleporter
    start = tuple(map(float, args.start.split(",")))
    goal = tuple(map(float, args.goal.split(",")))
    env_kwargs = {
        "start": start,
        "goal": goal,
        "radius": args.radius,
        "max_action_dist": args.max_action_dist,
        "min_action_dist": args.min_action_dist,
    }

    # seeds
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        random.seed(42)
        seeds = random.sample(range(1, 101), args.trials)

    results = []
    print(f"pw_trials: {args.pw_trials} ")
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
            executor.submit(run_single_trial, seed, args.algo, args.env, args.jobs, args.num_runs, 
                          args.time, overrides, algo_overrides, args.pw_trials, **env_kwargs): seed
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
            if args.env == "lunar_lander":
                if result < args.time and at_goal:
                    success_num += 1
            else:  # noisy_teleporter
                if result < 100 and at_goal:
                    success_num += 1

            results_list.append(result)
            count += 1
            # Accumulate EA vs Max stats and record each trial's match ratio when comparison data exists.
            total_ea_max_match_steps += int(ea_max)
            total_ea_total_steps += int(ea_total)
            # collect per-seed fraction for mean (ignore trials with zero comparisons)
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
    # Minimal change: print the mean per-seed action agreement rate, ignoring missing comparison data.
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
        "r": args.radius if args.env == "noisy_teleporter" else None,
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
