# from rapport_domains.noisy_teleporter import create_mdp as create_mdp_noisy_teleporter
# from para_conti_algorithms.lunar_lander.lunar_lander import create_mdp as create_mdp_lunar
# from para_conti_algorithms.mount_car.mount_car import create_mdp as create_mdp_mount_car
from para_conti_algorithms.pendulum.pendulum import create_mdp as create_mdp_pendulum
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
from datetime import datetime
import os
import random
import pandas as pd
import plotly.graph_objects as go
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize
import ast
import time


inference_time = 0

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
            comb_algorithms_seed: list = [1, 0, 0, 0, 5]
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
            self._comb_algorithms_seed = comb_algorithms_seed

        
    def similarity_vote(self, best_actions, all_root_stats, gamma=25): # 25 for lunar lander env. 40 for random teleporter env. 5 for mountain car env. 5 for pendulum env.
        q_values = []
        visit_counts = []
        action_values = []
        state = all_root_stats[0]._state
        actions=[]
        data = []

        # best-action version.
        for i in range(len(best_actions)):
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i]))
            actions.append(best_actions[i])
            action_str = best_actions[i]

            # for mountain car env.
            action = float(action_str.split('_')[1])

            # values = all_root_stats[i].get_action_values(action_str)
            # for value in values:
            #     data.append({
            #         'state': state,
            #         'action': action,
            #         'value': value
            #     })
            data.append({
                'state': state,
                'action': action,
                'value': all_root_stats[i].get_Q_val(best_actions[i])
            })
        filename = 'vote_best.csv'
        write_header = not os.path.exists(filename)
        df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)

        for i in range(len(all_root_stats)):
            visit_counts.append(all_root_stats[i].num_state_action_visits(best_actions[i]))
        # print(f"best_actions_xy: {best_actions_xy}")
        # print(f"q_values: {q_values}")
        # print(f"visit_counts: {visit_counts}")
        # print(f"action_values: {action_values}")

        # Actions transformed into xy coordinate for mountain car env.
        actions_vector = np.array([float(a.split('_')[1]) for a in actions])
        actions_vector = actions_vector.reshape(-1, 1) 
        q_values = np.array(q_values)
        visit_counts = np.array(visit_counts)


        # print(f"best_actions_xy: {actions_vector}")
        # print(f"q_values: {q_values}")
        K = np.exp(-gamma * np.linalg.norm(actions_vector[:, np.newaxis] - actions_vector, axis=2) ** 2)
        # print(f"K: {K}")
        Kv = K @ np.array(q_values)
        # print(f"Kv: {Kv}")

        best_index = np.argmax(Kv)
        # print(f"best_index: {best_index}\n")
        return float(actions[best_index].split('_')[1])

    def similarity_merge(self, best_actions, all_root_stats, gamma=5): # 1.5 for lunar lander env. 5 for random teleporter env. 5 for mountain car env.
        # print(f"best_actions: {best_actions}")
        actions = []
        q_values = []
        visit_counts = []
        state = all_root_stats[0]._state
        # # I add this line to record q_values for a given action.
        # action_values = []
        data = []

        # multi-action version.
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                # prepare for data lists
                actions.append(action)
                q_values.append(stats.get_Q_val(action))
                visit_counts.append(stats.num_state_action_visits(action))
                # action_values.append((action, stats.get_action_values(action)))
                # Record data.
                action_str = action
                value = stats.get_Q_val(action)
                # For mountain car env.
                action = float(action_str.split('_')[1])

                values = stats.get_action_values(action_str)
                # for value in values:
                #     data.append({
                #         'state': state,
                #         'action': action,
                #         'value': value
                #     })
        #         data.append({
        #             'state': state,
        #             'action': action,
        #             'value': value
        #         })
        # filename = 'merge.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)
        # print(f"actions: {actions}")
        # print(f"q_values: {q_values}")
        # print(f"visit_counts: {visit_counts}")
        # print(f"best_actions: {best_actions}")
        # print(f"action_values: {action_values}")


        actions_vector = np.array([float(a.split('_')[1]) for a in actions]) 
        q_values = np.array(q_values)
        visit_counts = np.array(visit_counts)
        # calculate similarity
        # For mountain car env.
        actions_vector_reshape = actions_vector.reshape(-1, 1)  # reshape to (n, 1)
        K = np.exp(-gamma * np.linalg.norm(actions_vector_reshape[:, np.newaxis] - actions_vector_reshape, axis=2) ** 2)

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
        action_values = []

        data = []
        # best actions.
        for i in range(len(best_actions)):
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i]))

            action_str = best_actions[i]
            # For random teleporter env. Record data.
            r = float(action_str.split('_')[1])
            theta = float(action_str.split('_')[2])
            action = [float(r * np.cos(theta)), float(r * np.sin(theta))]

            # For lunar lander env.
            # action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]

            # Comment this line when recording multiple returns for an action. 
            actions_xy.append(action)
            # # recording multiple returns for an action.
            # values = all_root_stats[i].get_action_values(action_str)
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
        kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[0.8, 1.1]) # 0.5, 3.0 3.0 for lunar lander env. 0.5, 0.8 1.1 for random teleporter env.
        # kernel = ConstantKernel(1.0) * Matern(length_scale=[8.0, 8.0], nu=1.5)  

        gpr = GaussianProcessRegressor(kernel=kernel, alpha=0.1, optimizer=None)
        # gpr.fit(X_train, y_train)
        gpr.fit(X_train_scaled, y_train_scaled)
        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            return -y_pred[0]
        x0 = np.zeros(X_train.shape[1])  
        # for random teleporter env.
        bounds_orig = [(-4, 4), (0, 4)]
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

        action_x, action_y = float(x_opt[0]), float(x_opt[1])
        # for random teleporter env.
        magnitude = np.sqrt(action_x**2 + action_y**2)
        delta = np.arctan2(action_y, action_x)
        action_vector = np.array([magnitude, delta])
        # for lunar lander env.
        # action_vector = np.array([action_x, action_y])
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
        actions_xy = []        # data.append({
        #     'state': state,
        #     'action': actions_vector[best_index],
        # })
        # filename = 'merge.csv'
        # write_header = not os.path.exists(filename)
        # df = pd.DataFrame(data)
        # df.to_csv(filename, mode='a', header=write_header, index=False)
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
                value = stats.get_Q_val(action)
                # For mountain car env.
                action = float(action_str.split('_')[1])

                # Comment this line when recording multiple returns for an action.
                # actions_xy.append(action)
                # # recording multiple returns for an action.
                values = stats.get_action_values(action_str)
                for value in values:
                    actions_xy.append(action)
                    action_values.append(value)

        # GPR
        # X_train = np.array(actions_xy)
        X_train = np.array(actions_xy).reshape(-1, 1) 
        # y_train = np.array(q_values)
        y_train = np.array(action_values)
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)
        kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=2.5) # 0.5, 2.0 2.0 for single; 0.5, 4.0 4.0 for multi for lunar lander.
        # kernel = ConstantKernel(1.0) * Matern(length_scale=[8.0, 8.0], nu=1.5)                       # 0.5, 0.8 2.5 for random teleporter env. 0.5, 2.5 for mountain car env.

        gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        # gpr.fit(X_train, y_train)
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
        # For mountain car env.
        action_vector = action_x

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

    def gaussian_process_full_ci(self, best_actions, all_root_stats):
        state = all_root_stats[0]._state
        actions_xy = []
        q_values = []
        action_values = []

        data = []
        # all actions.
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                # I add 300 to the q_values to make sure they are all positive(lunar lander environment)
                # q_values.append(stats.get_Q_val(action)+300)
                q_values.append(stats.get_Q_val(action))
                # action_values.append((action, stats.get_action_values(action)))
                action_str = action

                # For random teleporter env. Record data.
                value = stats.get_Q_val(action)
                r = float(action_str.split('_')[1])
                theta = float(action_str.split('_')[2])
                action = [float(r * np.cos(theta)), float(r * np.sin(theta))]

                # For lunar lander env.
                # action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]
                # Comment this line when recording multiple returns for an action.
                # actions_xy.append(action)
                # # recording multiple returns for an action.
                values = stats.get_action_values(action_str)
                for value in values:
                    actions_xy.append(action)
                    action_values.append(value)

        # GPR
        X_train = np.array(actions_xy)
        # y_train = np.array(q_values)
        y_train = np.array(action_values)
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)
        kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[0.8, 2.5]) #0.5, 2.0 2.0 for single; 0.5, 4.0 4.0 for multi
        # kernel = ConstantKernel(1.0) * Matern(length_scale=[8.0, 8.0], nu=1.5) 

        gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        # gpr.fit(X_train, y_train)
        gpr.fit(X_train_scaled, y_train_scaled)
        def objective(x):
            x = np.array(x).reshape(1, -1)  
            mean, std = gpr.predict(x, return_std=True)
            return -(mean[0] + 2.0 * std[0])
        x0 = np.zeros(X_train.shape[1])  
        # for random telepoter env.
        bounds_orig = [(-2, 4), (0, 4)]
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

        # action_vector = np.array([float(nearest_point[0]), float(nearest_point[1])])
        # print(f"nearest_point: {nearest_point}\n")

        action_x, action_y = float(x_opt[0]), float(x_opt[1])
        # For random teleporter env.
        magnitude = np.sqrt(action_x**2 + action_y**2)
        delta = np.arctan2(action_y, action_x)
        action_vector = np.array([magnitude, delta])
        # For lunar lander env.
        # action_vector = np.array([action_x, action_y])   # Comment this line when using nearest legal action.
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
    
    def gaussian_process_full_ea(self, best_actions, all_root_stats):
        state = all_root_stats[0]._state
        actions_xy = []
        q_values = []
        action_values = []

        data = []
        # all actions.
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                # I add 300 to the q_values to make sure they are all positive(lunar lander environment)
                # q_values.append(stats.get_Q_val(action)+300)
                q_values.append(stats.get_Q_val(action))
                # action_values.append((action, stats.get_action_values(action)))
                action_str = action

                # For random teleporter env. Record data.
                value = stats.get_Q_val(action)
                r = float(action_str.split('_')[1])
                theta = float(action_str.split('_')[2])
                action = [float(r * np.cos(theta)), float(r * np.sin(theta))]

                # For lunar lander env.
                # action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]
                # Comment this line when recording multiple returns for an action.
                # actions_xy.append(action)
                # # recording multiple returns for an action.
                values = stats.get_action_values(action_str)
                for value in values:
                    actions_xy.append(action)
                    action_values.append(value)

        # GPR
        X_train = np.array(actions_xy)
        # y_train = np.array(q_values)
        y_train = np.array(action_values)
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)
        kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[0.8, 2.5]) #0.5, 2.0 2.0 for single; 0.5, 4.0 4.0 for multi
        # kernel = ConstantKernel(1.0) * Matern(length_scale=[8.0, 8.0], nu=1.5) 

        gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        # gpr.fit(X_train, y_train)
        gpr.fit(X_train_scaled, y_train_scaled)
        def objective(x):
            x = np.array(x).reshape(1, -1)  
            y_pred = gpr.predict(x)
            # the situation for considering the upper confidence bound.
            # mean, std = gpr.predict(x, return_std=True)
            # return -(mean[0] + 2.0 * std[0])
            return -y_pred[0]
        x0 = np.zeros(X_train.shape[1])  
        # for random telepoter env.
        bounds_orig = [(-2, 4), (0, 4)]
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

        # Case for choosing the nearest legal action.
        distances = np.linalg.norm(X_train - x_opt, axis=1)
        nearest_idx = np.argmin(distances)
        nearest_point = X_train[nearest_idx]
        action_vector = np.array([float(nearest_point[0]), float(nearest_point[1])])
        # print(f"nearest_point: {nearest_point}\n")
        
        # For random teleporter env.
        magnitude = np.sqrt(nearest_point[0]**2 + nearest_point[1]**2)
        delta = np.arctan2(nearest_point[1], nearest_point[0])
        action_vector = np.array([magnitude, delta])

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
    
    def gaussian_process_full_ci_ea(self, best_actions, all_root_stats):
        state = all_root_stats[0]._state
        actions_xy = []
        q_values = []
        action_values = []

        data = []
        # all actions.
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                # I add 300 to the q_values to make sure they are all positive(lunar lander environment)
                # q_values.append(stats.get_Q_val(action)+300)
                q_values.append(stats.get_Q_val(action))
                # action_values.append((action, stats.get_action_values(action)))
                action_str = action

                # For random teleporter env. Record data.
                value = stats.get_Q_val(action)
                r = float(action_str.split('_')[1])
                theta = float(action_str.split('_')[2])
                action = [float(r * np.cos(theta)), float(r * np.sin(theta))]

                # For lunar lander env.
                # action = [float(action_str.split('_')[1]), float(action_str.split('_')[2])]
                # Comment this line when recording multiple returns for an action.
                # actions_xy.append(action)
                # # recording multiple returns for an action.
                values = stats.get_action_values(action_str)
                for value in values:
                    actions_xy.append(action)
                    action_values.append(value)

        # GPR
        X_train = np.array(actions_xy)
        # y_train = np.array(q_values)
        y_train = np.array(action_values)
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
        # print("y_train_scaled:", y_train_scaled)
        kernel = ConstantKernel(0.5, constant_value_bounds=(1e-3, 1e7)) * RBF(length_scale=[0.8, 2.5]) #0.5, 2.0 2.0 for single; 0.5, 4.0 4.0 for multi
        # kernel = ConstantKernel(1.0) * Matern(length_scale=[8.0, 8.0], nu=1.5) 

        gpr = GaussianProcessRegressor(kernel=kernel,alpha=0.1, optimizer=None)
        # gpr.fit(X_train, y_train)
        gpr.fit(X_train_scaled, y_train_scaled)
        def objective(x):
            x = np.array(x).reshape(1, -1)  
            mean, std = gpr.predict(x, return_std=True)
            return -(mean[0] + 2.0 * std[0])
        x0 = np.zeros(X_train.shape[1])  
        # for random telepoter env.
        bounds_orig = [(-2, 4), (0, 4)]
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

        # Case for choosing the nearest legal action.
        distances = np.linalg.norm(X_train - x_opt, axis=1)
        nearest_idx = np.argmin(distances)
        nearest_point = X_train[nearest_idx]
        action_vector = np.array([float(nearest_point[0]), float(nearest_point[1])])
        # print(f"nearest_point: {nearest_point}\n")
        # For random teleporter env.
        magnitude = np.sqrt(nearest_point[0]**2 + nearest_point[1]**2)
        delta = np.arctan2(nearest_point[1], nearest_point[0])
        action_vector = np.array([magnitude, delta])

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
    def instantiate_and_run(leaf_parallel_uct_args, init_state):
        pw_uct = UCTPW(**leaf_parallel_uct_args)
        pw_uct._mdp.set_rng(pw_uct._rng)
        # pw_uct._init_state(state=init_state, tree_level=0, parent_node=None, prev_action=None)
        pw_uct._mdp.set_initial_state(init_state)
        policy = pw_uct.run(trials=20, t=100000, initial_tree_level=0)
        
        best_action = policy[0].get_action(init_state)
        root_stats = pw_uct._node_stats[(init_state, 0)][(None, None)]
        # print(f"root_stats: {root_stats}")
        del pw_uct
        gc.collect()
        return (best_action, root_stats)

    def choose_action(self, current_state)->tuple:
        agent_pool = multiprocessing.get_context("fork").Pool(processes=self._jobs)
        pw_uct_args_all = self.create_uctpw_args_all()
        parallel_inputs = [(pw_uct_args, current_state) for pw_uct_args in pw_uct_args_all]
        para_results = agent_pool.starmap(self.instantiate_and_run, parallel_inputs)
        best_actions, all_root_stats = zip(*para_results)
        agent_pool.close()
        swich = {
            1: self.similarity_vote,
            2: self.similarity_merge,
            3: self.max_merge,
            4: self.average_merge,
            5: self.most_visited,
            6: self.gaussian_process_best,
            7: self.gaussian_process_all,
            8: self.gaussian_process_full_ci,
            9: self.gaussian_process_full_ea,
            10: self.gaussian_process_full_ci_ea,
        }

        inference_start = time.perf_counter()
        best_action = swich[self._algorithm](best_actions, all_root_stats)
        inference_end = time.perf_counter()
        inference_time = inference_end - inference_start

        return best_action, inference_time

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
            comb_algorithms_seed: list = [1, 0, 0, 0, 5],
            min_action_dist = 1, 
            max_action_dist = 10, 
            debug = False, 
            radius = 5
        ) -> None:
        super().__init__(seed=seed, algorithm=algorithm, jobs=jobs, num_runs=num_runs, debug=debug, comb_algorithms_seed=comb_algorithms_seed)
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
        # seeds = self._rng.integers(0, 100, self._num_runs, replace=False)
        pw_uct_args_all = []
        for i in range(self._num_runs):
            mdp = create_mdp_noisy_teleporter(noisy=True, goal_radius=self._radius, minimum_actions_per_state=0, seed=1, max_action_dist_m=self._max_action_dist, min_action_dist_m=self._min_action_dist, goal_x=self._goal[0], goal_y=self._goal[1])
            obj_dict = {
                "name": "my_uct",
                "rollout": mdp.widen_action_space,
                "reward": mdp.get_reward,
                "max": True,
                "goal_val": 9000,
                # "goal_val": 100,
                "dead_end_val":-5000
                # "dead_end_val":-100
            }
            pw_uct_args_all.append(
                {
                    "objective": obj_dict,
                    "goal_prop": self._goal_prop,
                    "dead_end_prop": self._dead_end_prop,
                    "mdp": mdp,
                    # "uct_weight": 120,
                    "uct_weight": 10,
                    # change trial length to 100
                    "uct_max_trial_length": 10,
                    "black_box_sampler": mdp.sample_successor,
                    "debug": self._debug,
                    # "B": 2,
                    "B": 2,
                    # "C": 1,
                    "C": 2,
                    # "alpha": 0.12,
                    "alpha": 0.7,
                    # "alpha": 0.4,
                    # "beta": 1,
                    "beta": 0.2,
                    "rng": np.random.default_rng(int(seeds[i])),
                    "rollout_steps": 100,
                    "debug": self._debug,
                }
            )

        return pw_uct_args_all

    def move_state(self, action_vector, current_state):
        action_xy = (action_vector[0] * np.cos(action_vector[1]), action_vector[0] * np.sin(action_vector[1]))
        new_state = State({"x": current_state["x"] + action_xy[0], "y": current_state["y"] + action_xy[1]})
        # apply corridor current.
        if -2 < new_state["x"] and new_state["x"] < 2:
            new_state = State({"x": current_state["x"] + action_xy[0], "y": current_state["y"] + action_xy[1] + 7})
        else:
            new_state = State({"x": current_state["x"] + action_xy[0], "y": current_state["y"] + action_xy[1] - abs((current_state["x"] + action_xy[0])) / 5})
        return new_state

    def run(self):
        current_state = self.init_state
        time_limit = self._time
        # Record time usage for inference.
        inference_time = 0.0
        trial_start = time.perf_counter()
        while time_limit > 0:
            at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
            at_dead_end = self._dead_end_prop.cond.check_cond_sat(None, current_state)
            if at_goal or at_dead_end:
                self._path.append((current_state, (0, 0)))
                break
            best_action, inference_time_step = self.choose_action(current_state)
            inference_time += inference_time_step
            self._path.append((current_state, best_action))
            current_state = self.move_state(best_action, current_state)
            # not adding limit to the actions.
            # time -= 1
            current_state_x = current_state["x"]
            current_state_y = current_state["y"]
            distance = ((current_state_x - self._goal[0])**2 + (current_state_y - self._goal[1])**2)**0.5
            if distance > (self._radius+20):
                time_limit -= 1
        total_steps = self._time - time_limit
        # print(f"Total steps: {total_steps}")
        # visualize_path(self._path, self._start[0], self._start[1], self._goal[0], self._goal[1], self._radius, get_position)
        trial_end = time.perf_counter()
        trial_time = trial_end - trial_start
        print(f"Inference time: {inference_time:.2f} seconds")
        print(f"Trial time: {trial_time:.2f} seconds\n")
        # add "at_goal" to make sure the format is the same.
        return total_steps, 1

class lunar_lander_RP(RP):
    def __init__(
            self,
            seed: int, 
            algorithm: int, 
            jobs: int, 
            num_runs: int, 
            comb_algorithms_seed: list = [1, 0, 0, 0, 5],
            debug: bool = False,
            time: int = 100
        ) -> None:
        super().__init__(seed=seed, algorithm=algorithm, jobs=jobs, num_runs=num_runs, debug=debug, time=time, comb_algorithms_seed=comb_algorithms_seed)
        self._mdp_example = create_mdp_lunar(noisy=False, seed=23)
        self._goal_prop = self._mdp_example.goal_proposition
        self._dead_end_prop = self._mdp_example.deadend_proposition
        self.init_state = self._mdp_example.to_state(self._mdp_example.lander_model)


    def create_uctpw_args_all(self):
        # seeds = self._rng.integers(0, 100, self._num_runs, replace=False)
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
                    "goal_prop": self._goal_prop,
                    "dead_end_prop": self._dead_end_prop,
                    "mdp": mdp,
                    "uct_weight": 7,
                    # "uct_max_trial_length": 200,
                    "uct_max_trial_length": 100,
                    "black_box_sampler": mdp.sample_successor,
                    "debug": self._debug,
                    "B": 2,
                    "C": 1,
                    # "alpha": 0.12,
                    "alpha": 0.4,
                    "beta": 1,
                    "rng": np.random.default_rng(seed=int(seeds[i])),
                    "rollout_steps": 200,
                    "debug": self._debug,
                }
            )

        return pw_uct_args_all

    def run(self):
        current_state = self.init_state
        # print(f"current_state: {current_state}")
        time = self._time
        action_path = []
        # lander = LunarLander(continuous=True)
        # lander.reset(seed=self._seed)

        while time > 0:
            # lander.render()
            at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
            at_dead_end = self._dead_end_prop.cond.check_cond_sat(None, current_state)
            if at_goal or at_dead_end:
                self._path.append((current_state, (0, 0)))
                break
            best_action = self.choose_action(current_state)
            # best_action = [1, 1]
            best_action_np = np.array([best_action[0], best_action[1]])
            self._mdp_example.lander_model.step(best_action_np)
            current_state = self._mdp_example.to_state(self._mdp_example.lander_model)
            action_path.append((current_state, best_action))
            time -= 1
            # print(f"time: {time}")
            # print(f"best_action: {best_action}")
            # print(f"curren_state: {current_state}\n")
        total_steps = self._time - time
        # print(f"Total steps: {total_steps}")
        
        visualize_action_path(action_path)
        return total_steps, at_goal

class mountain_car_RP(RP):
    def __init__(
            self,
            seed: int, 
            algorithm: int, 
            jobs: int, 
            num_runs: int, 
            comb_algorithms_seed: list = [1, 0, 0, 0, 5],
            debug: bool = False,
            time: int = 200
        ) -> None:
        super().__init__(seed=seed, algorithm=algorithm, jobs=jobs, num_runs=num_runs, debug=debug, time=time, comb_algorithms_seed=comb_algorithms_seed)
        self._mdp_example = create_mdp_mount_car(seed=23)
        self._goal_prop = self._mdp_example.goal_proposition
        self._dead_end_prop = self._mdp_example.deadend_proposition
        self.init_state = self._mdp_example.to_state(self._mdp_example.mountainCar_model)


    def create_uctpw_args_all(self):
        # seeds = self._rng.integers(0, 100, self._num_runs, replace=False)
        seeds = self._rng.choice(np.arange(0, 100), self._num_runs, replace=False)

        pw_uct_args_all = []
        for i in range(self._num_runs):
            mdp = create_mdp_mount_car(seed=int(seeds[i]))
            obj_dict = {
                "name": "my_uct",
                "rollout": mdp.heuristic_rollout,
                "reward": mdp.get_reward,
                "max": True,
                "goal_val": 100,
                "dead_end_val":-100
            }
            pw_uct_args_all.append(
                {
                    "objective": obj_dict,
                    "goal_prop": self._goal_prop,
                    "dead_end_prop": self._dead_end_prop,
                    "mdp": mdp,
                    "uct_weight": 2,
                    # "uct_max_trial_length": 200,
                    "uct_max_trial_length": 500,
                    "black_box_sampler": mdp.sample_successor,
                    "debug": self._debug,
                    "B": 5,
                    "C": 1,
                    # "alpha": 0.12,
                    "alpha": 0.2,
                    "beta": 1,
                    "rng": np.random.default_rng(seed=int(seeds[i])),
                    "rollout_steps": 500,
                    "debug": self._debug,
                }
            )

        return pw_uct_args_all

    def run(self):
        current_state = self.init_state
        # print(f"current_state: {current_state}")
        time = self._time
        action_path = []
        # lander = LunarLander(continuous=True)
        # lander.reset(seed=self._seed)

        while time > 0:
            # lander.render()
            at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
            at_dead_end = self._dead_end_prop.cond.check_cond_sat(None, current_state)
            if at_goal or at_dead_end:
                self._path.append((current_state, (0, 0)))
                break
            best_action = self.choose_action(current_state)
            # best_action = [1, 1]
            best_action_np = np.array([best_action])
            self._mdp_example.mountainCar_model.step(best_action_np)
            current_state = self._mdp_example.to_state(self._mdp_example.mountainCar_model)
            action_path.append((current_state, best_action))
            time -= 1
            # print(f"time: {time}")
            # print(f"best_action: {best_action}")
            # print(f"curren_state: {current_state}\n")
        total_steps = self._time - time
        # print(f"Total steps: {total_steps}")

        return total_steps, at_goal

class pendulum_RP(RP):
    def __init__(
            self,
            seed: int, 
            algorithm: int, 
            jobs: int, 
            num_runs: int, 
            comb_algorithms_seed: list = [1, 0, 0, 0, 5],
            debug: bool = False,
            time: int = 150
        ) -> None:
        super().__init__(seed=seed, algorithm=algorithm, jobs=jobs, num_runs=num_runs, debug=debug, time=time, comb_algorithms_seed=comb_algorithms_seed)
        self._mdp_example = create_mdp_pendulum(seed=23)
        self._goal_prop = self._mdp_example.goal_proposition
        self._dead_end_prop = self._mdp_example.deadend_proposition
        self.init_state = self._mdp_example.to_state(self._mdp_example.pendulum_model)


    def create_uctpw_args_all(self):
        # seeds = self._rng.integers(0, 100, self._num_runs, replace=False)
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
                "dead_end_val":0
            }
            pw_uct_args_all.append(
                {
                    "objective": obj_dict,
                    "goal_prop": self._goal_prop,
                    "dead_end_prop": self._dead_end_prop,
                    "mdp": mdp,
                    "uct_weight": 2,
                    "uct_max_trial_length": 150,
                    # "uct_max_trial_length": 500,
                    "black_box_sampler": mdp.sample_successor,
                    "debug": self._debug,
                    "B": 5,
                    "C": 1,
                    "alpha": 0.12,
                    # "alpha": 0.2,
                    "beta": 1,
                    "rng": np.random.default_rng(seed=int(seeds[i])),
                    "rollout_steps": 10,
                    "debug": self._debug,
                }
            )

        return pw_uct_args_all

    def run(self):
        current_state = self.init_state
        # print(f"current_state: {current_state}")
        time_limit = self._time
        action_path = []
        # lander = LunarLander(continuous=True)
        # lander.reset(seed=self._seed)
        inference_time = 0.0
        trial_start = time.perf_counter()
        while time_limit > 0:
            # lander.render()
            at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
            at_dead_end = self._dead_end_prop.cond.check_cond_sat(None, current_state)
            if at_goal or at_dead_end:
                self._path.append((current_state, (0, 0)))
                break
            best_action, inference_time_step = self.choose_action(current_state)
            inference_time += inference_time_step
            # print(f"inference_time_step: {inference_time_step:.2f} seconds")
            # best_action = [1, 1]
            best_action_np = np.array([best_action])
            self._mdp_example.pendulum_model.step(best_action_np)
            current_state = self._mdp_example.to_state(self._mdp_example.pendulum_model)
            action_path.append((current_state, best_action))
            time_limit -= 1
            # print(f"time: {time}")
            # print(f"best_action: {best_action}")
            # print(f"curren_state: {current_state}\n")
        total_steps = self._time - time_limit
        # print(f"Total steps: {total_steps}")
        trial_end = time.perf_counter()
        trial_time = trial_end - trial_start
        print(f"Inference time: {inference_time:.2f} seconds")
        print(f"Trial time: {trial_time:.2f} seconds\n")

        return total_steps, at_goal

def get_position(state):
    return (state.get_value('x'), state.get_value('y')) 

def visualize_path(trial_path, start_x, start_y, goal_x, goal_y, goal_size, get_position):

    """
    可视化多个 trial 的轨迹
    :param trial_paths: 一个大列表，每个元素是一个 trial path (状态列表)
    :param goal_state: 目标状态
    :param get_position: 一个函数，接受状态并返回 (x, y) 坐标
    """
    plt.figure(figsize=(8, 8))

    positions = [get_position(state[0]) for state in trial_path]
    x, y = zip(*positions)
    
    plt.plot(x, y, marker="o", linestyle="-", color='b', alpha=0.6, label=f"Path")

    plt.scatter(start_x, start_y, color="green", s=100, label="Start")

    goal_size *= 2
    # 标注目标点
    goal_rect = patches.Rectangle(
        (goal_x - goal_size / 2, goal_y - goal_size / 2),  # 计算左下角坐标
        goal_size, goal_size, 
        linewidth=2, edgecolor="red", facecolor="red", alpha=0.3, label="Goal Area"
    )
    plt.gca().add_patch(goal_rect)
    plt.scatter(goal_x, goal_y, color="red", s=100, label="Goal")

    plt.title("Root Parallelization path")
    plt.grid()
    plt.savefig("output.png")

def visualize_action_path(action_path):
    pass

def run_single_trial(seed, algo):
    # rp = lunar_lander_RP(seed=seed, algorithm=algo, jobs=4, num_runs=8, time=160, comb_algorithms_seed=algo)
    # rp = noisy_teleporter_RP((0, 0), (0, 150), seed=seed, algorithm=algo, jobs=4, num_runs=8, radius=15, max_action_dist=5, comb_algorithms_seed=algo)
    rp = pendulum_RP(seed=seed, algorithm=algo, jobs=4, num_runs=4, comb_algorithms_seed=algo)
    result, at_goal = rp.run()
    return result, at_goal

if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    output_dir = "/root/rapport-master/para_conti_algorithms/results/compare_results/root_parallelization"  
    os.makedirs(output_dir, exist_ok=True) 
    output_file = "trials_pendulum(8.10).csv"
    results = []
    random.seed(7)
    seeds = [random.randint(1, 100) for _ in range(10)]
    algorithms = [2,3,7]
    for algo in algorithms:
        print(f"Algorithm: {algo}")
        results_list = []
        success_num = 0
        count = 0
        # parallel running trials
        with ProcessPoolExecutor(max_workers = 1) as executor:
            futures = {executor.submit(run_single_trial, seed, algo): seed for seed in seeds}
            for future in as_completed(futures):
                seed = futures[future]
                result, at_goal = future.result()
                # For mountain car env.
                if result < 150:
                    success_num += 1

                results_list.append(result)
                count += 1
                print(f"Running algorithm {algo} trial {count} with seed {seed}")
        print(f"Total trials: {count}")
        print(f"Result: {results_list}\n")
        success_rate = success_num / len(seeds)
        print(f"Success rate: {success_rate}\n")
        if algo == 1:
            algo = "Similarity Vote"
        elif algo == 2: 
            algo = "Similarity Merge"
        elif algo == 3:
            algo = "Max"
        elif algo == 4:
            algo = "Average"
        elif algo == 5:
            algo = "Most Visited"
        elif algo == 6:
            algo = "GP Best"
        elif algo == 7:
            algo = "GP All(full)"
        elif algo == 8:
            algo = "GP full CI"
        elif algo == 9:
            algo = "GP full EA"
        elif algo == 10:
            algo = "GP full CI EA"
        results.append({
            # "force": 1500,
            "trial": 20,
            "algorithm": algo,
            "success_rate": success_rate,
            "results": results_list
        })
    df = pd.DataFrame(results)
    # df.to_csv(output_file, mode='a', index=False, header=not pd.io.common.file_exists(output_file))
    # print(f"Results saved to {output_file}")