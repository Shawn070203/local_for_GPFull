# rapport_models contains code for the models we construct and solve
# from rapport_models.markov.condition import (
#     Proposition,
#     EqualityCondition,
#     ConjunctionCondition,
# )
# from rapport_models.markov.policy import DeterministicMemorylessPolicy
# from rapport_models.markov.state_factor import FloatStateFactor
# from rapport_models.markov.transition import ProbTransition
# from rapport_models.markov.reward import StateActionReward, Reward
# from rapport_models.markov.state import State
# from rapport_models.markov.mdp import MDP
from para_conti_algorithms.src.leaf_parallelization_algorithm_rolloutEnhanced import RPPWUCT

from rapport_domains.noisy_teleporter import create_mdp 

# rapport_algorithms contains solution methods for the models build using rapport_models
# from rapport_algorithms.markov.uct import UCTPW

# import logging

# Misc packages required for tutorial
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import numpy as np
import time

# logging.basicConfig(level=logging.DEBUG)
mdp=create_mdp(noisy=False, goal_radius=5, minimum_actions_per_state=0, seed=15)

obj_dict = {
    "name": "my_uct",
    "rollout": mdp.widen_action_space,
    "reward": mdp.get_reward,
    "max": False,
    "goal_val": -500,
    "dead_end_val":50
}


root_parallel_uctpw=RPPWUCT(obj_dict, mdp.goal_proposition, mdp.deadend_proposition, mdp, black_box_sampler= mdp.sample_successor, B=1.9, C=1, alpha=0.1, beta=1, debug=False, jobs=4, num_runs=8, rng=np.random.default_rng(20), uct_weight=290, vote=False)
policy, num_trials, tree_depth, all_trials, final_success_rate = root_parallel_uctpw.run(100000,trials=500)
print(f"number of trials: {num_trials}, tree depth is: {tree_depth}, success rate is: {final_success_rate}")


def get_position(state):
    return (state.get_value('x'), state.get_value('y'))  # 假设状态有 x, y 属性

def visualize_trials(trial_paths, goal_x, goal_y, goal_size, get_position):
    """
    可视化多个 trial 的轨迹
    :param trial_paths: 一个大列表，每个元素是一个 trial path (状态列表)
    :param goal_state: 目标状态
    :param get_position: 一个函数，接受状态并返回 (x, y) 坐标
    """
    plt.figure(figsize=(8, 8))

    # 颜色映射，每个 trial 一个颜色
    cmap = plt.get_cmap("coolwarm", len(trial_paths))

    for i, trial in enumerate(trial_paths):
        positions = [get_position(state[0]) for state in trial]
        x, y = zip(*positions)
        
        plt.plot(x, y, marker="o", linestyle="-", color=cmap(i), alpha=0.6, label=f"Trial {i+1}")
        # print(f"x: {x}, y:{y}")

    # 标注起点（每个 trial 可能不同）
    start_x, start_y = (0,0)
    plt.scatter(start_x, start_y, color="green", s=100, label="Start")

    # 标注目标点
    goal_size *= 2
    goal_rect = patches.Rectangle(
        (goal_x - goal_size / 2, goal_y - goal_size / 2),  # 计算左下角坐标
        goal_size, goal_size, 
        linewidth=2, edgecolor="red", facecolor="red", alpha=0.3, label="Goal Area"
    )
    plt.gca().add_patch(goal_rect)
    plt.scatter(goal_x, goal_y, color="red", s=100, label="Goal")

    plt.title("UCT + Progressive Widening Trials")
    # plt.legend()
    plt.grid()
    plt.savefig("output.png")

# visualize_trials(all_trials, 100, 100, 5, get_position)

# dot=leaf_parallel_uctpw.to_dot()
# dot.render("uct_tree", format="pdf", view=False)