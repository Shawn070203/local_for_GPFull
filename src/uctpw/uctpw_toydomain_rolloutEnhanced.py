"""Test script for evaluating rollout enhanced Progressive Widening MCTS on the Random Telepoter environment."""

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
from para_conti_algorithms.src.leaf_parallel.leaf_parallelization_algorithm_rolloutEnhanced import RPPWUCT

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
    return (state.get_value('x'), state.get_value('y'))  # Assume the state has x and y attributes.

def visualize_trials(trial_paths, goal_x, goal_y, goal_size, get_position):
    """
    Visualize the trajectories for multiple trials.
    :param trial_paths: A large list where each element is one trial path, as a list of states.
    :param goal_state: The goal state.
    :param get_position: A function that accepts a state and returns (x, y) coordinates.
    """
    plt.figure(figsize=(8, 8))

    # Color mapping, one color per trial.
    cmap = plt.get_cmap("coolwarm", len(trial_paths))

    for i, trial in enumerate(trial_paths):
        positions = [get_position(state[0]) for state in trial]
        x, y = zip(*positions)
        
        plt.plot(x, y, marker="o", linestyle="-", color=cmap(i), alpha=0.6, label=f"Trial {i+1}")
        # print(f"x: {x}, y:{y}")

    # Mark the starting point, which may differ for each trial.
    start_x, start_y = (0,0)
    plt.scatter(start_x, start_y, color="green", s=100, label="Start")

    # Mark the goal point.
    goal_size *= 2
    goal_rect = patches.Rectangle(
        (goal_x - goal_size / 2, goal_y - goal_size / 2),  # Compute the lower-left corner coordinates.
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
