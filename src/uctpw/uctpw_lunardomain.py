"""Test script for evaluating Progressive Widening MCTS on the Lunar Lander environment."""

from para_conti_algorithms.lunar_lander.lunar_lander import create_mdp
from rapport_algorithms.markov.uct import UCTPW
from rapport_models.markov.state import State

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
import graphviz
import logging
# logging.basicConfig(level=logging.DEBUG)


mdp=create_mdp(noisy=False, seed=10)

obj_dict = {
    "name": "my_uct",
    "rollout": mdp.widen_action_space,
    "reward": mdp.get_reward,
    "max": True,
    "goal_val": 100,
    "dead_end_val":-100
}


uctpw=UCTPW(obj_dict, mdp.goal_proposition, mdp.deadend_proposition, mdp, black_box_sampler= mdp.sample_successor, B=2, C=1, alpha=0.12, beta=1, debug=False, rng=np.random.default_rng(1), uct_weight=7, uct_max_trial_length=200)
policy, num_trials, tree_depth, all_trials, success_rate = uctpw.run(100000,trials=4000)
print(f"number of trials: {num_trials}, tree depth is: {tree_depth}, success rate is: {success_rate}")

# dot=uctpw.to_dot()
# dot.render("uct_tree", format="pdf", view=False)