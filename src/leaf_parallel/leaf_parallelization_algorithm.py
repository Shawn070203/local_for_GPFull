"""Define leaf parallel MCTS class"""

from rapport_algorithms.markov.uct import UCTPW
import logging
import multiprocessing
from multiprocessing import Pool
import gc
import numpy as np
import os


class LPPWUCT(UCTPW):
    """Class for leaf parallel UCT MCTS with Progressive Widening.

    Attributes:
        _objective: Information regarding objectives and reward functions.
                    A dictionary containing:
                    'rollout': The roll-out policy. For exploring unseen states.
                    'reward': A reward function R(s,a,s')
                    'max': True if we wish to max objective. False if min
                    'goal_val': A reward given to goal states ending trials.
                    'dead_end_val': A reward given to dead-end states.
        _goal_prop: A proposition telling us we're at a goal state.
        _dead_end_prop: A proposition telling us we're at a dead end.
        _uct_weight: The weight balancing exploration and exploitation.
                     By default, we use the current value estimate of the state
                     for this.
        _uct_max_trial_length: Maximum trial length in UCT.
        _policy: The policy resulting from UCT.
        _node_stats: A dictionary from node to statistics about that node.
                     To treat this as a tree, we distinguish between nodes
                     with different parents
        _debug: If True, prints debug statements
        _mdp: The model we are trying to solve. If the dynamics of this model
              are unknown, all this mdp needs to provide is knowledge of the
              enabled actions from a state. Then provide a black box sampler
              to simulate successor states.
        _black_box_sampler: If None, then we use _sample_successor for sampling
                            through the model during trials. If not None, this
                            should be a function that returns a successor state
                            given a state and action, and this function is used
                            instead of _sample_successor.
        _B: multiplier for progressive widening on the action space
        _alpha: exponent  for progressive widening on the action space
        _C: multiplier for progressive widening on the state space
        _beta: exponent  for progressive widening on the state space
        _jobs: Number of threads to use for parallelization.
        _sampler_seed: seed of initialising runs
        _num_runs: Number of tasks to run.
    """
    def __init__(
        self,
        objective,
        goal_prop,
        dead_end_prop,
        mdp,
        uct_weight=None,
        uct_max_trial_length=100,
        black_box_sampler=None,
        black_box_trial_reset=None,
        debug=False,
        B=1,
        C=1,
        alpha=0.3,
        beta=0.5,
        rng=None,
        rollout_steps=-1,
        jobs=1,
        num_runs=1,
        sampler_seeds=0
    ):
        super().__init__(
            objective=objective,
            goal_prop=goal_prop,
            dead_end_prop=dead_end_prop,
            mdp=mdp,
            uct_weight=uct_weight,
            uct_max_trial_length=uct_max_trial_length,
            black_box_sampler=black_box_sampler,
            black_box_trial_reset=black_box_trial_reset,
            debug=debug,
            rng=rng,
            rollout_steps=rollout_steps,
            C=C,
            B=B,
            beta=beta,
            alpha=alpha
        )


        self._jobs = jobs
        self._num_runs = num_runs
        self._sampler_seeds=sampler_seeds

    @staticmethod
    def instantiate_and_run(leaf_parallel_uct_args, state, n_rollout_nodes):
        pw_uct = UCTPW(**leaf_parallel_uct_args)
        pw_uct._mdp.set_rng(pw_uct._rng)
        reward_and_result = pw_uct._simulate(state, n_rollout_nodes)
        # print(f"Running in process: {os.getpid()}")
        del pw_uct
        gc.collect()
        return reward_and_result

    def _simulate(self, state, n_rollout_nodes):
        n_rollout_nodes = min(n_rollout_nodes, self._rollout_steps - 1)
        total_reward = 0
        reward = 0
        total_result = 0

        current_state = state
        at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
        at_dead_end = self._dead_end_prop.cond.check_cond_sat(None, current_state)

        if (not at_goal or not at_dead_end) and n_rollout_nodes >= 0:
            agent_pool = multiprocessing.get_context("fork").Pool(processes=self._jobs)
            pw_uct_args_all = self.create_leaf_parallel_uct_args_all()
            parallel_inputs = [(pw_uct_args, state, n_rollout_nodes) for pw_uct_args in pw_uct_args_all]
            para_results = agent_pool.starmap(self.instantiate_and_run, parallel_inputs)
            reward, result = zip(*para_results)
            total_reward = sum(reward) / len(reward)
            # total_reward = min(reward)
            total_result = sum(result) / len(result)
            agent_pool.close()
            
        if at_goal:
            total_reward += self._objective.goal_val
            logging.debug("this trail ended at goal!")
            total_result = 1
        elif at_dead_end:
            total_reward += self._objective.dead_end_val
            logging.debug("this trail ended at dead end...")
        else:
            total_reward += self._val_heuristic_fn(current_state)

        return (total_reward, total_result)
    
    def create_leaf_parallel_uct_args_all(self):
        if self._sampler_seeds is not None:
            if isinstance(self._sampler_seeds, int):
                self._sampler_seeds = list(range(self._sampler_seeds, self._sampler_seeds + self._num_runs))
            elif len(self._sampler_seeds) != self._num_runs:
                raise RuntimeError(
                    "Mismatch between number of sampler random seeds and number of jobs"
                )
        else:
            self._sampler_seeds = [None] * self._num_runs

        pw_uct_args_all = [
            {
                "objective": self._objective,
                "goal_prop": self._goal_prop,
                "dead_end_prop": self._dead_end_prop,
                "mdp": self._mdp,
                "uct_weight": self._uct_weight,
                "uct_max_trial_length": self._uct_max_trial_length,
                "black_box_sampler": self._black_box,
                "black_box_trial_reset": self._black_box_reset,
                "debug": self._debug,
                "B": self._B,
                "C": self._C,
                "alpha": self._alpha,
                "beta": self._beta,
                "rng": np.random.default_rng(self._sampler_seeds[i]),
                "rollout_steps": self._rollout_steps,
            }
            for i in range(self._num_runs)
        ]

        return pw_uct_args_all
