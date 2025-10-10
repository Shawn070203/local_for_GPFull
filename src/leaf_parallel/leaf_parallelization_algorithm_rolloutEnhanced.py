from rapport_algorithms.markov.uct import UCTPW
import logging
import multiprocessing
from multiprocessing import Pool
import gc
import numpy as np
import os
from rapport_models.markov.state import State
from rapport_domains.noisy_teleporter import NoisyTeleporter, NoisyTeleporterMDP, create_mdp 


# logging.basicConfig(level=logging.DEBUG)

class RPPWUCT(UCTPW):
    """Class for root parallel UCT MCTS with Progressive Widening.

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
        sampler_seeds=0,
        vote=False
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
        self._vote = vote

    @staticmethod
    def instantiate_and_run(leaf_parallel_uct_args, init_state):
        pw_uct = UCTPW(**leaf_parallel_uct_args)
        pw_uct._mdp.set_rng(pw_uct._rng)
        # pw_uct._init_state(state=init_state, tree_level=0, parent_node=None, prev_action=None)
        pw_uct._mdp.set_initial_state(init_state)
        # pw_uct._mdp.set_initial_state(State({'x': 7, 'y': 2}))
        policy = pw_uct.run(trials=30, t=100000, initial_tree_level=0)
        
        best_action = policy[0].get_action(init_state)
        root_stats = pw_uct._node_stats[(init_state, 0)][(None, None)]
        del pw_uct
        gc.collect()
        return (best_action, root_stats)

    def _widen_action_space(self, parent_node, last_action, current_state, current_level
    ) -> str:
        agent_pool = multiprocessing.get_context("fork").Pool(processes=self._jobs)
        pw_uct_args_all = self.create_leaf_parallel_uct_args_all()
        parallel_inputs = [(pw_uct_args, current_state) for pw_uct_args in pw_uct_args_all]
        para_results = agent_pool.starmap(self.instantiate_and_run, parallel_inputs)
        best_actions, all_root_stats = zip(*para_results)
        agent_pool.close()

        if self._vote:
            best_action = self.similarity_vote(best_actions, all_root_stats)
        else:
            best_action = self.similarity_merge(best_actions, all_root_stats, current_state, current_level, parent_node, last_action, gamma=0.5)
        return self._mdp.extend_action_space_from_vector(state=current_state, vector=best_action)

    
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

        pw_uct_args_all = []
        for i in range(self._num_runs):
            mdp = create_mdp(noisy=False, goal_radius=2, minimum_actions_per_state=0, seed=self._sampler_seeds[i])
            obj_dict = {
                "name": "my_uct",
                "rollout": mdp.widen_action_space,
                "reward": mdp.get_reward,
                "max": False,
                "goal_val": -1000,
                "dead_end_val":50
            }
            pw_uct_args_all.append(
                {
                    "objective": obj_dict,
                    "goal_prop": self._goal_prop,
                    "dead_end_prop": self._dead_end_prop,
                    "mdp": mdp,
                    "uct_weight": 200,
                    "uct_max_trial_length": self._uct_max_trial_length,
                    "black_box_sampler": mdp.sample_successor,
                    "debug": self._debug,
                    "B": self._B,
                    "C": self._C,
                    "alpha": self._alpha,
                    "beta": self._beta,
                    "rng": np.random.default_rng(self._rng.integers(0, 100)),
                    "rollout_steps": self._rollout_steps,
                    "debug": self._debug,
                }
            )

        return pw_uct_args_all

    def similarity_merge(self, best_actions, all_root_stats, current_state, current_level, parent_node, last_action, gamma=0.5):
        node_stats = self._node_stats[(current_state, current_level)][(parent_node, last_action)]
        actions = []
        q_values = []
        visit_counts = []
        for stats in all_root_stats:
            enabled_actions = stats._enabled_actions
            for action in enabled_actions:   # action is a string
                if action in node_stats._enabled_actions:
                    if self._debug:
                        print(f"WARNING: duplicate action generated: {action}")
                else:
                    # prepare for data lists
                    actions.append(action)
                    q_values.append(stats.get_Q_val(action))
                    visit_counts.append(stats.num_state_action_visits(action))
        # change data to numpy array
        node_stats._fully_explored = False
        actions_vector = np.array([[float(a.split('_')[1]), float(a.split('_')[2])] for a in actions]) 
        q_values = np.array(q_values)
        visit_counts = np.array(visit_counts)
        # calculate similarity
        K = np.exp(-gamma * (actions_vector[:, np.newaxis, 0]**2 + actions_vector[:, 0]**2 - 2 * actions_vector[:, np.newaxis, 0] * actions_vector[:, 0] * np.cos(actions_vector[:, np.newaxis, 1] - actions_vector[:, 1])))
        N_sim = visit_counts + np.sum(K * visit_counts, axis=1) - np.diag(K) * visit_counts
        weighted_q = visit_counts * q_values + np.sum(K * (visit_counts * q_values), axis=1) - np.diag(K) * (visit_counts * q_values)
        Q_sim = weighted_q / N_sim
        # choose the best action
        best_index = np.argmin(Q_sim)
        best_action = actions[best_index]

        return actions_vector[best_index]

    def similarity_vote(self, best_actions, all_root_stats, gamma=0.5):
        q_values = []
        for i in range(len(best_actions)):
            q_values.append(all_root_stats[i].get_Q_val(best_actions[i]))
        best_actions_xy = np.array([
            [float(a.split('_')[1]) * np.cos(float(a.split('_')[2])),
            float(a.split('_')[1]) * np.sin(float(a.split('_')[2]))]
            for a in best_actions
        ]) 
        K = np.exp(-gamma * np.linalg.norm(best_actions_xy[:, np.newaxis] - best_actions_xy, axis=2) ** 2)
        Kv = K @ np.array(q_values)

        best_index = np.argmin(Kv)
        # print(f"best_index: {best_index}")
        return np.array([float(best_actions[best_index].split('_')[1]), float(best_actions[best_index].split('_')[2])])