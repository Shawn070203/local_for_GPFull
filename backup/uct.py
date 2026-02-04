#!/usr/bin/env python3
""" Code for running Monte-Carlo Tree Search with UCT.

This class uses the LRTDP implementation as a template.
This is fine since both are forms of Trial-Based Heuristic
Tree Search

Author: Charlie Street, Nick Hawes
Owner: Charlie Street
"""

from __future__ import annotations

import sys
import logging

try:
    from rapport_utils.cython import cython_utils

    CYTHON_IMPORTED = True
except:
    CYTHON_IMPORTED = False

from rapport_models.markov.policy import DeterministicMemorylessPolicy
from rapport_algorithms.markov.lrtdp import LRTDP, MinMaxObjective
from rapport_models.markov.condition import (
    CumulativeCondition,
    NegationCondition,
    AlwaysTrueCondition,
    Proposition,
)
from rapport_models.markov.state_factor import FloatStateFactor
import dataclasses
import typing
import logging

import random
import time
import numpy as np
from math import isnan

if typing.TYPE_CHECKING:
    from rapport_models.markov.state import State
    from rapport_models.markov.mdp import MDP
    from rapport_models.markov.semi_mdp import DurativeProbTransition


class MCTSNodeStats:
    """Class for storing statistics about a node in the MCTS tree.

    Attributes:
        _num_visits: How many times have we visited this state?
        _enabled_actions: The enabled actions at the state
        _action_visits: Dictionary from actions to num times visited.
        _fully_explored: Have all actions been visited at least once?
        _state: The MDP state this node is for
        _tree_level: The level of this node in the MCTS tree
        _parent_state: The parent state of this node
        _children: A set of (succ, prev_action) pairs specifying the children
                   to this node
        _value: The current value of this node
        _minmax: A min or max operator depending on our objective
    """

    def __init__(
        self, enabled_actions, state, tree_level, parent_node, prev_action, max_obj
    ):
        """Initialises attributes.

        Args:
            enabled_actions: The enabled actions of the state.
            state: The state for this node
            tree_level: The level of this node in the tree.
            parent_node: The parent node to this node
            prev_action: The action that led to this node
            max_obj: True if we are to maximise. If False, we minimise
        """

        self._num_visits = 0
        self._fully_explored = False
        self._enabled_actions = enabled_actions
        self._action_visits = {act: 0 for act in enabled_actions}
        self._Q_vals = {act: 0.0 for act in enabled_actions}
        # I add this line to record rewards for the state-action pairs
        self._action_values = {act: [] for act in enabled_actions}
        self._value = 0
        self._state = state
        self._tree_level = tree_level
        self._parent_node = parent_node
        self._prev_action = prev_action
        self._children = set([])

        if max_obj:
            self._minmax = max
            self._argminmax = np.argmax
        else:
            self._minmax = min
            self._argminmax = np.argmin

    def _update_Q(self, action, new_Q):
        """Updates Q value of state (aux function).

        Args:
            action: The action executed
            new_Q: The returned cumulative reward from executing the action
        """
        current_total = self._action_visits[action] * self._Q_vals[action]
        self._Q_vals[action] = (current_total + new_Q) / (
            self._action_visits[action] + 1.0
        )

    # I add this line to record rewards for the state-action pairs
    def _update_action_value(self, action, new_Q):
        """Updates the action value of the state-action pair.

        Args:
            action: The action executed
            new_Q: The returned cumulative reward from executing the action
        """
        self._action_values[action].append(new_Q)


    def new_visit(self, action, new_Q):
        """Increments visit counts based on action and updates Q.

        Args:
            action: The action executed
            new_Q: The returned cumulative reward from executing the action
        """

        self._update_Q(action, new_Q)
        # I add this line to record rewards for the state-action pairs
        self._update_action_value(action, new_Q)

        self._action_visits[action] += 1
        self._num_visits += 1

        if not self._fully_explored:
            for act in self._action_visits:
                if self._action_visits[act] == 0:
                    return

            self._fully_explored = True

    def is_fully_explored(self):
        """Is the node fully explored?"""
        return self._fully_explored

    def num_state_visits(self):
        """How many times has this state been visited?"""
        return self._num_visits

    def num_state_action_visits(self, action):
        """How many times have executed action in this state?"""
        return self._action_visits[action]

    def get_enabled_actions(self):
        """Get the enabled actions of the state."""
        return self._enabled_actions

    def get_Q_val(self, action):
        """Returns Q value for state action pair.

        Args:
            action: The action executed

        Returns:
            Q: The q value for this state and action
        """
        return self._Q_vals[action]

    def get_children(self):
        """Return the children of the node.

        Returns:
            children: The child nodes of this node
        """
        return self._children

    def get_value(self):
        """Returns value of MCTS node.

        Returns:
            value: The value of the node.
        """
        values = self._Q_vals.values()
        if not values:
            return 0
        self._value = self._minmax(values)
        return self._value

    # I add this line to record rewards for the state-action pairs
    def get_action_values(self, action):
        """Returns the action values of the state-action pairs.

        Returns:
            action_values: A dictionary from actions to the list of action values
        """
        return self._action_values[action]

    def __repr__(self):
        """For debugging purposes, make it easier to print a node."""
        return "MCTSNodeStats(" + str(self._state) + ", " + str(self._tree_level) + ")"


@dataclasses.dataclass
class UCTObjective:
    """
    Objective for LRTDP algorithm

    Attributes:
        name: Name of the objective
        rollout: The rollout policy for exploring unseen states. Function receiving a state and returning an action,
                 or None if there aren't any actions to take.
        reward: A reward function R(s,a,s')
        min_or_max_objective: True if we wish to max objective. False if min
        goal_val: A reward given to goal states ending trials.
        dead_end_val: A reward given to dead-end states.
        value_heuristic: A function of state f(s) used to
                         estimate the return from the state after the max tree
                         depth is reached. If not provided, a value of 0 is
                         used.
    """

    name: str
    rollout: typing.Callable[[State], typing.Optional[str]]
    reward: typing.Callable[[State, str, State], float]
    min_or_max_objective: MinMaxObjective
    goal_val: float
    dead_end_val: float
    value_heuristic: typing.Optional[typing.Callable[[State], float]] = None

    @classmethod
    def from_dict(cls, obj_dict: typing.Dict[str, typing.Any], name: str):
        """
        Create a UCTObjective from the old dictionary format

        Args:
            obj_dict: Dictionary containing the objective attributes
            name: Name of the objective, not stored in the dictionary

        Returns:
            UCTObjective: The objective object
        """
        return cls(
            name,
            obj_dict["rollout"] if "rollout" in obj_dict else None,
            obj_dict["reward"],
            MinMaxObjective.MAXIMISE if obj_dict["max"] else MinMaxObjective.MINIMISE,
            obj_dict["goal_val"],
            obj_dict["dead_end_val"],
            obj_dict["value_heuristic"] if "value_heuristic" in obj_dict else None,
        )

    def __getitem__(self, key):
        # One key renamed from dictionary format
        if key == "max":
            return self.min_or_max_objective == MinMaxObjective.MAXIMISE
        return getattr(self, key)

    def __setitem__(self, key, value):
        # One key renamed from dictionary format
        if key == "max":
            self.min_or_max_objective = (
                MinMaxObjective.MAXIMISE if value else MinMaxObjective.MINIMISE
            )
        else:
            setattr(self, key, value)


class UCT(LRTDP):
    """Class for UCT MCTS.

    This carries out MCTS using Upper Confidence Trees.

    Attributes:
        _policy: The policy resulting from UCT.
        _node_stats: A dictionary from node to statistics about that node.
                     To treat this as a tree, we distinguish between nodes
                     with different parents

    """

    MIN_BIAS = 1

    def __init__(
        self,
        objective: typing.Union[UCTObjective, typing.Dict],
        goal_prop: Proposition,
        mdp: MDP,
        dead_end_prop: typing.Optional[Proposition] = None,
        uct_weight: typing.Optional[float] = None,
        uct_max_trial_length: int = 100,
        black_box_sampler: typing.Optional[typing.Callable[[State, str], State]] = None,
        black_box_trial_reset=None,
        debug=False,
        rng: np.random.Generator = None,
        rollout_steps=-1,
    ) -> None:
        """
        Args:
            objective: Object containing information about objectives and reward functions.
            goal_prop: A proposition telling us we're at a goal state.
            dead_end_prop: A proposition telling us we're at a dead end.
            uct_weight: The weight balancing exploration and exploitation.
                        By default, we use the current value estimate of the state
                        for this.
            uct_max_trial_length: Maximum trial length in UCT.
            debug: If True, prints debug statements
            mdp: The model we are trying to solve. If the dynamics of this model
                 are unknown, all this mdp needs to provide is knowledge of the
                 enabled actions from a state. Then provide a black box sampler
                 to simulate successor states.
            black_box_sampler: If None, then we use _sample_successor for sampling
                       through the model during trials. If not None, this
                       should be a function that returns a successor state
                       given a state and action, and this function is used
                       instead of _sample_successor.
            rng: The numpy Generator to use for randomness in this UCT instance.
            rollout_steps: How many steps of rollout to use when initialising a
                           value throught simulation. -1 is interpreted as
                           uct_max_trial_length, 0 implies no rollouts, and any
                           other number is the number of rollouts used in a trial
                           up to the uct_max_trial_length.
        """
        if isinstance(objective, dict):
            objective = UCTObjective.from_dict(objective, "dict_objective")
        self._objective = objective
        self._goal_prop = goal_prop
        if dead_end_prop is not None:
            self._dead_end_prop = dead_end_prop
        else:
            self._dead_end_prop = Proposition(
                "no_dead_ends", NegationCondition(AlwaysTrueCondition())
            )
        self._uct_weight_value = uct_weight
        self._uct_max_trial_length = uct_max_trial_length
        self._mdp = mdp
        self._debug = debug
        if rng is None:
            # This generates a random seed based on time, but which we can actually observe if needed.
            self.seed = random.randrange(sys.maxsize)
            self._rng = np.random.default_rng(self.seed)
            self._python_rng = random.Random(self.seed)
        else:
            self._rng = rng
            # It's not possible to tell from the seed sequence of the numpy generator whether the seed was specified
            # or not, but the default seeds are super long, on the order of 39 digits, if we really wanted to try and
            # work out whether it was manually specified. For now, just set the seed on the python rng to the same
            # one as is being used by the numpy rng
            # self.seed = self._rng.bit_generator.seed_seq.entropy
            # self._python_rng = random.Random(self.seed)
            # self.seed = 1
            # self._python_rng = random.Random(self.seed)

        if rollout_steps == -1:
            self._rollout_steps = uct_max_trial_length
        else:
            self._rollout_steps = rollout_steps

        self._black_box = black_box_sampler
        self._black_box_reset = black_box_trial_reset
        if self._black_box is not None:
            self._sample_successor = self._sample_successor_from_black_box
        else:
            self._sample_successor = self._sample_successor_from_mdp

        self._reward_fn = self._objective.reward

        if self._objective.value_heuristic is not None:
            self._val_heuristic_fn = self._objective.value_heuristic
        else:
            # this maintains backward compatibility
            self._val_heuristic_fn = self._default_heuristic_fn

        if self._objective.min_or_max_objective == MinMaxObjective.MAXIMISE:
            self._argminmax = np.argmax
            self._minmax = max
            self._minmax_sign = 1
        else:
            self._argminmax = np.argmin
            self._minmax = min
            self._minmax_sign = -1

        if self._objective.rollout is None:
            self._objective.rollout = self._random_rollout

        self._clear()

    def set_rng(self, new_seed):
        """
        Update the random number generator to use this seed

        Args:
            new_seed:
        """
        self.seed = new_seed
        self._rng = np.random.default_rng(self.seed)
        self._python_rng = random.Random(self.seed)

    def _default_heuristic_fn(self, state: State) -> float:
        return 0

    def _uct_weight(
        self,
        state: State,
        tree_level: int,
        parent_node: MCTSNodeStats,
        previous_action: str,
    ) -> float:
        if self._uct_weight_value is not None:
            return self._uct_weight_value
        return max(
            abs(self._get_value(state, tree_level, parent_node, previous_action)),
            self.MIN_BIAS,
        )

    def _random_rollout(self, state: State) -> typing.Optional[str]:
        """
        Returns a random choice from the actions enabled in this state.
        """
        enabled_actions = self._mdp.enabled_actions(state)
        if not enabled_actions:
            # If there aren't any actions enabled then we can't do anything in the state. This is an indicator of a
            # dead end state
            return None

        # return self._python_rng.choice(enabled_actions)
        return self._rng.choice(enabled_actions)

    def _clear(self):
        """Clears up everything from one run to another."""

        self._node_stats = {}
        self._policy = None
        self._solved = {}

    def get_policy(
        self, min_level: int = 0, max_level: int = None, reset_policy: bool = False
    ):
        """Returns a Rapport DeterministicMemoryless policy.

        If policy doesn't already exist, it builds a greedy policy using the
        Q values.

        Returns:
            policy: The deterministic memoryless policy
            min_level: The min level of states in the UCT tree to build a policy for.
            max_level: The max level of states in the UCT tree to build a policy for.
            reset_policy: If there is previous policy, ignore it

        """
        if reset_policy:
            self._policy = None

        if self._policy is not None:
            return self._policy

        if max_level is None:
            # adding +1 because I'm too lazy to think/check if this makes sense...
            max_level = self._uct_max_trial_length + 1

        state_action_mapping = {}
        state_levels = {}
        best_visits = {}

        for state, level in self._node_stats:
            if level >= min_level and level <= max_level:
                for parent_act_pair in self._node_stats[(state, level)]:
                    # print(f"{level} parent, act:", parent_act_pair)
                    current_node = self._node_stats[(state, level)][parent_act_pair]
                    # print(f"{current_node}")
                    if current_node.is_fully_explored():
                        # Get the action from the node closest to the root/min level
                        if state not in state_levels or level <= state_levels[state]:
                            enabled = np.array(current_node.get_enabled_actions())
                            # More common to get policy action based on num visits

                            visits = np.array(
                                [
                                    current_node.num_state_action_visits(action)
                                    for action in enabled
                                ]
                            )

                            best_num_visits = visits.max()
                            if (
                                state in state_levels
                                and state_levels[state] == level
                                and best_num_visits <= best_visits[state]
                            ):
                                continue

                            # final all actions with max visit count
                            maxes = np.argwhere(visits == best_num_visits)

                            # if there are multiple, tie-break on q values
                            if len(maxes) > 1:
                                # q values for just the most-visited state-action pairs
                                q_vals = np.array(
                                    [
                                        current_node.get_Q_val(action[0])
                                        for action in enabled[maxes]
                                    ]
                                )
                                # find the index of the best q value
                                best_arg = self._argminmax(q_vals)
                                # ignoring tie-breaking on same values here because the enabled actions are shuffed during search anyway
                                policy_action = enabled[maxes][best_arg][0]
                            else:
                                policy_action = enabled[maxes][0][0]

                            state_action_mapping[state] = policy_action
                            state_levels[state] = level
                            best_visits[state] = max(visits)

        # print(state_action_mapping)
        self._policy = DeterministicMemorylessPolicy(
            state_factors=self._mdp._state_factors,
            state_action_map=state_action_mapping,
        )
        return self._policy

    def get_state_action_stats(self, query_state, query_level):
        """Returns a list of the (action, action visits, q value) for the enabled actions of the state at the given level of the tree."""
        for state, level in self._node_stats:
            if level == query_level:
                for parent_act_pair in self._node_stats[(state, level)]:
                    if state == query_state:
                        current_node = self._node_stats[(state, level)][parent_act_pair]
                        enabled = current_node.get_enabled_actions()
                        return [
                            (
                                action,
                                current_node.num_state_action_visits(action),
                                current_node.get_Q_val(action),
                            )
                            for action in enabled
                        ]

    def get_parent_node_for_state(
        self,
        query_state: State,
        query_level: int,
        parent_state: State,
        parent_action: str,
    ) -> typing.Union[MCTSNodeStats, None]:
        query_pair = (query_state, query_level)
        # logging.debug(
        #     f"Trying to retrieve parent node for state {query_state}\nat level {query_level}\nwith parent state {parent_state}\nparent action {parent_action}"
        # )
        try:
            node_stats = self._node_stats[query_pair]

            parent_node = None
            for (node, action), v in node_stats.items():
                if parent_state is None and parent_action is None:
                    # If the parent and action are none, we are trying to retrieve stats for the root node, which is
                    # the value
                    return v
                if (
                    node._state.__hash__() == parent_state.__hash__()
                    and action == parent_action
                ):
                    parent_node = node

                    # print(
                    #     "parent pair", ((parent_state, query_level - 1), parent_action)
                    # )
                    # print("parent node", parent_node)
                    break
            return parent_node
        except KeyError as e:
            raise Exception(f"Invalid initial state/tree level given: {e}")

    def to_dot(
        self,
        compress_state=False,
        compress_costs=False,
        max_level=None,
        nonzero_Q_only=False,
    ):
        """Returns a dot object for visualising the UCT tree

        Args:
            nonzero_reward_only: If true, only draws nodes in the tree which are connected to nodes with nonzero Q
                                 values.

        Returns:
            A string in the dot language representing the UCT tree.

        """

        if max_level is None:
            # adding +1 because I'm too lazy to think/check if this makes sense...
            max_level = self._uct_max_trial_length + 1

        state_shape = "oval"
        action_shape = "box"

        from graphviz import Digraph

        dot = Digraph("UCT tree", strict=True)

        def to_state_level_string(state, level):
            return (state, level).__hash__().__str__()

        def to_state_action_string(state, action, level):
            return (state, level, action).__hash__().__str__()

        def to_node_label(node):
            if compress_state:
                state_label = "State"
            else:
                state_label = node._state.__str__()

            return f"{state_label}\nN(s): {node.num_state_visits()}"

        def to_action_node_label(node, action):
            cost = node.get_Q_val(prev_action)
            if compress_costs and not isnan(cost):
                cost_string = int(cost)
            else:
                cost_string = cost

            return (
                f"{action}\nQ(s,a): {cost_string}\nN(s,a): {node.num_state_action_visits(action)}",
                cost_string,
            )

        for state, level in self._node_stats:
            if level <= max_level:
                for parent_node, prev_action in self._node_stats[(state, level)]:
                    drew_node = False

                    current_node = self._node_stats[(state, level)][
                        (parent_node, prev_action)
                    ]

                    current_node_dot_name = to_state_level_string(
                        current_node._state, current_node._tree_level
                    )
                    current_node_label = to_node_label(current_node)

                    if self._goal_prop.cond.check_cond_sat(None, current_node._state):
                        current_node_shape = "doublecircle"
                    elif self._dead_end_prop.cond.check_cond_sat(
                        None, current_node._state
                    ):
                        current_node_shape = "doubleoctagon"
                    else:
                        current_node_shape = state_shape

                    if parent_node is not None:
                        parent_node_dot_name = to_state_level_string(
                            parent_node._state, parent_node._tree_level
                        )
                        parent_node_label = to_node_label(parent_node)
                        parent_action_node_name = to_state_action_string(
                            parent_node._state, prev_action, level
                        )
                        action_node_label, cost_string = to_action_node_label(
                            parent_node, prev_action
                        )
                        if not nonzero_Q_only or nonzero_Q_only and cost_string != 0:
                            drew_node = True
                            dot.node(
                                parent_node_dot_name,
                                label=parent_node_label,
                                shape=state_shape,
                            )
                            dot.node(
                                parent_action_node_name,
                                label=action_node_label,
                                shape=action_shape,
                            )
                            dot.edge(parent_node_dot_name, parent_action_node_name)
                            dot.edge(parent_action_node_name, current_node_dot_name)

                    if drew_node:
                        dot.node(
                            current_node_dot_name,
                            label=current_node_label,
                            shape=current_node_shape,
                        )

        return dot

    def _init_state(
        self,
        state: State,
        tree_level: int,
        parent_node: MCTSNodeStats,
        prev_action: str,
    ):
        """Initialises a state.

        Initialises node stats for a state.

        Args:
            state: The state to be initialised
            tree_level: Level of the node in the tree
            parent_node: The parent node that led to state (at tree_level-1)
            prev_action: The action that led to state
        """
        new_node = (state, tree_level)
        if new_node not in self._node_stats:
            self._solved[new_node] = False
            self._node_stats[new_node] = {}

        parent_pair = (parent_node, prev_action)
        if parent_pair not in self._node_stats[new_node]:
            self._node_stats[new_node][parent_pair] = MCTSNodeStats(
                self._mdp.enabled_actions(state),
                state,
                tree_level,
                parent_node,
                prev_action,
                self._minmax == max,
            )

    def _get_value(self, state, tree_level, parent_node, prev_action):
        """Used for UCT weight if not specified

        Returns the value of the state.
        The value of the state is the max/min Q value.

        Args:
            state: The state whose value we want
            tree_level: The level in the MCTS tree
            parent_node: The parent node to the node
            prev_action: The action that led to the current node

        Returns:
            value: The value of that state
        """
        parent_pair = (parent_node, prev_action)
        return self._node_stats[(state, tree_level)][parent_pair].get_value()

    def _Q(self, state, tree_level, parent_node, prev_action, action):
        """Returns the Q value estimate for state action pair.

        Args:
            state: An MDP state
            tree_level: The level of the node in the tree
            parent_node: The parent node of the node
            prev_action: The action from parent_node that led to state
            action: An MDP action

        Returns:
            Q: The Q value
        """
        node = (state, tree_level)
        parent_pair = (parent_node, prev_action)
        return self._node_stats[node][parent_pair].get_Q_val(action)

    def _update_value(self, state, tree_level, parent_node, prev_action, action, new_Q):
        """Updates value of state/action pair based on return new_Q.

        Args:
            state: The state to update
            tree_level: Level in the MCTS tree
            parent_node: The parent to the node in the MCTS tree
            prev_action: The action from parent_node that led to state
            action: The action executed
            new_Q: The new Q value
        """

        self._observe_q_update(state, tree_level, action, new_Q)

        node = (state, tree_level)
        parent_pair = (parent_node, prev_action)
        self._node_stats[node][parent_pair].new_visit(action, new_Q)

        if self._debug:
            print(
                "  updated:",
                str(node),
                "N(S)=",
                self._node_stats[node][parent_pair]._num_visits,
                "N(SA)=",
                self._node_stats[node][parent_pair].num_state_action_visits(action),
                "Q(S)=",
                self._node_stats[node][parent_pair]._Q_vals,
            )

    def _observe_q_update(self, state, tree_level, action, new_Q):
        """Function is called when a new q(s,a) estimate is returned for a state after a trial.

        Args:
            state (State): The state from which the action was taken.
            tree_level (int): The level of the tree the state is in.
            action (str): The action taken
            new_Q (float): The q value calculated from the trial.
        """
        pass

    def _bellman_update(self, state):
        """Not used within UCT-MCTS."""
        raise NotImplementedError("No Bellman Backups in MCTS")

    def _trial(
        self,
        initial_state: State,
        initial_tree_level: int = 0,
        parent_of_inital: MCTSNodeStats = None,
        prev_action: str = None,
    ):
        """Runs a single trial of MCTS starting from initial_state.

        Args:
            initial_state: The initial state of the MDP
            initial_tree_level: The level in the tree to start at. Setting to
                                something not equal to zero can be useful for
                                online planning
            parent_of_initial: A MCTSNodeStats object which is the parent of the
                               initial state. Used alongside initial tree level
                               if we wish to do online planning
            prev_action: The action from parent_of_initial that led to
                         initial_state
        """
        trial_path = []
        max_length = self._uct_max_trial_length
        parent_of_parents = None
        parent_node = None if parent_of_inital is None else parent_of_inital
        last_action = prev_action
        current_state = initial_state
        logging.debug("----------------- New trial ---------------------")
        logging.debug(f"Initial state {initial_state}")
        logging.debug(f"Initial tree level {initial_tree_level}")
        logging.debug(f"Action which led to the initial state {prev_action}")

        if self._black_box_reset is not None:
            self._black_box_reset()

        if self._debug:
            print("\n")

        while max_length >= 0:
            logging.debug(
                f"~~~~~~~~~~~~~~~~~ Remaining length of trial {max_length} ~~~~~~~~~~~~~~~~~~~"
            )
            # print("parent node", parent_node)
            # check current state is not dead or a goal state
            at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
            at_dead_end = self._dead_end_prop.cond.check_cond_sat(None, current_state)
            logging.debug(
                f"Current state at goal? {at_goal}. At dead end? {at_dead_end}."
            )

            if at_goal or at_dead_end:
                logging.debug("Selection ended because hit a goal or dead end.")
                break

            current_level = initial_tree_level + len(trial_path)
            logging.debug(f"Current tree level is {current_level}")
            action, succ_state, reward = self._select_action_then_sample_successor(
                parent_node, last_action, current_state, current_level
            )
            # I change reward so that bigger value means better.
            reward = -reward

            logging.debug(f"Selected action {action}.")
            logging.debug(f"Sampled successor {succ_state} with reward {reward}")
            # Can also be at a dead end if there are no actions available
            if action is None:
                break

            """
            Given a state, sample a 
            """
            trial_path.append(
                (current_state, current_level, parent_node, last_action, action, reward)
            )

            if self._debug:
                print("  path:", current_state, action, succ_state, reward)

            # keep hold of the parent state

            parent_of_parents = parent_node
            # TODO: This is very nasty.
            parent_node = self._node_stats[
                (current_state, initial_tree_level + len(trial_path) - 1)
            ][(parent_of_parents, last_action)]
            last_action = action
            current_state = succ_state

            # Is this a new node?
            if (current_state, last_action) not in parent_node._children:
                logging.debug(
                    "The successor generated by the action is a new node of the parent, so we have finished the selection procedure."
                )
                # print("new node")
                # TODO: Check based on action too
                break

            # Keep track of trials we have remaining
            max_length -= 1

        """
        # Do selection
        while self._node_stats[current_state].is_fully_explored():
            action = self._uct_action(current_state)
            # Sample successor
            succ_state, reward = self._sample_successor(current_state, action)
            trial_path.append((current_state,action,reward))
            current_state = succ_state

        # Expansion
        action = self._random_unexplored_action(current_state)
        # Deal with arriving at a goal/dead-end node
        if action is not None:
            succ_state, reward = self._sample_successor(current_state, action)
            trial_path.append((current_state,action,reward))
            current_state = succ_state
        """
        # Adding new state to the tree
        logging.debug(
            f"Added new state {current_state} at level {initial_tree_level + len(trial_path)} to the tree, generated by taking action {last_action}"
        )
        self._init_state(
            current_state,
            initial_tree_level + len(trial_path),
            parent_node,
            last_action,
        )
        # check if parent_node is not node
        # if can be done if initial state is at goal or in dead end :/
        if parent_node:
            # also add a child to parent state
            parent_node._children.add((current_state, last_action))

            # Simulate step
            # NOTE: simulated_reward is reward from current_state to terminal
            simulated_reward, simulated_result = self._simulate(current_state, max_length)
            # print("finished simulation")

            # Backpropagate step
            self._backpropagate(trial_path, simulated_reward)
            # print("finished backpropagation")
        return (trial_path, simulated_result)

    def _select_action_then_sample_successor(
        self,
        parent_node: MCTSNodeStats,
        last_action: str,
        current_state: State,
        current_level: int,
    ):
        """
        Given a state, sample a successor state and reward.
        """
        action = self._select_action(
            parent_node, last_action, current_state, current_level
        )

        if action is None:
            return None, None, None

        succ_state, reward = self._sample_successor(current_state, action)
        return action, succ_state, reward

    def _select_action(self, parent_node, last_action, current_state, current_level):
        if self._node_stats[(current_state, current_level)][
            (parent_node, last_action)
        ].is_fully_explored():
            logging.debug("Node is fully explored, choosing action based on UCT")
            action = self._uct_action(
                current_state, current_level, parent_node, last_action
            )
        else:
            logging.debug("Node is not fully explored, choosing random action")
            action = self._random_unexplored_action(
                current_state, current_level, parent_node, last_action
            )

        return action

    def _sample(self, dist):
        """Overwriting function to use efficient Cython sampling.

        Args:
            dist: The distribution (as a numpy array)

        Returns:
            sample: A sample from that distribution
        """
        if CYTHON_IMPORTED:
            return cython_utils.random_choice(dist)
        else:
            return super(UCT, self)._sample(dist)

    def _simulate(self, state, n_rollout_nodes):
        """Simulate trial from current_state to terminal state.

        Args:
            state: The start state for the simulation
            n_rollout_nodes: How many nodes of rollout do we have remaining?
                             Based on self._uct_max_length

        Returns:
            simulated_reward: The reward gained during simulation
        """

        # use the smallest of the remaining nodes (n_rollout_nodes) and the configured number of rollout steps allowed
        # subtract 1 since the loop below includes zero
        n_rollout_nodes = min(n_rollout_nodes, self._rollout_steps - 1)
        total_reward = 0
        reward = 0

        current_state = state
        at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
        at_dead_end = self._dead_end_prop.cond.check_cond_sat(None, current_state)


        # I add one parameter(rng) in _sample_successor to make self._rng able to control simulate process.
        while not (at_goal or at_dead_end) and n_rollout_nodes >= 0:
            rollout_action = self._objective.rollout(current_state)
            if rollout_action is not None:
                current_state, reward = self._sample_successor(
                    current_state, rollout_action
                )
                # I change reward so that bigger value means better.
                reward = -reward
                
                total_reward += reward

            at_goal = self._goal_prop.cond.check_cond_sat(None, current_state)
            at_dead_end = (
                self._dead_end_prop.cond.check_cond_sat(None, current_state)
                or rollout_action is None
                or current_state is None
            )

            if self._debug:
                print(f"   sim: current_state:{current_state}, reward:{reward}, at_goal:{at_goal}, at_dead_end:{at_dead_end}")

            # Bring us closer to our max limit
            n_rollout_nodes -= 1

        if at_goal:
            total_reward += self._objective.goal_val
            result = 1
            logging.debug("this trail ended at goal!")
        elif at_dead_end:
            total_reward += self._objective.dead_end_val
            result = 0
            logging.debug("this trail ended at dead end...")
        else:
            total_reward += self._val_heuristic_fn(current_state)
            result = 0
            # print("this trail was over max depth.")
        # print(f"total_reward: {total_reward}")

        return (total_reward,result)

    def _sample_successor_from_black_box(
        self, state: State, action: str
    ) -> typing.Tuple[typing.Optional[State], typing.Optional[float]]:
        """Sample a successor from a state action pair using a black box.

        Args:
            state: The state we are currently at
            action: The action being taken

        Returns:
            succ: The successor state. Can be none if the state has no actions
            reward: Reward gained in transition. Can be none if the state has no actions
        """
        succ = self._black_box(state, action)
        if succ is None:
            return None, None
        return succ, self._objective.reward(state, action, succ)

    def _sample_successor_from_mdp(
        self, state: State, action: str
    ) -> typing.Tuple[typing.Optional[State], typing.Optional[float]]:
        """Sample a successor from a state action pair using the MDP.

        Args:
            state: The state we are currently at
            action: The action being taken

        Returns:
            succ: The successor state. Can be none if the state has no actions
            reward: Reward gained in transition. Can be none if the state has no actions

        """

        possible_successors = self._mdp.get_transition_probs(state, action)
        if not possible_successors:
            # Dead end state
            return None, None

        # Avoid sampling
        if len(possible_successors) == 1:
            succ = list(possible_successors.keys())[0]
            reward = self._objective.reward(state, action, succ)
            return succ, reward

        keys = []
        vals = np.zeros(len(possible_successors))
        index = 0
        for next_s in possible_successors:
            keys.append(next_s)
            vals[index] = possible_successors[next_s]
            index += 1

        succ = keys[self._sample(vals)]
        reward = self._objective.reward(state, action, succ)

        return succ, reward

    def _backpropagate(self, trial_path, simulation_reward):
        """Back propagate the information gained in the trial.

        Args:
            trial_path: A list of (state, reward)
            simulation_reward: Reward gained from simulation
        """
        if self._debug:
            print("   backprop", trial_path, simulation_reward)

        current_return = simulation_reward
        for i in range(len(trial_path) - 1, -1, -1):
            (state, level, parent_node, prev_action, action, reward) = trial_path[i]
            current_return += reward
            self._update_value(
                state, level, parent_node, prev_action, action, current_return
            )

        # gamma = 0.95  # 折扣因子
        # current_return = simulation_reward

        # for i in range(len(trial_path) - 1, -1, -1):
        #     (state, level, parent_node, prev_action, action, reward) = trial_path[i]

        #     # discounted return
        #     current_return = reward + gamma * current_return

        #     self._update_value(
        #         state, level, parent_node, prev_action, action, current_return
        #     )

        if self._debug:
            print("   rewards:", current_return, simulation_reward)

    def _uct_action(self, state, tree_level, parent_node, prev_action):
        """Chooses the action to be picked during the selection stage.

        This uses UCB to include an exploration term

        Args:
            state: The state to be selected from
            tree_level: The level of the tree we're in
            parent_node: The parent of the node
            prev_action: The action from parent_node that led to state

        Returns:
            action: The action to select
        """

        parent_pair = (parent_node, prev_action)
        state_stats = self._node_stats[(state, tree_level)][parent_pair]
        enabled = state_stats.get_enabled_actions()
        # Should deal with issue of multiple equal cost actions
        self._rng.shuffle(enabled)
        uct_weight = self._uct_weight(state, tree_level, parent_node, prev_action)

        log_num_state_visits = np.log(state_stats.num_state_visits())
        best_score = None
        best_action = None
        for action, score in state_stats._Q_vals.items():
            explore_val = np.sqrt(
                log_num_state_visits / state_stats.num_state_action_visits(action)
            )

            updated_score = score + self._minmax_sign * uct_weight * explore_val
            if self._objective.min_or_max_objective == MinMaxObjective.MAXIMISE:
                if best_score is None or updated_score > best_score:
                    best_score = updated_score
                    best_action = action
            else:
                if best_score is None or updated_score < best_score:
                    best_score = updated_score
                    best_action = action

            if self._debug:
                print(f"UCT score {action}: {updated_score}")
        return best_action

    def _random_unexplored_action(self, state, tree_level, parent_node, prev_action):
        """Chooses action to be picked when exploring new actions from a node.

        We just choose the first action from those unexplored.

        Args:
            state: The state we are executing the action at
            tree_level: The level of the node in the tree
            parent_node: The parent node in the UCT tree
            prev_action: The previous action that led to state

        Returns:
            action: The action to execute (None if no actions)
        """

        parent_pair = (parent_node, prev_action)
        node_stats = self._node_stats[(state, tree_level)][parent_pair]

        # copy list - this approach is fast for small lists!
        # https://stackoverflow.com/questions/47859482/what-is-the-fastest-way-to-make-a-shallow-copy-of-list-in-python3-5
        actions = [*node_stats.get_enabled_actions()]
        # randomly perturb actions in-place
        self._rng.shuffle(actions)
        for action in actions:
            if node_stats.num_state_action_visits(action) == 0:
                return action
        return None

    def _check_solved(self, state):
        """Not used in UCT-MCTS."""
        raise NotImplementedError("No Check Solved in MCTS")

    def run(
        self,
        t: int,
        trials: int = None,
        initial_state: State = None,
        initial_tree_level: int = None,
        parent_of_initial: State = None,
        prev_action: str = None,
        max_policy_level: int = None,
    ):
        """Function runs UCT for a number of trials.

        Overwrites LRTDP run function to deal with UCT modifications

        Args:
            t: A time bound (in milliseconds) to run UCT for.
            trials: The number of trials to run. If set, used instead of t.
            initial_state: The initial state to start trials from. If None, use
                           mdp initial state
            initial_tree_level: Level of initial state in tree. If None, set to
                                0
            parent_of_initial: The parent node of the initial state. If None,
                               set to None
            prev_action: The previous action from parent_of_initial to reach
                         initial_state.
            max_policy_level: The deepest level of states in the tree to get a policy for. Defaults to the whole tree.

        Returns:
            policy: the resulting policy from running the algorithm.
            num_trials: the number of trials run
            tree_depth: the depth of the tree created

        Raises:
            bad_mdp: Raised if the MDP doesn't have a deterministic
                     initial state.
        """
        logging.debug(f"Starting UCT run at depth {initial_tree_level}")
        logging.debug(f"Initial state is: {initial_state}.")
        logging.debug(f"Parent state is: {parent_of_initial}.")
        logging.debug(f"Previous action is: {prev_action}.")
        if initial_state is None:
            logging.debug(
                "No initial state given, retrieving deterministic initial state of MDP."
            )
            if not self._mdp.has_deterministic_initial_state():
                raise Exception("Not an MDP with a deterministic initial state.")

            initial_state = self._mdp.get_deterministic_initial_state()
            initial_tree_level = 0
            parent_of_initial = None
            prev_action = None
            self._init_state(
                initial_state, initial_tree_level, parent_of_initial, prev_action
            )
            # print("init at", (initial_state, initial_tree_level))

        else:
            # print("init at", (initial_state, initial_tree_level))
            # import pprint

            # pprint.pprint(self._node_stats)
            if (initial_state, initial_tree_level) not in self._node_stats:
                raise Exception(
                    f"Invalid initial state/tree level given: {(initial_state, initial_tree_level)}"
                )

            parent_of_initial = self.get_parent_node_for_state(
                query_state=initial_state,
                query_level=initial_tree_level,
                parent_state=parent_of_initial,
                parent_action=prev_action,
            )

            if not parent_of_initial:
                raise Exception(
                    f"Could not find parent of initial state {initial_state} with prev action {prev_action}"
                )

        max_trial_depth = 0
        trials_run = 0

        if trials is None:  # Judge based on time
            logging.debug(f"Running trials until time {t}ms is exceeded.")
            start_time_ns = time.process_time_ns()
            stop_time_ns = start_time_ns + (t * 1000000)

            time_exceeded = False

            # Have we exceeded our allocated time?
            while time.process_time_ns() < stop_time_ns:
                trial_path = self._trial(
                    initial_state,
                    initial_tree_level=initial_tree_level,
                    parent_of_inital=parent_of_initial,
                    prev_action=prev_action,
                )
                trials_run += 1
                max_trial_depth = max(max_trial_depth, len(trial_path))
            logging.debug("Time allocated for running trials exceeded, stopping.")

        else:  # Judge based on number of trials
            logging.debug(f"Running {trials} trials")
            all_trials = []
            all_results = []
            while trials_run != trials:
                # I add this line to reset the lander model world after every trial.
                # self._mdp.lander_model.reset()
                # self._mdp.pendulum_model.reset()
                self._mdp.set_initial_state(initial_state)
                trial_path, result = self._trial(
                    initial_state,
                    initial_tree_level=initial_tree_level,
                    parent_of_inital=parent_of_initial,
                    prev_action=prev_action,
                )
                trials_run += 1
                max_trial_depth = max(max_trial_depth, len(trial_path))
                all_trials.append(trial_path)
                all_results.append(result)
                # print("finish one run")

        logging.debug("Trials run: " + str(trials_run))
        # print("success rate:",sum(all_results)/len(all_results))
        return (
            self.get_policy(
                min_level=initial_tree_level,
                max_level=max_policy_level,
                reset_policy=True,
            ),
            trials_run,
            max_trial_depth,
            all_trials,
            sum(all_results)/len(all_results)
        )


class UCTPW(UCT):
    """Class for UCT MCTS with Progressive Widening.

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
        )
        self._C = C
        self._B = B
        self._beta = beta
        self._alpha = alpha

    def _select_action_then_sample_successor(
        self, parent_node, last_action, current_state, current_level
    ):
        """
        Given a state, sample a successor state and reward.
        """
        action = self._select_action(
            parent_node, last_action, current_state, current_level
        )

        # Use PW formula to decide what to do next
        # s,

        parent_pair = (parent_node, last_action)
        current_node = self._node_stats[(current_state, current_level)][parent_pair]

        # print('action', action)
        if current_node.is_fully_explored():
            # print(current_node._action_visits)
            action_visits = current_node.num_state_action_visits(action)
            # progressive widening value
            # k = ceil(self._C * (action_visits**self._beta))
            k = self._C * (action_visits**self._beta)

            # number of states produced by s, a
            num_children = 0
            # TODO efficiency...
            child_actions = []
            for child_state, child_action in current_node.get_children():
                if child_action == action:
                    num_children += 1
                    child_actions.append(child_state)

            if self._debug:
                print(
                    "level:",
                    current_level,
                    "action visits:",
                    action_visits,
                    "num children:",
                    num_children,
                    "k=C*visits^beta:",
                    k,
                    "child allowed:",
                    k > num_children,
                )

            # if PW allows more children
            if k > num_children:
                # print("new child allowed")
                succ_state, reward = self._sample_successor(current_state, action)
            else:
                # print("no new child")
                # succ_state = self._python_rng.choice(child_actions)
                succ_state = self._rng.choice(child_actions)
                reward = self._reward_fn(current_state, action, succ_state)
        else:
            # print("still exploring")
            succ_state, reward = self._sample_successor(current_state, action)

        return action, succ_state, reward

    def _widen_action_space(
        self, parent_node, last_action, current_state, current_level
    ) -> str:
        """Called when progressive widening determines a new action is needed at the current state.

        Args:
            parent_node (_type_): _description_
            last_action (_type_): _description_
            current_state (_type_): _description_
            current_level (_type_): _description_

        Returns:
            str: The action name
        """
        return self._mdp.widen_action_space(current_state)

    def _select_action(self, parent_node, last_action, current_state, current_level):
        """
        Select action using progressive widening
        """

        # get relevant stats for the node stats
        parent_pair = (parent_node, last_action)
        node_stats = self._node_stats[(current_state, current_level)][parent_pair]
        actions = node_stats.get_enabled_actions()
        num_actions = len(actions)
        num_state_visits = node_stats.num_state_visits()
        # print('level', current_level, 'actions', num_actions, 'visits', num_state_visits)
        # k = ceil(self._B * (num_state_visits**self._alpha))
        k = self._B * (num_state_visits**self._alpha)

        if self._debug:
            print(
                "level:",
                current_level,
                "num_state_visits:",
                num_state_visits,
                "|A|",
                num_actions,
                "k=B*num_state_visits^alpga:",
                k,
                "whether to add action (if num actions < k):",
                num_actions <= k,
            )

        # print(num_actions, k, num_actions <= k)

        if num_actions <= k:
            new_action = self._widen_action_space(
                parent_node, last_action, current_state, current_level
            )

            # be robust to the underlying implementation generating duplicate actions
            if new_action is not None:
                # this can happen if the implementation of the above method doesn't check duplicates
                if new_action in node_stats._enabled_actions:
                    if self._debug:
                        print(f"WARNING: duplicate action generated: {new_action}")
                else:
                    # print('new_action', new_action, 'at level', current_level)
                    node_stats._enabled_actions.append(new_action)
                    # initialise bookkeeping
                    node_stats._action_visits[new_action] = 0
                    node_stats._Q_vals[new_action] = 0.0
                    # I add this line to update the action values
                    node_stats._action_values[new_action] = []
                    # force new action to be tried
                    node_stats._fully_explored = False

        return super()._select_action(
            parent_node, last_action, current_state, current_level
        )


class SemiMDPUCTPW(UCTPW):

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
        time_factor: str = "time",
    ):

        super().__init__(
            objective,
            goal_prop,
            dead_end_prop,
            mdp,
            uct_weight=uct_weight,
            uct_max_trial_length=uct_max_trial_length,
            black_box_sampler=black_box_sampler,
            black_box_trial_reset=black_box_trial_reset,
            debug=debug,
            rng=rng,
            rollout_steps=rollout_steps,
            B=B,
            C=C,
            beta=beta,
            alpha=alpha,
        )
        self.time_factor = time_factor

    def _sample_successor_from_mdp(
        self, state: State, action: str
    ) -> typing.Tuple[State, float]:
        applicable_transition: DurativeProbTransition = None
        for transition in self._mdp._transitions:
            if (
                transition.pre_cond.check_cond_sat(None, state)
                and transition.action_name == action
            ):
                applicable_transition = transition
                break

        # We now have the transition for the state action pair, need to sample its outcomes and then sample a duration
        sampled_value = np.random.rand()
        prob_sum = 0
        sampled_post_cond = None
        for post_cond, prob in applicable_transition.prob_post_conds.items():
            prob_sum += prob
            if sampled_value <= prob_sum:
                sampled_post_cond = post_cond
                break

        # Now, apply the post condition to the state we received
        succ: State = state.apply_post_cond(sampled_post_cond)
        # Additionally, must sample a duration from the transition's duration distribution and update the state
        action_duration = applicable_transition.duration_distribution.sample()
        logging.debug(
            f"sampled action duration from {applicable_transition.duration_distribution}: {action_duration}"
        )
        if isinstance(self._mdp._state_factors[self.time_factor], FloatStateFactor):
            condition_type = FloatCumulativeCondition
        else:
            condition_type = CumulativeCondition

        time_post_cond = condition_type(
            self._mdp._state_factors[self.time_factor], action_duration
        )
        timed_succ = succ.apply_post_cond(time_post_cond)

        logging.debug(f"Original successor: {succ}")
        logging.debug(f"Timed successor: {timed_succ}")

        reward = self._objective.reward(state, action, timed_succ)

        return timed_succ, reward
