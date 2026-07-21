from typing import Any, SupportsFloat
from rapport_models.markov.state_factor import FloatStateFactor
from rapport_models.markov.state import State
from rapport_models.markov.mdp import MDP
from rapport_models.markov.condition import (
    Proposition,
    LessThanEqualCondition,
    GreaterThanEqualCondition,
    ConjunctionCondition,
    DisjunctionCondition,
)
from math import cos, sin
import numpy as np

from rapport_maths.random import np_random


class NoisyTeleporter:
    """Object for generating noisy vector moves (teleportations) in 2d."""

    def __init__(
        self,
        rng: np.random.Generator = np_random()[0],
        noisy: bool = True,
        action_mag_std: float = 0.5,
        action_bearing_std: float = 0.05,
        wind_mag: float = 0,
        wind_bearing: float = 0,
    ) -> None:
        """Construct the teleporter.

        Args:
            rng (np.random.Generator, optional): Source of randomness. Defaults to random seed..
            noisy (bool, optional): If true, apply motion noise. Defaults to True.
            action_mag_std (float, optional): Standard deviation of noise added to distance of teleportation. Defaults to 0.5.
            action_bearing_std (float, optional): Standard deviation of noise added to bearing of teleporttation . Defaults to 0.05.
            wind_mag (float, optional): Magnitude of "wind" vector applied to perturb teleportation. Defaults to 0.
            wind_bearing (float, optional): Bearing of "wind" vector applied to perturb teleportation. Defaults to 0.
        """
        super().__init__()
        self.action_mag_std = action_mag_std
        self.action_bearing_std = action_bearing_std
        self.noisy = noisy
        self.rng = rng
        self.wind_delta = np.array(
            [wind_mag * cos(wind_bearing), wind_mag * sin(wind_bearing)]
        )

    def _sample_action_delta(self, action: np.ndarray) -> np.ndarray:

        magnitude = action[0]
        direction = action[1]

        if self.noisy:
            direction += self.rng.normal(loc=0, scale=self.action_mag_std)
            magnitude += self.rng.normal(loc=0, scale=self.action_bearing_std)

        dx = magnitude * cos(direction)
        dy = magnitude * sin(direction)
        return np.array([dx, dy])

    def apply_action_from_location(
        self, location: np.array, action: np.ndarray
    ) -> np.array:
        """Given an action (magnitude, direction) sample a teleportation destination.

        Args:
            location (np.array): An array of the form (x, y)
            action (np.ndarray): An array of the form (magnitude, direction)

        Returns:
            np.array: New location of the form (x, y)
        """
        delta = self._sample_action_delta(action=action)

        loc_x = location[0]
        loc_y = location[1]
        delta_x = delta[0]
        delta_y = delta[1]
        # apply corridor current. narrow 0.5     wide 2
        if -0.5 < loc_x+delta_x and loc_x+delta_x < 0.5:
            return np.array([loc_x + delta_x, loc_y + delta_y + abs(loc_x + delta_x) / 2])
        else:
            return np.array([loc_x + delta_x, loc_y + delta_y - abs(loc_x + delta_x) / 8])
        
        return location + delta


class NoisyTeleporterMDP:
    """An example of a continuous state-action MDP.

    This offers all the methods needed to integrate with the sampling-based implementation
    of UCT with DPW and BOMCP.
    """

    state_action_mapping: dict[State, dict[str, np.ndarray]]

    def __init__(
        self,
        start_x: float = 0,
        start_y: float = 0,
        goal_x: float = 100,
        goal_y: float = 100,
        goal_radius: float = 5,
        min_action_dist_m: float = 1,
        max_action_dist_m: float = 10,
        boundary_radius: float = 1000,
        noisy: bool = True,
        action_mag_std: float = 0.5,
        action_bearing_std: float = 0.1,
        wind_mag: float = 0,
        wind_bearing: float = 0,
        seed: int = None,
        minimum_actions_per_state: int = 0,
    ) -> None:
        """Construct the MDP.

        Args:
            start_x (float, optional): X coord for initial state. Defaults to 0.
            start_y (float, optional): Y coord for initial state. Defaults to 0.
            goal_x (float, optional): X coord for the goal state. Defaults to 100.
            goal_y (float, optional): Y coord for the goal state. Defaults to 100.
            goal_radius (float, optional): How close to the goal is success. Defaults to 5.
            min_action_dist_m (float, optional): Minimum action distance. Defaults to 1.
            max_action_dist_m (float, optional): Maximum action distance. Defaults to 10.
            boundary_radius (float, optional): Maximum distance from the initial state that the state can go. Defaults to 1000.
            noisy (bool, optional): If true, apply motion noise. Defaults to True.
            action_mag_std (float, optional): Standard deviation of noise added to distance of teleportation. Defaults to 0.5.
            action_bearing_std (float, optional): Standard deviation of noise added to bearing of teleporttation . Defaults to 0.05.
            wind_mag (float, optional): Magnitude of "wind" vector applied to perturb teleportation. Defaults to 0.
            wind_bearing (float, optional): Bearing of "wind" vector applied to perturb teleportation. Defaults to 0.
            seed (int, optional): Seed to control the randomness. Defaults to None.
            minimum_actions_per_state (int, optional): How many actions should be created in a state when it's first created. Defaults to 0.

        """

        self.rng, _ = np_random(seed=seed)

        self.teleporter = NoisyTeleporter(
            # I add this rng line to make the env reproducible.
            rng=self.rng,
            noisy=noisy,
            action_mag_std=action_mag_std,
            action_bearing_std=action_bearing_std,
            wind_mag=wind_mag,
            wind_bearing=wind_bearing,
        )

        # state factors, not really used
        self.x_sf = FloatStateFactor("x", -np.inf, np.inf)
        self.y_sf = FloatStateFactor("y", -np.inf, np.inf)

        # this attribute is needed by the UCT interface
        self._state_factors = [self.x_sf, self.y_sf]

        self.init_state = State({"x": start_x, "y": start_y})

        # goals is a box around the goal point
        self.goal_location = np.array((goal_x, goal_y))
        goal_condition = ConjunctionCondition(
            LessThanEqualCondition(self.x_sf, goal_x + goal_radius),
            GreaterThanEqualCondition(self.x_sf, goal_x - goal_radius),
            LessThanEqualCondition(self.y_sf, goal_y + goal_radius),
            GreaterThanEqualCondition(self.y_sf, goal_y - goal_radius),
        )
        self.goal_proposition = Proposition("goal", goal_condition)

        # out of bounds region
        dead_condition = DisjunctionCondition(
            LessThanEqualCondition(self.x_sf, start_x - boundary_radius),
            GreaterThanEqualCondition(self.x_sf, start_x + boundary_radius),
            LessThanEqualCondition(self.y_sf, start_y - boundary_radius),
            GreaterThanEqualCondition(self.y_sf, start_y + boundary_radius),
        )
        self.deadend_proposition = Proposition("dead", dead_condition)

        self.min_action_dist_m = min_action_dist_m
        self.max_action_dist_m = max_action_dist_m

        # storage
        self.state_action_mapping = {}

        # ensure one action is available from the initial state
        self.minimum_actions_per_state = minimum_actions_per_state
        for _ in range(self.minimum_actions_per_state):
            self.widen_action_space(self.init_state)

    def to_state(self, location: np.ndarray) -> State:
        """Convert an (x,y) array to a rapport State.

        Args:
            location (np.ndarray): (x,y) array

        Returns:
            State: rapport state
        """
        return State({"x": location[0], "y": location[1]})

    def to_location(self, state: State) -> np.ndarray:
        """Extract an (x,y) array from a rapport state.

        Args:
            state (State): rapport State.

        Returns:
            np.ndarray: (x, y) array
        """
        return np.array([state["x"], state["y"]])

    def _sample_action_vector(self) -> np.ndarray:
        """Sample an action vector from the action space.

        Returns:
            np.ndarray: (magnitude, direction) action
        """
        magnitude = self.rng.uniform(
            low=self.min_action_dist_m, high=self.max_action_dist_m
        )
        direction = self.rng.uniform(low=0, high=np.pi)
        return np.array((magnitude, direction))

    def sample_action(self, state: State) -> str:
        """Sample an action from the enabled actions.

        Args:
            state (State): The state to sample the action from.

        Returns:
            str: An action name.
        """
        return self.rng.choice(self.enabled_actions(state))

    def extend_action_space_from_vector(self, state: State, vector: np.ndarray) -> str:
        """Extend the action space of the MDP from the given state, using given vector representation of the action.

        Args:
            state (State): State to extend for
            vector (np.ndarray): (magnitude, direction) action vector

        Returns:
            str: The name of the new action
        """
        action = f"teleport_{vector[0]:.4f}_{vector[1]:.4f}"
        actions = self.state_action_mapping.get(state, {})
        actions[action] = vector
        # TODO: check if update is needed
        self.state_action_mapping[state] = actions

        # print("finish extend_action_space_from_vector")
        return action

    def widen_action_space(self, state: State) -> str:
        """Extend the action space of the MDP from the given state by sampling a new action.

        Args:
            state (State): State to extend for

        Returns:
            str: The name of the new action
        """
        vector = self._sample_action_vector()
        return self.extend_action_space_from_vector(state=state, vector=vector)

    def to_action_vector(self, state: State, action: str) -> np.ndarray:
        """Get the action vector for the given action name string.

        Args:
            state (State): State
            action (str): Action name string

        Returns:
            np.ndarray: (magnitude, direction) action vector for the given action name
        """
        actions = self.state_action_mapping[state]
        return actions[action]

    def has_deterministic_initial_state(self) -> bool:
        """If the MDP has an initial state.

        Returns:
            bool: Always returns True
        """
        return True

    def get_deterministic_initial_state(self) -> State:
        """Get the initial state

        Returns:
            State: The initial state of the MDP
        """
        return self.init_state

    def enabled_actions(self, state: State) -> list[str]:
        """Get the actions enabled for this state.

        Args:
            state (State): Input state

        Returns:
            list[str]: List of enabled action names.
        """
        actions = self.state_action_mapping.get(state, {})
        return list(actions.keys())

    def get_goal_proposition(self) -> Proposition:
        """Get a proposition representing the goal.

        Returns:
            Proposition: Goal proposition
        """
        return self.goal_proposition

    def get_deadend_proposition(self) -> Proposition:
        """Get a proposition representing reaching a deadend.

        Returns:
            Proposition: Deadend proposition
        """
        return self.deadend_proposition

    def get_reward(self, state: State, action: str, succ_state: State) -> float:
        """Get a reward which is the euclidean distance of the successor state to the goal state.

        Args:
            state (State): PRevious state (ignored)
            action (str): action  (ignored)
            succ_state (State):  Successor state

        Returns:
            float: Reward for reaching successor state.
        """
        s = self.to_location(succ_state)
        return np.linalg.norm(s - self.goal_location)

    def estimate_reward(self, state: State) -> float:
        """Estimate the state value, which is the euclidean distance of the state to the goal state.

        Args:
            state (State):  State

        Returns:
            float: Value estimate for state.
        """
        s = self.to_location(state)
        return np.linalg.norm(s - self.goal_location)

    def sample_successor(self, state: State, action: str) -> State:
        """Sample a successor state given the input state, action pair.

        Args:
            state (State): Prior state
            action (str): Action to take

        Returns:
            State: Sampled successor state
        """
        s = self.to_location(state)
        a = self.to_action_vector(state, action)
        successor_state = self.to_state(
            self.teleporter.apply_action_from_location(s, a)
        )
        for _ in range(self.minimum_actions_per_state):
            self.widen_action_space(self.init_state)
        return successor_state

    def set_rng(self, rng: np.random.Generator) -> None:
        """Set the random number generator.

        Args:
            rng (np.random.Generator): Random number generator
        """
        self.rng = rng

    def set_initial_state(self, state: State) -> None:
        """Set the initial state.

        Args:
            state (State): New initial state
        """
        self.init_state = state

def create_mdp(
    start_x: float = 0,
    start_y: float = 0,
    goal_x: float = 100,
    goal_y: float = 100,
    goal_radius: float = 5,
    min_action_dist_m: float = 1,
    max_action_dist_m: float = 10,
    boundary_radius: float = 1000,
    noisy: bool = True,
    action_mag_std: float = 0.5,
    action_bearing_std: float = 0.1,
    wind_mag: float = 0,
    wind_bearing: float = 0,
    seed: int = None,
    minimum_actions_per_state: int = 0,
) -> NoisyTeleporterMDP:
    """Create an MDP for the noisy teleportation domain.

    Args:
              start_x (float, optional): X coord for initial state. Defaults to 0.
              start_y (float, optional): Y coord for initial state. Defaults to 0.
              goal_x (float, optional): X coord for the goal state. Defaults to 100.
              goal_y (float, optional): Y coord for the goal state. Defaults to 100.
              goal_radius (float, optional): How close to the goal is success. Defaults to 5.
              min_action_dist_m (float, optional): Minimum action distance. Defaults to 1.
              max_action_dist_m (float, optional): Maximum action distance. Defaults to 10.
              boundary_radius (float, optional): Maximum distance from the initial state that the state can go. Defaults to 1000.
              noisy (bool, optional): If true, apply motion noise. Defaults to True.
              action_mag_std (float, optional): Standard deviation of noise added to distance of teleportation. Defaults to 0.5.
              action_bearing_std (float, optional): Standard deviation of noise added to bearing of teleporttation . Defaults to 0.05.
              wind_mag (float, optional): Magnitude of "wind" vector applied to perturb teleportation. Defaults to 0.
              wind_bearing (float, optional): Bearing of "wind" vector applied to perturb teleportation. Defaults to 0.
              seed (int, optional): Seed to control the randomness. Defaults to None.
              minimum_actions_per_state (int, optional): How many actions should be created in a state when it's first created. Defaults to 0.


      Returns:
          NoisyTeleporterMDP: The MDP
    """
    return NoisyTeleporterMDP(
        start_x=start_x,
        start_y=start_y,
        goal_x=goal_x,
        goal_y=goal_y,
        goal_radius=goal_radius,
        min_action_dist_m=min_action_dist_m,
        max_action_dist_m=max_action_dist_m,
        boundary_radius=boundary_radius,
        noisy=noisy,
        action_mag_std=action_mag_std,
        action_bearing_std=action_bearing_std,
        wind_mag=wind_mag,
        wind_bearing=wind_bearing,
        seed=seed,
        minimum_actions_per_state=minimum_actions_per_state,
    )
