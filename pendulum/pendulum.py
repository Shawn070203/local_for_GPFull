__credits__ = ["Carlos Luis"]

from os import path

import numpy as np
from rapport_maths.random import np_random

import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.classic_control import utils
from gymnasium.error import DependencyNotInstalled

from rapport_models.markov.state import State
from rapport_models.markov.state_factor import BoolStateFactor, FloatStateFactor
from rapport_models.markov.condition import (
    Proposition,
    LessThanEqualCondition,
    EqualityCondition,
    GreaterThanEqualCondition,
    ConjunctionCondition,
    DisjunctionCondition,
)


DEFAULT_X = np.pi
DEFAULT_Y = 1.0

def angle_normalize(x):
    return ((x + np.pi) % (2 * np.pi)) - np.pi

class Pendulum_model(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }

    def __init__(self, render_mode: str | None = None, g=10.0, seed= None,):
        self.max_speed = 8
        self.max_torque = 2.0
        self.dt = 0.05
        self.g = g
        self.m = 1.0
        self.l = 1.0

        self.render_mode = render_mode

        self.screen_dim = 500
        self.screen = None
        self.clock = None
        self.isopen = True

        high = np.array([1.0, 1.0, self.max_speed], dtype=np.float32)
        # This will throw a warning in tests/envs/test_envs in utils/env_checker.py as the space is not symmetric
        #   or normalised as max_torque == 2 by default. Ignoring the issue here as the default settings are too old
        #   to update to follow the gymnasium api
        self.action_space = spaces.Box(
            low=-self.max_torque, high=self.max_torque, shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)
        self.reset(seed=seed)

    def step(self, u):
        th, thdot = self.state  # th := theta

        g = self.g
        m = self.m
        l = self.l
        dt = self.dt

        u = np.clip(u, -self.max_torque, self.max_torque)[0]
        self.last_u = u  # for rendering
        costs = angle_normalize(th) ** 2 + 0.1 * thdot**2 + 0.001 * (u**2)

        newthdot = thdot + (3 * g / (2 * l) * np.sin(th) + 3.0 / (m * l**2) * u) * dt
        newthdot = np.clip(newthdot, -self.max_speed, self.max_speed)
        newth = th + newthdot * dt

        self.state = np.array([newth, newthdot])

        if self.render_mode == "human":
            self.render()
        # truncation=False as the time limit is handled by the `TimeLimit` wrapper added during `make`
        return self._get_obs(), -costs, False, False, {}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options is None:
            high = np.array([DEFAULT_X, DEFAULT_Y])
        else:
            # Note that if you use custom reset bounds, it may lead to out-of-bound
            # state/observations.
            x = options.get("x_init") if "x_init" in options else DEFAULT_X
            y = options.get("y_init") if "y_init" in options else DEFAULT_Y
            x = utils.verify_number_and_cast(x)
            y = utils.verify_number_and_cast(y)
            high = np.array([x, y])
        low = -high  # We enforce symmetric limits.
        # self.state = self.np_random.uniform(low=low, high=high)
        self.state = [3.14, 0.0]
        self.last_u = None

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), {}

    def _get_obs(self):
        theta, thetadot = self.state
        return np.array([np.cos(theta), np.sin(theta), thetadot], dtype=np.float32)

    def render(self):
        if self.render_mode is None:
            assert self.spec is not None
            gym.logger.warn(
                "You are calling render method without specifying any render mode. "
                "You can specify the render_mode at initialization, "
                f'e.g. gym.make("{self.spec.id}", render_mode="rgb_array")'
            )
            return

        try:
            import pygame
            from pygame import gfxdraw
        except ImportError as e:
            raise DependencyNotInstalled(
                'pygame is not installed, run `pip install "gymnasium[classic_control]"`'
            ) from e

        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode(
                    (self.screen_dim, self.screen_dim)
                )
            else:  # mode in "rgb_array"
                self.screen = pygame.Surface((self.screen_dim, self.screen_dim))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        self.surf = pygame.Surface((self.screen_dim, self.screen_dim))
        self.surf.fill((255, 255, 255))

        bound = 2.2
        scale = self.screen_dim / (bound * 2)
        offset = self.screen_dim // 2

        rod_length = 1 * scale
        rod_width = 0.2 * scale
        l, r, t, b = 0, rod_length, rod_width / 2, -rod_width / 2
        coords = [(l, b), (l, t), (r, t), (r, b)]
        transformed_coords = []
        for c in coords:
            c = pygame.math.Vector2(c).rotate_rad(self.state[0] + np.pi / 2)
            c = (c[0] + offset, c[1] + offset)
            transformed_coords.append(c)
        gfxdraw.aapolygon(self.surf, transformed_coords, (204, 77, 77))
        gfxdraw.filled_polygon(self.surf, transformed_coords, (204, 77, 77))

        gfxdraw.aacircle(self.surf, offset, offset, int(rod_width / 2), (204, 77, 77))
        gfxdraw.filled_circle(
            self.surf, offset, offset, int(rod_width / 2), (204, 77, 77)
        )

        rod_end = (rod_length, 0)
        rod_end = pygame.math.Vector2(rod_end).rotate_rad(self.state[0] + np.pi / 2)
        rod_end = (int(rod_end[0] + offset), int(rod_end[1] + offset))
        gfxdraw.aacircle(
            self.surf, rod_end[0], rod_end[1], int(rod_width / 2), (204, 77, 77)
        )
        gfxdraw.filled_circle(
            self.surf, rod_end[0], rod_end[1], int(rod_width / 2), (204, 77, 77)
        )

        fname = path.join(path.dirname(__file__), "assets/clockwise.png")
        img = pygame.image.load(fname)
        if self.last_u is not None:
            scale_img = pygame.transform.smoothscale(
                img,
                (
                    float(scale * np.abs(self.last_u) / 2),
                    float(scale * np.abs(self.last_u) / 2),
                ),
            )
            is_flip = bool(self.last_u > 0)
            scale_img = pygame.transform.flip(scale_img, is_flip, True)
            self.surf.blit(
                scale_img,
                (
                    offset - scale_img.get_rect().centerx,
                    offset - scale_img.get_rect().centery,
                ),
            )

        # drawing axle
        gfxdraw.aacircle(self.surf, offset, offset, int(0.05 * scale), (0, 0, 0))
        gfxdraw.filled_circle(self.surf, offset, offset, int(0.05 * scale), (0, 0, 0))

        self.surf = pygame.transform.flip(self.surf, False, True)
        self.screen.blit(self.surf, (0, 0))
        if self.render_mode == "human":
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            pygame.display.flip()

        else:  # mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )

    def close(self):
        if self.screen is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self.isopen = False




class PendulumMDP():
    state_action_mapping: dict[State, dict[str, np.ndarray]]
    def __init__(self, seed) -> None:
        """Construct the MDP.

        Args:

        """

        self.rng, _ = np_random(seed=seed)
        self.minimum_actions_per_state = 0
        self.pendulum_model = Pendulum_model(render_mode = None, seed=seed)

        # state factors, not really used
        self.th_sf = FloatStateFactor("th", -np.pi, np.pi)
        self.thdot_sf = FloatStateFactor("thdot", -1, 1)
        self.game_over_sf = BoolStateFactor("game_over")

        self._state_factors = [self.th_sf, self.thdot_sf]
        self.init_state = self.to_state(self.pendulum_model)
        # goals and deadends
        goal_condition_com1 = ConjunctionCondition(
            GreaterThanEqualCondition(self.th_sf, -0.01),
            LessThanEqualCondition(self.th_sf, 0.01),
            GreaterThanEqualCondition(self.thdot_sf, -0.2),
            LessThanEqualCondition(self.thdot_sf, 0.2),
        )
        goal_condition_com2 = ConjunctionCondition(
            GreaterThanEqualCondition(self.th_sf, 2*np.pi-0.01),
            LessThanEqualCondition(self.th_sf, 2*np.pi+0.01),
            GreaterThanEqualCondition(self.thdot_sf, -0.2),
            LessThanEqualCondition(self.thdot_sf, 0.2),
        )
        goal_condition_com3 = ConjunctionCondition(
            GreaterThanEqualCondition(self.th_sf, -2*np.pi-0.01),
            LessThanEqualCondition(self.th_sf, -2*np.pi+0.01),
            GreaterThanEqualCondition(self.thdot_sf, -0.2),
            LessThanEqualCondition(self.thdot_sf, 0.2),
        )
        goal_condition = DisjunctionCondition(
            goal_condition_com1,
            goal_condition_com2,
            goal_condition_com3,
        )
        self.goal_proposition = Proposition("goal", goal_condition)

        # a impossible deadend condition, just for the sake of having one
        dead_condition = DisjunctionCondition(
            LessThanEqualCondition(self.th_sf, -2*np.pi),
        )
        self.deadend_proposition = Proposition("dead", dead_condition)

        # storage
        self.state_action_mapping = {}

        # ensure one action is available from the initial state
        for _ in range(self.minimum_actions_per_state):
            self.widen_action_space(self.init_state)

    def to_state(self, pendulum_model) -> State:
        """Convert an state list for gymnasium to a rapport State.

        Args:
            lander_model: a phisical model of the lander

        Returns:
            State: rapport state
        """
        th = pendulum_model.state[0]
        thdot = pendulum_model.state[1]

        return State(
            {
            "th": th,
            "thdot": thdot
            }
        )

    def to_location(self, state: State) -> np.ndarray:
        """Extract state information from a rapport state.

        Args:
            state (State): rapport State.

        Returns:
            np.ndarray: gymnasium state array
        """
        return np.array([state["th"], state["thdot"]], dtype=np.float32)

    def _sample_action_vector(self):
        """Sample an action vector from the action space.

        Returns:
            float: action
        """
        force = self.rng.uniform(low=-2, high=2)
        force = np.clip(force, -self.pendulum_model.max_torque, self.pendulum_model.max_torque)
        return force

    def sample_action(self, state: State) -> str:
        """Sample an action from the enabled actions.

        Args:
            state (State): The state to sample the action from.

        Returns:
            str: An action name.
        """
        return self.rng.choice(self.enabled_actions(state))

    def extend_action_space_from_vector(self, state: State, vector) -> str:
        """Extend the action space of the MDP from the given state, using given vector representation of the action.

        Args:
            state (State): State to extend for
            vector (np.ndarray): (magnitude, direction) action vector

        Returns:
            str: The name of the new action
        """
        action = f"teleport_{vector:.4f}"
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

    def to_action_vector(self, state: State, action: str):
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
        """Get a reward which is the difference of the shapings between current state and successor state.

        Args:
            state (State): Previous state 
            action (str): action
            succ_state (State):  Successor state

        Returns:
            float: Reward for reaching successor state.
        """
        action = self.to_action_vector(state, action)
        # reward = 17.0
        reward = 0.0
        costs = angle_normalize(succ_state["th"]) ** 2 + 0.1 * succ_state["thdot"]**2 + 0.001 * (action**2)
        # costs = angle_normalize(succ_state["th"]) ** 2 + 0.1 * succ_state["thdot"]**2 + 0.15 * (action**2)
        # costs = angle_normalize(succ_state["th"]) ** 2 + 0.1 * succ_state["thdot"]**2
        reward -= costs
        # print(f"state: {succ_state['x']}, velocity: {succ_state['velocity']}, reward: {reward}, action: {action}")
        return reward

    def estimate_reward(self, state: State) -> float:
        """Estimate the state value, which is the shaping value.

        Args:
            state (State):  State

        Returns:
            float: Value estimate for state.
        """
        # In this env, the state value is always 0.
        return 0

    def sample_successor(self, state: State, action: str) -> State:
        """Sample a successor state given the input state, action pair.

        Args:
            state (State): Prior state
            action (str): Action to take

        Returns:
            State: Sampled successor state
        """
        g = self.pendulum_model.g
        m = self.pendulum_model.m
        l = self.pendulum_model.l
        dt = self.pendulum_model.dt

        action = self.to_action_vector(state, action)
        th = state["th"]
        thdot = state["thdot"]

        # newthdot = thdot + (3 * g / (2 * l) * np.sin(th) + 3.0 / (m * l**2) * action) * dt  
        newthdot = thdot + (3 * g / (2 * l) * np.sin(th) + 3.0 / (m * l**2) * action*0.30) * dt
        newthdot = np.clip(newthdot, -self.pendulum_model.max_speed, self.pendulum_model.max_speed)
        newth = th + newthdot * dt

        self.pendulum_model.state = np.array([newth, newthdot], dtype=np.float32)


        successor_state = self.to_state(
            self.pendulum_model
        )
        for _ in range(self.minimum_actions_per_state):
            self.widen_action_space(successor_state)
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
        th = state["th"]
        thdot = state["thdot"]

        self.pendulum_model.state[0] = th
        self.pendulum_model.state[1] = thdot
        self.init_state = state


def create_mdp(seed=23):
    return PendulumMDP(
        seed=seed,
    )