import math

import numpy as np
from rapport_maths.random import np_random

import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.classic_control import utils
from gymnasium.error import DependencyNotInstalled

from rapport_models.markov.state_factor import BoolStateFactor, FloatStateFactor
from rapport_models.markov.state import State
from rapport_models.markov.condition import (
    Proposition,
    LessThanEqualCondition,
    GreaterThanEqualCondition,
    ConjunctionCondition,
    DisjunctionCondition,
)

class MountainCar_model(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }

    def __init__(self, render_mode: str | None = None, goal_velocity=0, seed=None,):
        self.min_action = -1.0
        self.max_action = 1.0
        self.min_position = -1.2
        self.max_position = 0.6
        self.max_speed = 0.07
        self.goal_position = (
            0.5  # was 0.5 in gymnasium, 0.45 in Arnaud de Broissia's version
        )
        self.goal_velocity = goal_velocity
        self.power = 0.0015

        self.low_state = np.array(
            [self.min_position, -self.max_speed], dtype=np.float32
        )
        self.high_state = np.array(
            [self.max_position, self.max_speed], dtype=np.float32
        )

        self.render_mode = render_mode

        self.screen_width = 600
        self.screen_height = 400
        self.screen = None
        self.clock = None
        self.isopen = True

        self.action_space = spaces.Box(
            low=self.min_action, high=self.max_action, shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=self.low_state, high=self.high_state, dtype=np.float32
        )
        self.reset(seed=seed)

    def step(self, action: np.ndarray):
        position = self.state[0]
        velocity = self.state[1]
        force = min(max(action[0], self.min_action), self.max_action)

        velocity += force * self.power - 0.0025 * math.cos(3 * position)
        if velocity > self.max_speed:
            velocity = self.max_speed
        if velocity < -self.max_speed:
            velocity = -self.max_speed
        position += velocity
        if position > self.max_position:
            position = self.max_position
        if position < self.min_position:
            position = self.min_position
        if position == self.min_position and velocity < 0:
            velocity = 0

        # Convert a possible numpy bool to a Python bool.
        terminated = bool(
            position >= self.goal_position and velocity >= self.goal_velocity
        )

        reward = 0
        if terminated:
            reward = 100.0
        reward -= math.pow(action[0], 2) * 0.1

        self.state = np.array([position, velocity], dtype=np.float32)

        if self.render_mode == "human":
            self.render()
        # truncation=False as the time limit is handled by the `TimeLimit` wrapper added during `make`
        return self.state, reward, terminated, False, {}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # Note that if you use custom reset bounds, it may lead to out-of-bound
        # state/observations.
        low, high = utils.maybe_parse_reset_bounds(options, -0.6, -0.4)
        # self.state = np.array([self.np_random.uniform(low=low, high=high), 0.0])
        self.state = np.array([-0.5, 0])

        if self.render_mode == "human":
            self.render()
        return np.array(self.state, dtype=np.float32), {}

    def _height(self, xs):
        return np.sin(3 * xs) * 0.45 + 0.55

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
                    (self.screen_width, self.screen_height)
                )
            else:  # mode == "rgb_array":
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        world_width = self.max_position - self.min_position
        scale = self.screen_width / world_width
        carwidth = 40
        carheight = 20

        self.surf = pygame.Surface((self.screen_width, self.screen_height))
        self.surf.fill((255, 255, 255))

        pos = self.state[0]

        xs = np.linspace(self.min_position, self.max_position, 100)
        ys = self._height(xs)
        xys = list(zip((xs - self.min_position) * scale, ys * scale))

        pygame.draw.aalines(self.surf, points=xys, closed=False, color=(0, 0, 0))

        clearance = 10

        l, r, t, b = -carwidth / 2, carwidth / 2, carheight, 0
        coords = []
        for c in [(l, b), (l, t), (r, t), (r, b)]:
            c = pygame.math.Vector2(c).rotate_rad(math.cos(3 * pos))
            coords.append(
                (
                    c[0] + (pos - self.min_position) * scale,
                    c[1] + clearance + self._height(pos) * scale,
                )
            )

        gfxdraw.aapolygon(self.surf, coords, (0, 0, 0))
        gfxdraw.filled_polygon(self.surf, coords, (0, 0, 0))

        for c in [(carwidth / 4, 0), (-carwidth / 4, 0)]:
            c = pygame.math.Vector2(c).rotate_rad(math.cos(3 * pos))
            wheel = (
                int(c[0] + (pos - self.min_position) * scale),
                int(c[1] + clearance + self._height(pos) * scale),
            )

            gfxdraw.aacircle(
                self.surf, wheel[0], wheel[1], int(carheight / 2.5), (128, 128, 128)
            )
            gfxdraw.filled_circle(
                self.surf, wheel[0], wheel[1], int(carheight / 2.5), (128, 128, 128)
            )

        flagx = int((self.goal_position - self.min_position) * scale)
        flagy1 = int(self._height(self.goal_position) * scale)
        flagy2 = flagy1 + 50
        gfxdraw.vline(self.surf, flagx, flagy1, flagy2, (0, 0, 0))

        gfxdraw.aapolygon(
            self.surf,
            [(flagx, flagy2), (flagx, flagy2 - 10), (flagx + 25, flagy2 - 5)],
            (204, 204, 0),
        )
        gfxdraw.filled_polygon(
            self.surf,
            [(flagx, flagy2), (flagx, flagy2 - 10), (flagx + 25, flagy2 - 5)],
            (204, 204, 0),
        )

        self.surf = pygame.transform.flip(self.surf, False, True)
        self.screen.blit(self.surf, (0, 0))
        if self.render_mode == "human":
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            pygame.display.flip()

        elif self.render_mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )

    def close(self):
        if self.screen is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self.isopen = False

class MountainCarMDP():
    state_action_mapping: dict[State, dict[str, np.ndarray]]
    def __init__(self, seed) -> None:
        """Construct the MDP.

        Args:

        """

        self.rng, _ = np_random(seed=seed)
        self.minimum_actions_per_state = 0
        self.mountainCar_model = MountainCar_model(render_mode = None, seed=seed)

        # state factors, not really used
        self.x_sf = FloatStateFactor("x", -np.inf, np.inf)
        self.velocity_sf = FloatStateFactor("velocity", -np.inf, np.inf)
        self.game_over_sf = BoolStateFactor("game_over")

        self._state_factors = [self.x_sf, self.velocity_sf]
        self.init_state = self.to_state(self.mountainCar_model)
        # goals and deadends
        # goal_condition = EqualityCondition(self.model_awake_sf, False)
        goal_condition = ConjunctionCondition(
            GreaterThanEqualCondition(self.x_sf, self.mountainCar_model.goal_position),
            GreaterThanEqualCondition(self.velocity_sf, self.mountainCar_model.goal_velocity),
        )
        self.goal_proposition = Proposition("goal", goal_condition)

        dead_condition = DisjunctionCondition(
            LessThanEqualCondition(self.x_sf, -1.0),
        )
        self.deadend_proposition = Proposition("dead", dead_condition)

        # storage
        self.state_action_mapping = {}

        # ensure one action is available from the initial state
        for _ in range(self.minimum_actions_per_state):
            self.widen_action_space(self.init_state)

    # def to_state(self, lander_model: Lander_model) -> State:
    def to_state(self, mountainCar_model) -> State:
        """Convert an state list for gymnasium to a rapport State.

        Args:
            lander_model: a phisical model of the lander

        Returns:
            State: rapport state
        """
        pos = mountainCar_model.state[0]
        vel = mountainCar_model.state[1]

        return State(
            {
            "x": pos,
            "velocity": vel
            }
        )

    def to_location(self, state: State) -> np.ndarray:
        """Extract state information from a rapport state.

        Args:
            state (State): rapport State.

        Returns:
            np.ndarray: gymnasium state array
        """
        return np.array([state["x"], state["velocity"]], dtype=np.float32)

    def _sample_action_vector(self):
        """Sample an action vector from the action space.

        Returns:
            np.ndarray: (main, lateral) action
        """
        force = self.rng.uniform(low=-1, high=1)
        force = min(max(force, self.mountainCar_model.min_action), self.mountainCar_model.max_action)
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

    def heuristic_rollout(self, state: State) -> str:
        vel = state["velocity"]
        force = self.rng.uniform(0.3, 0.8) if vel > 0 else self.rng.uniform(-0.8, -0.3)
        noise = self.rng.normal(loc=0.0, scale=0.1)  # 均值为0的小扰动
        force += noise
        force = np.clip(force, -1.0, 1.0)
        return self.extend_action_space_from_vector(state=state, vector=force)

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
        terminated = bool(
            succ_state["x"] >= self.mountainCar_model.goal_position and succ_state["velocity"] >= self.mountainCar_model.goal_velocity
        )
        reward = 0
        # distance_reward = (1.5-(self.mountainCar_model.goal_position - succ_state["x"]))
        # reward += distance_reward
        if terminated:
            reward = 100.0
        reward -= math.pow(action, 2) * 0.1
        # reward -= math.pow(action, 2) 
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

        action = self.to_action_vector(state, action)
        position = state["x"]
        velocity = state["velocity"]

        velocity += action * self.mountainCar_model.power - 0.0025 * math.cos(3 * position)
        if velocity > self.mountainCar_model.max_speed:
            velocity = self.mountainCar_model.max_speed
        if velocity < -self.mountainCar_model.max_speed:
            velocity = -self.mountainCar_model.max_speed
        position += velocity
        if position > self.mountainCar_model.max_position:
            position = self.mountainCar_model.max_position
        if position < self.mountainCar_model.min_position:
            position = self.mountainCar_model.min_position
        if position == self.mountainCar_model.min_position and velocity < 0:
            velocity = 0

        self.mountainCar_model.state = np.array([position, velocity], dtype=np.float32)


        successor_state = self.to_state(
            self.mountainCar_model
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
        pos = state["x"]
        velocity = state["velocity"]

        self.mountainCar_model.state[0] = pos
        self.mountainCar_model.state[1] = velocity
        self.init_state = state


def create_mdp(seed=23):
    return MountainCarMDP(
        seed=seed,
    )