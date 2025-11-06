from para_conti_algorithms.lunar_lander.gym_domain import *

from rapport_models.markov.state_factor import BoolStateFactor, FloatStateFactor
from rapport_models.markov.state import State
from rapport_models.markov.condition import (
    Proposition,
    LessThanEqualCondition,
    GreaterThanEqualCondition,
    ConjunctionCondition,
    DisjunctionCondition,
    EqualityCondition,
)
from rapport_maths.random import np_random

from math import cos, sin
import numpy as np



FPS = 50
SCALE = 30.0  # affects how fast-paced the game is, forces should be adjusted as well

MAIN_ENGINE_POWER = 13.0
SIDE_ENGINE_POWER = 0.6

INITIAL_RANDOM = 1000.0  # Set 1500 to make game harder

LANDER_POLY = [(-14, +17), (-17, 0), (-17, -10), (+17, -10), (+17, 0), (+14, +17)]
LEG_AWAY = 20
LEG_DOWN = 18
LEG_W, LEG_H = 2, 8
LEG_SPRING_TORQUE = 40

SIDE_ENGINE_HEIGHT = 14
SIDE_ENGINE_AWAY = 12
MAIN_ENGINE_Y_LOCATION = (
    4  # The Y location of the main engine on the body of the Lander.
)

VIEWPORT_W = 600
VIEWPORT_H = 400

class ContactDetector(contactListener):
    def __init__(self, env):
        contactListener.__init__(self)
        self.env = env

    def BeginContact(self, contact):
        if (
            self.env.lander == contact.fixtureA.body
            or self.env.lander == contact.fixtureB.body
        ):
            self.env.game_over = True
        for i in range(2):
            if self.env.legs[i] in [contact.fixtureA.body, contact.fixtureB.body]:
                self.env.legs[i].ground_contact = True

    def EndContact(self, contact):
        for i in range(2):
            if self.env.legs[i] in [contact.fixtureA.body, contact.fixtureB.body]:
                self.env.legs[i].ground_contact = False

class Lander_model(gym.Env, EzPickle):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": FPS,
    }

    def __init__(
        self,
        render_mode: Optional[str] = "human",
        continuous: bool = False,
        gravity: float = -10.0,
        enable_wind: bool = False,
        wind_power: float = 0.0,
        turbulence_power: float = 0.0,
        seed: Optional[int] = None,
    ):
        EzPickle.__init__(
            self,
            render_mode,
            continuous,
            gravity,
            enable_wind,
            wind_power,
            turbulence_power,
        )

        assert (
            -12.0 < gravity and gravity < 0.0
        ), f"gravity (current value: {gravity}) must be between -12 and 0"
        self.gravity = gravity

        if 0.0 > wind_power or wind_power > 20.0:
            gym.logger.warn(
                f"wind_power value is recommended to be between 0.0 and 20.0, (current value: {wind_power})"
            )
        self.wind_power = wind_power

        if 0.0 > turbulence_power or turbulence_power > 2.0:
            gym.logger.warn(
                f"turbulence_power value is recommended to be between 0.0 and 2.0, (current value: {turbulence_power})"
            )
        self.turbulence_power = turbulence_power

        self.enable_wind = enable_wind

        self.screen: pygame.Surface = None
        self.clock = None
        self.isopen = True
        self.world = Box2D.b2World(gravity=(0, gravity))
        self.moon = None
        self.lander: Optional[Box2D.b2Body] = None
        self.particles = []

        self.prev_reward = None

        self.continuous = continuous

        low = np.array(
            [
                # these are bounds for position
                # realistically the environment should have ended
                # long before we reach more than 50% outside
                -2.5,  # x coordinate
                -2.5,  # y coordinate
                # velocity bounds is 5x rated speed
                -10.0,
                -10.0,
                -2 * math.pi,
                -10.0,
                -0.0,
                -0.0,
            ]
        ).astype(np.float32)
        high = np.array(
            [
                # these are bounds for position
                # realistically the environment should have ended
                # long before we reach more than 50% outside
                2.5,  # x coordinate
                2.5,  # y coordinate
                # velocity bounds is 5x rated speed
                10.0,
                10.0,
                2 * math.pi,
                10.0,
                1.0,
                1.0,
            ]
        ).astype(np.float32)

        # useful range is -1 .. +1, but spikes can be higher
        self.observation_space = spaces.Box(low, high)

        if self.continuous:
            # Action is two floats [main engine, left-right engines].
            # Main engine: -1..0 off, 0..+1 throttle from 50% to 100% power. Engine can't work with less than 50% power.
            # Left-right:  -1.0..-0.5 fire left engine, +0.5..+1.0 fire right engine, -0.5..0.5 off
            self.action_space = spaces.Box(-1, +1, (2,), dtype=np.float32)
        else:
            # Nop, fire left engine, main engine, right engine
            self.action_space = spaces.Discrete(4)

        self.render_mode = render_mode
        self.reset(seed=seed)

    def _destroy(self):
        if not self.moon:
            return
        self.world.contactListener = None
        self._clean_particles(True)
        self.world.DestroyBody(self.moon)
        self.moon = None
        self.world.DestroyBody(self.lander)
        self.lander = None
        self.world.DestroyBody(self.legs[0])
        self.world.DestroyBody(self.legs[1])

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ):
        super().reset(seed=seed)
        self._destroy()

        # Bug's workaround for: https://github.com/Farama-Foundation/Gymnasium/issues/728
        # Not sure why the self._destroy() is not enough to clean(reset) the total world environment elements, need more investigation on the root cause,
        # we must create a totally new world for self.reset(), or the bug#728 will happen
        self.world = Box2D.b2World(gravity=(0, self.gravity))
        self.world.contactListener_keepref = ContactDetector(self)
        self.world.contactListener = self.world.contactListener_keepref
        self.game_over = False
        self.prev_shaping = None

        W = VIEWPORT_W / SCALE
        H = VIEWPORT_H / SCALE

        # Create Terrain
        CHUNKS = 11
        # height = self.np_random.uniform(0, H / 2, size=(CHUNKS + 1,))
        # height = np.random.RandomState(1).uniform(0, H / 2, size=(CHUNKS + 1,))
        # set it to a fixed value to make all the trials in the same environment.
        height = [2.78014670e+00, 4.80216329e+00, 7.62498782e-04, 2.01555048e+00, 9.78372605e-01, 6.15590632e-01, 1.24173474e+00, 2.30373818e+00, 2.64511649e+00, 3.59211156e+00, 2.79463010e+00, 4.56813000e+00]
        chunk_x = [W / (CHUNKS - 1) * i for i in range(CHUNKS)]
        self.helipad_x1 = chunk_x[CHUNKS // 2 - 1]
        self.helipad_x2 = chunk_x[CHUNKS // 2 + 1]
        self.helipad_y = H / 4
        height[CHUNKS // 2 - 2] = self.helipad_y
        height[CHUNKS // 2 - 1] = self.helipad_y
        height[CHUNKS // 2 + 0] = self.helipad_y
        height[CHUNKS // 2 + 1] = self.helipad_y
        height[CHUNKS // 2 + 2] = self.helipad_y
        smooth_y = [
            0.33 * (height[i - 1] + height[i + 0] + height[i + 1])
            for i in range(CHUNKS)
        ]

        self.moon = self.world.CreateStaticBody(
            shapes=edgeShape(vertices=[(0, 0), (W, 0)])
        )
        self.sky_polys = []
        for i in range(CHUNKS - 1):
            p1 = (chunk_x[i], smooth_y[i])
            p2 = (chunk_x[i + 1], smooth_y[i + 1])
            self.moon.CreateEdgeFixture(vertices=[p1, p2], density=0, friction=0.1)
            self.sky_polys.append([p1, p2, (p2[0], H), (p1[0], H)])

        self.moon.color1 = (0.0, 0.0, 0.0)
        self.moon.color2 = (0.0, 0.0, 0.0)

        # Create Lander body
        initial_y = VIEWPORT_H / SCALE 
        initial_x = VIEWPORT_W / SCALE / 2
        self.lander = self.world.CreateDynamicBody(
            position=(initial_x, initial_y),
            angle=0.0,
            fixtures=fixtureDef(
                shape=polygonShape(
                    vertices=[(x / SCALE, y / SCALE) for x, y in LANDER_POLY]
                ),
                density=5.0,
                friction=0.1,
                categoryBits=0x0010,
                maskBits=0x001,  # collide only with ground
                restitution=0.0,
            ),  # 0.99 bouncy
        )
        self.lander.color1 = (128, 102, 230)
        self.lander.color2 = (77, 77, 128)

        # Apply the initial random impulse to the lander
        self.lander.ApplyForceToCenter(
            (
                1500,
                0,
            ),
            True,
        )

        if self.enable_wind:  # Initialize wind pattern based on index
            self.wind_idx = self.np_random.integers(-9999, 9999)
            self.torque_idx = self.np_random.integers(-9999, 9999)

        # Create Lander Legs
        self.legs = []
        for i in [-1, +1]:
            leg = self.world.CreateDynamicBody(
                position=(initial_x - i * LEG_AWAY / SCALE, initial_y),
                angle=(i * 0.05),
                fixtures=fixtureDef(
                    shape=polygonShape(box=(LEG_W / SCALE, LEG_H / SCALE)),
                    density=1.0,
                    restitution=0.0,
                    categoryBits=0x0020,
                    maskBits=0x001,
                ),
            )
            leg.ground_contact = False
            leg.color1 = (128, 102, 230)
            leg.color2 = (77, 77, 128)
            rjd = revoluteJointDef(
                bodyA=self.lander,
                bodyB=leg,
                localAnchorA=(0, 0),
                localAnchorB=(i * LEG_AWAY / SCALE, LEG_DOWN / SCALE),
                enableMotor=True,
                enableLimit=True,
                maxMotorTorque=LEG_SPRING_TORQUE,
                motorSpeed=+0.3 * i,  # low enough not to jump back into the sky
            )
            if i == -1:
                rjd.lowerAngle = (
                    +0.9 - 0.5
                )  # The most esoteric numbers here, angled legs have freedom to travel within
                rjd.upperAngle = +0.9
            else:
                rjd.lowerAngle = -0.9
                rjd.upperAngle = -0.9 + 0.5
            leg.joint = self.world.CreateJoint(rjd)
            self.legs.append(leg)

        self.drawlist = [self.lander] + self.legs

        if self.render_mode == "human":
            self.render()
        return self.step(np.array([0, 0]) if self.continuous else 0)[0], {}

    def _create_particle(self, mass, x, y, ttl):
        p = self.world.CreateDynamicBody(
            position=(x, y),
            angle=0.0,
            fixtures=fixtureDef(
                shape=circleShape(radius=2 / SCALE, pos=(0, 0)),
                density=mass,
                friction=0.1,
                categoryBits=0x0100,
                maskBits=0x001,  # collide only with ground
                restitution=0.3,
            ),
        )
        p.ttl = ttl
        self.particles.append(p)
        self._clean_particles(False)
        return p

    def _clean_particles(self, all_particle):
        while self.particles and (all_particle or self.particles[0].ttl < 0):
            self.world.DestroyBody(self.particles.pop(0))

    def step(self, action):
        assert self.lander is not None

        # Update wind and apply to the lander
        assert self.lander is not None, "You forgot to call reset()"
        if self.enable_wind and not (
            self.legs[0].ground_contact or self.legs[1].ground_contact
        ):
            # the function used for wind is tanh(sin(2 k x) + sin(pi k x)),
            # which is proven to never be periodic, k = 0.01
            wind_mag = (
                math.tanh(
                    math.sin(0.02 * self.wind_idx)
                    + (math.sin(math.pi * 0.01 * self.wind_idx))
                )
                * self.wind_power
            )
            self.wind_idx += 1
            self.lander.ApplyForceToCenter(
                (wind_mag, 0.0),
                True,
            )

            # the function used for torque is tanh(sin(2 k x) + sin(pi k x)),
            # which is proven to never be periodic, k = 0.01
            torque_mag = (
                math.tanh(
                    math.sin(0.02 * self.torque_idx)
                    + (math.sin(math.pi * 0.01 * self.torque_idx))
                )
                * self.turbulence_power
            )
            self.torque_idx += 1
            self.lander.ApplyTorque(
                torque_mag,
                True,
            )

        if self.continuous:
            action = np.clip(action, -1, +1).astype(np.float64)
        else:
            assert self.action_space.contains(
                action
            ), f"{action!r} ({type(action)}) invalid "

        # Apply Engine Impulses

        # Tip is the (X and Y) components of the rotation of the lander.
        tip = (math.sin(self.lander.angle), math.cos(self.lander.angle))

        # Side is the (-Y and X) components of the rotation of the lander.
        side = (-tip[1], tip[0])

        # Generate two random numbers between -1/SCALE and 1/SCALE.
        dispersion = [self.np_random.uniform(-1.0, +1.0) / SCALE for _ in range(2)]

        m_power = 0.0
        if (self.continuous and action[0] > 0.0) or (
            not self.continuous and action == 2
        ):
            # Main engine
            if self.continuous:
                m_power = (np.clip(action[0], 0.0, 1.0) + 1.0) * 0.5  # 0.5..1.0
                assert m_power >= 0.5 and m_power <= 1.0
            else:
                m_power = 1.0

            # 4 is move a bit downwards, +-2 for randomness
            # The components of the impulse to be applied by the main engine.
            ox = (
                tip[0] * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0])
                + side[0] * dispersion[1]
            )
            oy = (
                -tip[1] * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0])
                - side[1] * dispersion[1]
            )

            impulse_pos = (self.lander.position[0] + ox, self.lander.position[1] + oy)
            if self.render_mode is not None:
                # particles are just a decoration, with no impact on the physics, so don't add them when not rendering
                p = self._create_particle(
                    3.5,  # 3.5 is here to make particle speed adequate
                    impulse_pos[0],
                    impulse_pos[1],
                    m_power,
                )
                p.ApplyLinearImpulse(
                    (
                        ox * MAIN_ENGINE_POWER * m_power,
                        oy * MAIN_ENGINE_POWER * m_power,
                    ),
                    impulse_pos,
                    True,
                )
            self.lander.ApplyLinearImpulse(
                (-ox * MAIN_ENGINE_POWER * m_power, -oy * MAIN_ENGINE_POWER * m_power),
                impulse_pos,
                True,
            )

        s_power = 0.0
        if (self.continuous and np.abs(action[1]) > 0.5) or (
            not self.continuous and action in [1, 3]
        ):
            # Orientation/Side engines
            if self.continuous:
                direction = np.sign(action[1])
                s_power = np.clip(np.abs(action[1]), 0.5, 1.0)
                assert s_power >= 0.5 and s_power <= 1.0
            else:
                # action = 1 is left, action = 3 is right
                direction = action - 2
                s_power = 1.0

            # The components of the impulse to be applied by the side engines.
            ox = tip[0] * dispersion[0] + side[0] * (
                3 * dispersion[1] + direction * SIDE_ENGINE_AWAY / SCALE
            )
            oy = -tip[1] * dispersion[0] - side[1] * (
                3 * dispersion[1] + direction * SIDE_ENGINE_AWAY / SCALE
            )

            # The constant 17 is a constant, that is presumably meant to be SIDE_ENGINE_HEIGHT.
            # However, SIDE_ENGINE_HEIGHT is defined as 14
            # This causes the position of the thrust on the body of the lander to change, depending on the orientation of the lander.
            # This in turn results in an orientation dependent torque being applied to the lander.
            impulse_pos = (
                self.lander.position[0] + ox - tip[0] * 17 / SCALE,
                self.lander.position[1] + oy + tip[1] * SIDE_ENGINE_HEIGHT / SCALE,
            )
            if self.render_mode is not None:
                # particles are just a decoration, with no impact on the physics, so don't add them when not rendering
                p = self._create_particle(0.7, impulse_pos[0], impulse_pos[1], s_power)
                p.ApplyLinearImpulse(
                    (
                        ox * SIDE_ENGINE_POWER * s_power,
                        oy * SIDE_ENGINE_POWER * s_power,
                    ),
                    impulse_pos,
                    True,
                )
            self.lander.ApplyLinearImpulse(
                (-ox * SIDE_ENGINE_POWER * s_power, -oy * SIDE_ENGINE_POWER * s_power),
                impulse_pos,
                True,
            )

        self.world.Step(1.0 / FPS, 6 * 30, 2 * 30)

        pos = self.lander.position
        vel = self.lander.linearVelocity

        state = [
            (pos.x - VIEWPORT_W / SCALE / 2) / (VIEWPORT_W / SCALE / 2),
            (pos.y - (self.helipad_y + LEG_DOWN / SCALE)) / (VIEWPORT_H / SCALE / 2),
            vel.x * (VIEWPORT_W / SCALE / 2) / FPS,
            vel.y * (VIEWPORT_H / SCALE / 2) / FPS,
            self.lander.angle,
            20.0 * self.lander.angularVelocity / FPS,
            1.0 if self.legs[0].ground_contact else 0.0,
            1.0 if self.legs[1].ground_contact else 0.0,
        ]
        assert len(state) == 8

        reward = 0
        shaping = (
            -100 * np.sqrt(state[0] * state[0] + state[1] * state[1])
            - 100 * np.sqrt(state[2] * state[2] + state[3] * state[3])
            - 100 * abs(state[4])
            + 10 * state[6]
            + 10 * state[7]
        )  # And ten points for legs contact, the idea is if you
        # lose contact again after landing, you get negative reward
        if self.prev_shaping is not None:
            reward = shaping - self.prev_shaping
        self.prev_shaping = shaping

        reward -= (
            m_power * 0.30
        )  # less fuel spent is better, about -30 for heuristic landing
        reward -= s_power * 0.03

        terminated = False
        if self.game_over or abs(state[0]) >= 1.0:
            terminated = True
            reward = -100
        if not self.lander.awake:
            terminated = True
            reward = +100

        if self.render_mode == "human":
            self.render()
        # truncation=False as the time limit is handled by the `TimeLimit` wrapper added during `make`
        return np.array(state, dtype=np.float32), reward, terminated, False, {}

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
                'pygame is not installed, run `pip install "gymnasium[box2d]"`'
            ) from e

        if self.screen is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.screen = pygame.display.set_mode((VIEWPORT_W, VIEWPORT_H))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        self.surf = pygame.Surface((VIEWPORT_W, VIEWPORT_H))

        pygame.transform.scale(self.surf, (SCALE, SCALE))
        pygame.draw.rect(self.surf, (255, 255, 255), self.surf.get_rect())

        for obj in self.particles:
            obj.ttl -= 0.15
            obj.color1 = (
                int(max(0.2, 0.15 + obj.ttl) * 255),
                int(max(0.2, 0.5 * obj.ttl) * 255),
                int(max(0.2, 0.5 * obj.ttl) * 255),
            )
            obj.color2 = (
                int(max(0.2, 0.15 + obj.ttl) * 255),
                int(max(0.2, 0.5 * obj.ttl) * 255),
                int(max(0.2, 0.5 * obj.ttl) * 255),
            )

        self._clean_particles(False)

        for p in self.sky_polys:
            scaled_poly = []
            for coord in p:
                scaled_poly.append((coord[0] * SCALE, coord[1] * SCALE))
            pygame.draw.polygon(self.surf, (0, 0, 0), scaled_poly)
            gfxdraw.aapolygon(self.surf, scaled_poly, (0, 0, 0))

        for obj in self.particles + self.drawlist:
            for f in obj.fixtures:
                trans = f.body.transform
                if type(f.shape) is circleShape:
                    pygame.draw.circle(
                        self.surf,
                        color=obj.color1,
                        center=trans * f.shape.pos * SCALE,
                        radius=f.shape.radius * SCALE,
                    )
                    pygame.draw.circle(
                        self.surf,
                        color=obj.color2,
                        center=trans * f.shape.pos * SCALE,
                        radius=f.shape.radius * SCALE,
                    )

                else:
                    path = [trans * v * SCALE for v in f.shape.vertices]
                    pygame.draw.polygon(self.surf, color=obj.color1, points=path)
                    gfxdraw.aapolygon(self.surf, path, obj.color1)
                    pygame.draw.aalines(
                        self.surf, color=obj.color2, points=path, closed=True
                    )

                for x in [self.helipad_x1, self.helipad_x2]:
                    x = x * SCALE
                    flagy1 = self.helipad_y * SCALE
                    flagy2 = flagy1 + 50
                    pygame.draw.line(
                        self.surf,
                        color=(255, 255, 255),
                        start_pos=(x, flagy1),
                        end_pos=(x, flagy2),
                        width=1,
                    )
                    pygame.draw.polygon(
                        self.surf,
                        color=(204, 204, 0),
                        points=[
                            (x, flagy2),
                            (x, flagy2 - 10),
                            (x + 25, flagy2 - 5),
                        ],
                    )
                    gfxdraw.aapolygon(
                        self.surf,
                        [(x, flagy2), (x, flagy2 - 10), (x + 25, flagy2 - 5)],
                        (204, 204, 0),
                    )

        self.surf = pygame.transform.flip(self.surf, False, True)

        if self.render_mode == "human":
            assert self.screen is not None
            self.screen.blit(self.surf, (0, 0))
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            pygame.display.flip()
        elif self.render_mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.surf)), axes=(1, 0, 2)
            )

    def close(self):
        if self.screen is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self.isopen = False

class LunarLanderMDP():
    state_action_mapping: dict[State, dict[str, np.ndarray]]
    def __init__(
        self,
        start_x: float = 0,
        start_y: float = 0,
        noisy: bool = False,
        wind_power: float = 15.0,
        turbulence_power: float = 1.5,
        continuous: bool = True,
        seed: int = None,
    ) -> None:
        """Construct the MDP.

        Args:

        """

        self.rng, _ = np_random(seed=seed)
        self.start_x = start_x
        self.start_y = start_y
        self.noisy = noisy
        self.wind_power = wind_power
        self.turbulence_power = turbulence_power
        self.minimum_actions_per_state = 0
        self.continuous = continuous


        self.lander_model = Lander_model(
            render_mode = None,
            continuous = self.continuous,
            gravity = -10.0,
            enable_wind = self.noisy,
            wind_power = self.wind_power,
            turbulence_power = self.turbulence_power,
            seed = seed,
        )

        # state factors, not really used
        self.x_sf = FloatStateFactor("x", -np.inf, np.inf)
        self.y_sf = FloatStateFactor("y", -np.inf, np.inf)
        self.game_over_sf = BoolStateFactor("game_over")
        self.model_awake_sf = BoolStateFactor("awake")
        self.left_contact_sf = FloatStateFactor("left_contact", -np.inf, np.inf)
        self.right_contact_sf = FloatStateFactor("right_contact", -np.inf, np.inf)

        self._state_factors = [self.x_sf, self.y_sf]
        self.init_state = self.to_state(self.lander_model)
        # goals and deadends
        # goal_condition = EqualityCondition(self.model_awake_sf, False)
        goal_condition = ConjunctionCondition(
            EqualityCondition(self.left_contact_sf, 1.0),
            EqualityCondition(self.right_contact_sf, 1.0),
            # GreaterThanEqualCondition(self.x_sf, -0.5),
            # LessThanEqualCondition(self.x_sf, 0.5),
        )
        self.goal_proposition = Proposition("goal", goal_condition)

        dead_condition = DisjunctionCondition(
            EqualityCondition(self.game_over_sf, True),
            GreaterThanEqualCondition(self.x_sf, 1.0),
            LessThanEqualCondition(self.x_sf, -1.0),
        )
        self.deadend_proposition = Proposition("dead", dead_condition)

        # storage
        self.state_action_mapping = {}

        # ensure one action is available from the initial state
        for _ in range(self.minimum_actions_per_state):
            self.widen_action_space(self.init_state)

    # def to_state(self, lander_model: Lander_model) -> State:
    def to_state(self, lander_model) -> State:
        """Convert an state list for gymnasium to a rapport State.

        Args:
            lander_model: a phisical model of the lander

        Returns:
            State: rapport state
        """
        pos = lander_model.lander.position
        vel = lander_model.lander.linearVelocity

        return State(
            {
            "x": (pos.x - VIEWPORT_W / SCALE / 2) / (VIEWPORT_W / SCALE / 2),
            "y": (pos.y - (lander_model.helipad_y + LEG_DOWN / SCALE)) / (VIEWPORT_H / SCALE / 2),
            "vel_x": vel.x * (VIEWPORT_W / SCALE / 2) / FPS,
            "vel_y": vel.y * (VIEWPORT_H / SCALE / 2) / FPS,
            "angle": lander_model.lander.angle,
            "vel_angular": 20.0 * lander_model.lander.angularVelocity / FPS,
            "left_contact": 1.0 if lander_model.legs[0].ground_contact else 0.0,
            "right_contact": 1.0 if lander_model.legs[1].ground_contact else 0.0,
            "game_over": lander_model.game_over,
            "awake": lander_model.lander.awake,
            }
        )

    def to_location(self, state: State) -> np.ndarray:
        """Extract state information from a rapport state.

        Args:
            state (State): rapport State.

        Returns:
            np.ndarray: gymnasium state array
        """
        return np.array([state["x"], state["y"], state["vel_x"], state["vel_y"], state["angle"], state["vel_angular"], state["left_contact"], state["right_contact"]])

    def _sample_action_vector(self) -> np.ndarray:
        """Sample an action vector from the action space.

        Returns:
            np.ndarray: (main, lateral) action
        """
        # I make this change to take use of similarity algorithms.
        main = self.rng.uniform(low=-1, high=1)
        # from [-1, 0] to [-0.3, 0] to represent similarity.
        if main <= 0:
            main *= 0.2
        lateral = self.rng.uniform(low=-1, high=1)
        # from [-1, 0] to [-0.3, -0.35] and from [0, 0.5] to [0.35, 0.5] to represent similarity.
        if -0.5 <= lateral and lateral <= 0:
            lateral = lateral*0.2 - 0.4 
        if 0 < lateral and lateral <= 0.5:
            lateral = lateral*0.2 + 0.4
        return np.array((main, lateral))
        # return np.array((1, 1))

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
        """Get a reward which is the difference of the shapings between current state and successor state.

        Args:
            state (State): Previous state 
            action (str): action
            succ_state (State):  Successor state

        Returns:
            float: Reward for reaching successor state.
        """
        action = self.to_action_vector(state, action)
        m_power = 0.0
        s_power = 0.0
        if (self.continuous and action[0] > 0.0) or (
            not self.continuous and action == 2
        ):
            # Main engine
            if self.continuous:
                m_power = (np.clip(action[0], 0.0, 1.0) + 1.0) * 0.5  # 0.5..1.0
                assert m_power >= 0.5 and m_power <= 1.0
            else:
                m_power = 1.0
        if (self.continuous and np.abs(action[1]) > 0.5) or (
            not self.continuous and action in [1, 3]
        ):
            # Orientation/Side engines
            if self.continuous:
                direction = np.sign(action[1])
                s_power = np.clip(np.abs(action[1]), 0.5, 1.0)
                assert s_power >= 0.5 and s_power <= 1.0
            else:
                # action = 1 is left, action = 3 is right
                direction = action - 2
                s_power = 1.0
        reward = 0
        prev_shaping = (
            -100 * np.sqrt(state["x"] * state["x"] + state["y"] * state["y"])
            - 100 * np.sqrt(state["vel_x"] * state["vel_x"] + state["vel_y"] * state["vel_y"])
            - 100 * abs(state["angle"])
            + 10 * state["left_contact"]
            + 10 * state["right_contact"]
        )
        succ_shaping = (
            -100 * np.sqrt(succ_state["x"] * succ_state["x"] + succ_state["y"] * succ_state["y"])
            - 100 * np.sqrt(succ_state["vel_x"] * succ_state["vel_x"] + succ_state["vel_y"] * succ_state["vel_y"])
            - 100 * abs(succ_state["angle"])
            + 10 * succ_state["left_contact"]
            + 10 * succ_state["right_contact"]
        )
        reward = succ_shaping - prev_shaping
        reward -= m_power * 0.30
        reward -= s_power * 0.03
          # less fuel spent is better, about -30 for heuristic landing
        

        return reward

    def estimate_reward(self, state: State) -> float:
        """Estimate the state value, which is the shaping value.

        Args:


            state (State):  State

        Returns:
            float: Value estimate for state.
        """
        shaping = (
            -100 * np.sqrt(state[0] * state[0] + state[1] * state[1])
            - 100 * np.sqrt(state[2] * state[2] + state[3] * state[3])
            - 100 * abs(state[4])
            + 10 * state[6]
            + 10 * state[7]
        )
        return shaping

    def sample_successor(self, state: State, action: str) -> State:
        """Sample a successor state given the input state, action pair.

        Args:
            state (State): Prior state
            action (str): Action to take

        Returns:
            State: Sampled successor state
        """

        action = self.to_action_vector(state, action)
        if self.lander_model.enable_wind and not (
            self.lander_model.legs[0].ground_contact or self.lander_model.legs[1].ground_contact
        ):
            # the function used for wind is tanh(sin(2 k x) + sin(pi k x)),
            # which is proven to never be periodic, k = 0.01
            wind_mag = (
                math.tanh(
                    math.sin(0.02 * self.lander_model.wind_idx)
                    + (math.sin(math.pi * 0.01 * self.lander_model.wind_idx))
                )
                * self.lander_model.wind_power
            )
            self.lander_model.wind_idx += 1
            self.lander_model.lander.ApplyForceToCenter(
                (wind_mag, 0.0),
                True,
            )

            # the function used for torque is tanh(sin(2 k x) + sin(pi k x)),
            # which is proven to never be periodic, k = 0.01
            torque_mag = (
                math.tanh(
                    math.sin(0.02 * self.lander_model.torque_idx)
                    + (math.sin(math.pi * 0.01 * self.lander_model.torque_idx))
                )
                * self.lander_model.turbulence_power
            )
            self.lander_model.torque_idx += 1
            self.lander_model.lander.ApplyTorque(
                torque_mag,
                True,
            )

        if self.lander_model.continuous:
            action = np.clip(action, -1, +1).astype(np.float64)
        else:
            assert self.lander_model.action_space.contains(
                action
            ), f"{action!r} ({type(action)}) invalid "

        # Apply Engine Impulses

        # Tip is the (X and Y) components of the rotation of the lander.
        tip = (math.sin(self.lander_model.lander.angle), math.cos(self.lander_model.lander.angle))

        # Side is the (-Y and X) components of the rotation of the lander.
        side = (-tip[1], tip[0])

        # Generate two random numbers between -1/SCALE and 1/SCALE.
        # dispersion = [self.lander_model.np_random.uniform(-1.0, +1.0) / SCALE for _ in range(2)]
        dispersion = [0, 0]

        m_power = 0.0
        if (self.lander_model.continuous and action[0] > 0.0) or (
            not self.lander_model.continuous and action == 2
        ):
            # Main engine
            if self.lander_model.continuous:
                m_power = (np.clip(action[0], 0.0, 1.0) + 1.0) * 0.5  # 0.5..1.0
                assert m_power >= 0.5 and m_power <= 1.0
            else:
                m_power = 1.0

            # 4 is move a bit downwards, +-2 for randomness
            # The components of the impulse to be applied by the main engine.
            ox = (
                tip[0] * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0])
                + side[0] * dispersion[1]
            )
            oy = (
                -tip[1] * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0])
                - side[1] * dispersion[1]
            )

            impulse_pos = (self.lander_model.lander.position[0] + ox, self.lander_model.lander.position[1] + oy)
            if self.lander_model.render_mode is not None:
                # particles are just a decoration, with no impact on the physics, so don't add them when not rendering
                p = self.lander_model._create_particle(
                    3.5,  # 3.5 is here to make particle speed adequate
                    impulse_pos[0],
                    impulse_pos[1],
                    m_power,
                )
                p.ApplyLinearImpulse(
                    (
                        ox * MAIN_ENGINE_POWER * m_power,
                        oy * MAIN_ENGINE_POWER * m_power,
                    ),
                    impulse_pos,
                    True,
                )
            self.lander_model.lander.ApplyLinearImpulse(
                (-ox * MAIN_ENGINE_POWER * m_power, -oy * MAIN_ENGINE_POWER * m_power),
                impulse_pos,
                True,
            )

        s_power = 0.0
        if (self.lander_model.continuous and np.abs(action[1]) > 0.5) or (
            not self.lander_model.continuous and action in [1, 3]
        ):
            # Orientation/Side engines
            if self.lander_model.continuous:
                direction = np.sign(action[1])
                s_power = np.clip(np.abs(action[1]), 0.5, 1.0)
                assert s_power >= 0.5 and s_power <= 1.0
            else:
                # action = 1 is left, action = 3 is right
                direction = action - 2
                s_power = 1.0

            # The components of the impulse to be applied by the side engines.
            ox = tip[0] * dispersion[0] + side[0] * (
                3 * dispersion[1] + direction * SIDE_ENGINE_AWAY / SCALE
            )
            oy = -tip[1] * dispersion[0] - side[1] * (
                3 * dispersion[1] + direction * SIDE_ENGINE_AWAY / SCALE
            )

            # The constant 17 is a constant, that is presumably meant to be SIDE_ENGINE_HEIGHT.
            # However, SIDE_ENGINE_HEIGHT is defined as 14
            # This causes the position of the thrust on the body of the lander to change, depending on the orientation of the lander.
            # This in turn results in an orientation dependent torque being applied to the lander.
            impulse_pos = (
                self.lander_model.lander.position[0] + ox - tip[0] * 17 / SCALE,
                self.lander_model.lander.position[1] + oy + tip[1] * SIDE_ENGINE_HEIGHT / SCALE,
            )
            if self.lander_model.render_mode is not None:
                # particles are just a decoration, with no impact on the physics, so don't add them when not rendering
                p = self.lander_model._create_particle(0.7, impulse_pos[0], impulse_pos[1], s_power)
                p.ApplyLinearImpulse(
                    (
                        ox * SIDE_ENGINE_POWER * s_power,
                        oy * SIDE_ENGINE_POWER * s_power,
                    ),
                    impulse_pos,
                    True,
                )
            self.lander_model.lander.ApplyLinearImpulse(
                (-ox * SIDE_ENGINE_POWER * s_power, -oy * SIDE_ENGINE_POWER * s_power),
                impulse_pos,
                True,
            )

        self.lander_model.world.Step(1.0 / FPS, 6 * 30, 2 * 30)


        successor_state = self.to_state(
            self.lander_model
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
        pos_x = state["x"] * (VIEWPORT_W / SCALE / 2) + VIEWPORT_W / SCALE / 2
        pos_y = state["y"] * (VIEWPORT_H / SCALE / 2) + (VIEWPORT_H / SCALE / 4 + LEG_DOWN / SCALE)

        vel_x = state["vel_x"] * FPS / (VIEWPORT_W / SCALE / 2)
        vel_y = state["vel_y"] * FPS / (VIEWPORT_H / SCALE / 2)

        angle = state["angle"]
        angular_velocity = state["vel_angular"] * FPS / 20.0

        left_contact = state["left_contact"]
        right_contact = state["right_contact"]

        game_over = state["game_over"]
        awake = state["awake"]

        self.lander_model.lander.position = (pos_x, pos_y)
        self.lander_model.lander.linearVelocity = (vel_x, vel_y)
        self.lander_model.lander.angle = angle
        self.lander_model.lander.angularVelocity = angular_velocity
        self.lander_model.legs[0].ground_contact = left_contact
        self.lander_model.legs[1].ground_contact = right_contact
        self.lander_model.game_over = game_over
        self.lander_model.lander.awake = awake
        for i, leg in enumerate(self.lander_model.legs):
            leg.position = (pos_x - (-1 if i == 0 else 1) * LEG_AWAY / SCALE, pos_y)
        self.init_state = state


        # self.lander_model.lander.position = (state["x"], state["y"])
        # self.lander_model.lander.linearVelocity = (state["vel_x"], state["vel_y"])
        # self.lander_model.lander.angle = state["angle"]
        # self.lander_model.lander.angularVelocity = state["vel_angular"]
        # self.lander_model.legs[0].ground_contact = state["left_contact"]
        # self.lander_model.legs[1].ground_contact = state["right_contact"]


def create_mdp(
    start_x: float = VIEWPORT_W / SCALE / 2,
    start_y: float = VIEWPORT_H / SCALE,
    noisy: bool = False,
    wind_power: float = 0.0,
    turbulence_power: float = 0.0,
    seed:int = None,
) -> LunarLanderMDP:
    """Create an MDP for the lunar lander domain.

    Args:
              start_x (float, optional): X coord for initial state. Defaults to 0.
              start_y (float, optional): Y coord for initial state. Defaults to 0.
              noisy (bool, optional): If true, apply motion noise. Defaults to True.
              wind_power (float, optional): Wind power. Defaults to 15.0.
              turbulence_power (float, optional): Turbulence power. Defaults to 1.5.
              seed (int, optional): Seed to control the randomness. Defaults to None.
              minimum_actions_per_state (int, optional): How many actions should be created in a state when it's first created. Defaults to 0.


      Returns:
          LunarLanderMDP: The MDP
    """
    return LunarLanderMDP(
        start_x=start_x,
        start_y=start_y,
        noisy=noisy,
        wind_power=wind_power,
        turbulence_power=turbulence_power,
        seed=seed,
    )
