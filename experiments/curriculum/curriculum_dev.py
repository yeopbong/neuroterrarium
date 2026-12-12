"""Development-only candidate environment. Keep policy and body semantics external."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import numpy as np
from neuroterrarium.world import RADIUS, Body, Food, Obstacle, Stimulus, World, stream

KINDS = ("near", "search", "hidden", "relocate", "physical", "shadow")
MIX = (
    (0.70, 0.20, 0.0, 0.0, 0.05, 0.05),
    (0.20, 0.35, 0.15, 0.10, 0.10, 0.10),
    (0.10, 0.20, 0.25, 0.15, 0.15, 0.15),
)
GAMMA = 0.995
SUPPLY = 0.5


@dataclass(frozen=True)
class Schedule:
    kind: str
    obstacle: tuple | None = None
    reveal_end: int | None = None
    relocate: tuple | None = None
    change_step: int | None = None


def make_scene(seed, episode, split, kind, *, side=None):
    if kind not in KINDS or split not in ("dev", "train"):
        raise ValueError("unknown development scene")
    prefix = f"curriculum/1/{split}/{episode}"
    rng = stream(seed, prefix + "/geometry")
    world = World(int(stream(seed, prefix + "/body").integers(2**53)), 1)
    x, y, heading = (
        float(rng.uniform(31, 49)),
        float(rng.uniform(20, 36)),
        float(rng.uniform(-math.pi, math.pi)),
    )
    world.bodies = [Body(x, y, heading, energy=0.65)]
    world.obstacles = []
    world.stimuli = []
    world.foods = []
    world.replenish = False

    def local(along, lateral):
        return (
            x + along * math.cos(heading) - lateral * math.sin(heading),
            y + along * math.sin(heading) + lateral * math.cos(heading),
        )

    schedule = Schedule(kind)
    if kind == "hidden":
        # Six windows at maximum possible speed cover 2.4 units. The
        # nearest possible contact with this new obstacle is 2.85 away.
        draw = int(rng.choice([-1, 1]))
        sign = draw if side is None else side
        if sign not in (-1, 1):
            raise ValueError("bad side")
        food = local(float(rng.uniform(8, 8.8)), sign * float(rng.uniform(1.3, 1.8)))
        schedule = Schedule(kind, obstacle=(*local(4.5, 0), 1.1), reveal_end=6)
    else:
        d_min, d_max, half_angle = {
            "near": (2.0, 3.8, 0.30),
            "search": (3.8, 9, 1.2),
            "relocate": (2.6, 5, 0.6),
            "physical": (3.0, 6, 0.45),
            "shadow": (3.0, 6, 0.45),
        }[kind]
        d = float(rng.uniform(d_min, d_max))
        a = float(rng.uniform(-half_angle, half_angle))
        food = local(d * math.cos(a), d * math.sin(a))
        if kind == "relocate":
            # Retain any remaining amount, never create a second ration.
            moved = local(
                float(rng.uniform(0, 4)), float(rng.choice([-1, 1]) * rng.uniform(4, 7))
            )
            schedule = Schedule(
                kind, relocate=moved, change_step=int(rng.integers(80, 95))
            )
        if kind in ("physical", "shadow"):
            # A moving disk passes through the food location regardless of
            # the policy's actions. Optical cues match until body states differ.
            phi = heading + float(rng.choice([-1, 1])) * math.pi / 2
            distance = float(rng.uniform(4.0, 6.0))
            vx, vy = math.cos(phi), math.sin(phi)
            world.stimuli = [
                Stimulus(
                    food[0] + distance * vx,
                    food[1] + distance * vy,
                    1.3,
                    -3 * vx,
                    -3 * vy,
                    physical=kind == "physical",
                )
            ]
    world.foods = [Food(*food, amount=SUPPLY)]
    return world, schedule


def potential(world, schedule):
    if schedule.kind == "relocate":
        return 0.0
    f = world.foods[0]
    b = world.bodies[0]
    gap = max(0.0, math.hypot(f.x - b.x, f.y - b.y) - f.radius - RADIUS)
    return 0.055 * max(0.0, 10.0 - gap) * (f.amount / SUPPLY)


def advance(world, schedule, action):
    b = world.bodies[0]
    old_food, old_energy, old_hits = b.food, b.energy, b.collisions
    before = potential(world, schedule)
    world.advance(np.asarray(action)[None])
    if world.step == schedule.reveal_end:
        world.obstacles = [Obstacle(*schedule.obstacle)]
    if world.step == schedule.change_step:
        world.foods[0].x, world.foods[0].y = schedule.relocate
    done = bool(b.energy <= 0.05)
    delta = b.food - old_food
    # Energy cannot hit the ceiling: .65 + .5*.5 < 1 by construction.
    delta_cost = old_energy + 0.5 * delta - b.energy
    shaping = GAMMA * (0.0 if done else potential(world, schedule)) - before
    parts = (5 * delta, -12 * delta_cost, -0.002 * (b.collisions - old_hits), shaping)
    return world.observe()[0].astype(np.float32), float(sum(parts)), done, parts


class Curriculum:
    """Reset, step and structured snapshot signatures match TaskEnv."""

    def __init__(
        self, seed, episode_steps=250, split="train", *, world_steps_budget=250000
    ):
        if (
            split not in ("train", "dev")
            or episode_steps < 100
            or world_steps_budget <= 0
        ):
            raise ValueError("invalid environment configuration")
        self.seed, self.episode_steps, self.split = seed, episode_steps, split
        self.episodes = self.windows = 0
        self.world_steps_budget = world_steps_budget

    def reset(self, kind=None):
        p = self.windows / self.world_steps_budget
        self.stage = 2 if self.split == "dev" or p >= 0.5 else 1 if p >= 0.15 else 0
        rng = stream(self.seed, f"curriculum/1/{self.split}/{self.episodes}/task")
        self.kind = str(rng.choice(KINDS, p=MIX[self.stage])) if kind is None else kind
        self.world, self.schedule = make_scene(
            self.seed, self.episodes, self.split, self.kind
        )
        self.episode_return = 0.0
        self.episodes += 1
        return self.world.observe()[0].astype(np.float32)

    def step(self, action):
        obs, reward, terminated, _ = advance(self.world, self.schedule, action)
        self.windows += 1
        self.episode_return += reward
        b = self.world.bodies[0]
        truncated = self.world.step >= self.episode_steps and not terminated
        info = {
            "food": b.food,
            "energy": b.energy,
            "collisions": b.collisions,
            "scene": self.kind,
            "episode_return": self.episode_return,
            "episode_steps": self.world.step,
            "stage": self.stage,
            "terminated": terminated,
            "truncated": truncated,
        }
        return obs, reward, terminated, truncated, info

    def snapshot(self):
        return {
            "schema": "dev-curriculum-v1",
            "seed": self.seed,
            "episode_steps": self.episode_steps,
            "split": self.split,
            "world_steps_budget": self.world_steps_budget,
            "windows": self.windows,
            "episodes": self.episodes,
            "world": self.world.snapshot(),
            "stage": self.stage,
            "schedule": asdict(self.schedule),
            "episode_return": self.episode_return,
        }

    @classmethod
    def restore(cls, state):
        if state.get("schema") != "dev-curriculum-v1":
            raise ValueError("wrong curriculum")
        env = cls(
            state["seed"],
            state["episode_steps"],
            state["split"],
            world_steps_budget=state["world_steps_budget"],
        )
        env.world = World.restore(state["world"])
        env.schedule = Schedule(**copy.deepcopy(state["schedule"]))
        env.kind = env.schedule.kind
        for key in ("windows", "episodes", "stage", "episode_return"):
            setattr(env, key, state[key])
        return env
