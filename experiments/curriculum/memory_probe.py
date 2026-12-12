"""Deterministic, matched preview and reset probes on the local observation schema."""

from __future__ import annotations

from statistics import mean

import numpy as np
from neuroterrarium.controllers import LearnedController
from neuroterrarium.world import World

from curriculum_dev import KINDS, Curriculum, advance, make_scene


def _preview(policy, seed, side, reflex):
    world, schedule = make_scene(seed, 0, "dev", "hidden", side=side)
    controller = LearnedController(policy, seed, deterministic=True)
    controller.reflex_enabled = reflex
    history = []
    for _ in range(schedule.reveal_end):
        observed = world.observe()[0].astype(np.float32)
        if (observed[49] - observed[51]) * side <= 0:
            raise ValueError("missing directional preview")
        history.append(observed)
        controller.act(
            observed
        )  # Warm up only. Both bodies receive the same neutral action.
        hidden, _, done, _ = advance(world, schedule, [0, 0, 0, 0])
        if done:
            raise ValueError("premature end of preview")
    if np.any(hidden[48:53]):
        raise ValueError("food signal still visible at occlusion")
    return world.snapshot(), schedule, controller, np.stack(history), hidden


def _after_cue(state, schedule, controller, hidden, reset, steps):
    world = World.restore(state)
    brain = controller.clone()
    if reset:
        brain.reset()
    observed = world.observe()[0].astype(np.float32)
    if not np.array_equal(observed, hidden):
        raise ValueError("occlusion snapshot did not reproduce the observation")
    if steps <= schedule.reveal_end:
        raise ValueError("the probe must continue beyond the preview")
    regained = intake = None
    corrections = 0
    for index in range(1, steps - schedule.reveal_end + 1):
        action = brain.act(observed)
        if index == 1:
            initial = action.tolist()
        corrections += int(brain.last["reflex_triggered"])
        observed, _, done, _ = advance(world, schedule, action)
        if regained is None and np.any(observed[48:52]):
            regained = index
        if intake is None and world.bodies[0].food > 0:
            intake = index
        if done:
            break
    body = world.bodies[0]
    return {
        "first_action": initial,
        "reacquired_window": regained,
        "intake_window": intake,
        "food": body.food,
        "collisions": body.collisions,
        "reflex_interventions": corrections,
        "status": "terminated" if done else "time_limit",
        "windows": index,
    }


def paired_probe(policy, seed, steps, reflex=True):
    pair = {}
    for side in (-1, 1):
        state, schedule, controller, history, hidden = _preview(
            policy, seed, side, reflex
        )
        context = np.delete(history, slice(48, 52), axis=1)
        if side < 0:
            baseline = context, hidden
        elif not (
            np.array_equal(baseline[0], context) and np.array_equal(baseline[1], hidden)
        ):
            raise ValueError(
                "different non-chemical context or post-occlusion observations"
            )
        pair[side] = {
            name: _after_cue(state, schedule, controller, hidden, reset, steps)
            for name, reset in [("retain", False), ("reset", True)]
        }
        if not policy.recurrent and pair[side]["retain"] != pair[side]["reset"]:
            raise ValueError("a memory reset changed a feedforward output")
    if pair[-1]["reset"]["first_action"] != pair[1]["reset"]["first_action"]:
        raise ValueError("side leaked after memory reset")
    turn = (
        pair[1]["retain"]["first_action"][1] - pair[-1]["retain"]["first_action"][1]
    ) / 2
    delta_food = mean(
        pair[s]["retain"]["food"] - pair[s]["reset"]["food"] for s in pair
    )
    return {
        "seed": seed,
        "preview_windows": schedule.reveal_end,
        "retained_signed_turn": turn,
        "food_delta": delta_food,
        "negative": pair[-1],
        "positive": pair[1],
    }


def evaluate_policy(
    policy, seeds, *, episode_steps=250, split="dev", reflex_enabled=True
):
    if split != "dev" or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct development seeds")
    previous_mode = policy.training
    episodes, paired = [], []
    try:
        for seed in seeds:
            for kind in KINDS:
                env = Curriculum(seed, episode_steps, split="dev")
                brain = LearnedController(policy, seed, deterministic=True)
                brain.reflex_enabled = reflex_enabled
                obs = env.reset(kind)
                corrections = 0
                initial_energy = env.world.bodies[0].energy
                for _ in range(episode_steps):
                    action = brain.act(obs)
                    corrections += int(brain.last["reflex_triggered"])
                    obs, _, end, cut, info = env.step(action)
                    if end or cut:
                        break
                cost = initial_energy + 0.5 * info["food"] - info["energy"]
                episodes.append(
                    dict(
                        seed=seed,
                        **info,
                        reflex_interventions=corrections,
                        energy_cost=cost,
                        status="terminated" if end else "time_limit",
                    )
                )
            paired.append(paired_probe(policy, seed, episode_steps, reflex_enabled))
    finally:
        policy.train(previous_mode)

    def average(field):
        return mean(row[field] for row in episodes)

    return {
        "split": "dev",
        "deterministic": True,
        "episodes": episodes,
        "mean_return": average("episode_return"),
        "mean_food": average("food"),
        "mean_collisions": average("collisions"),
        "mean_cost": average("energy_cost"),
        "memory_probe": {
            "design": "six neutral motor windows, retain vs reset at occlusion",
            "pairs": paired,
            "mean_food_delta": mean(x["food_delta"] for x in paired),
            "mean_signed_turn": mean(x["retained_signed_turn"] for x in paired),
        },
    }
