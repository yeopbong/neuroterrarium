"""Matched food previews with one controller-state intervention at occlusion."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"

import numpy as np
import torch
from neuroterrarium import controllers, runtime, world
from neuroterrarium.controllers import LearnedController, weights_digest
from neuroterrarium.data import sha256_file
from neuroterrarium.training import atomic_json
from neuroterrarium.world import ACTION_DT, Body, Food, Obstacle, World, stream

SEEDS = (440091, 440092, 440093, 440094)
PREVIEW = 6
HORIZON = 244
SUPPLY = 0.5
MANIFEST = "de26cab314ac91685d21fff49b926d8290323df7883b453297809d55720b111c"


def scene(seed: int, side: int) -> World:
    """Reflect the food alone in the body's initial forward axis."""
    if side not in (-1, 1):
        raise ValueError("invalid preview side")
    rng = stream(seed, "dev/preview-v1/food")
    offset = float(rng.uniform(1.3, 1.8))
    distance = float(rng.uniform(8, 8.8))
    arena = World(seed, 1)
    arena.bodies = [Body(40, 28, 0, energy=0.65)]
    arena.foods = [Food(40 + distance, 28 + side * offset, amount=SUPPLY)]
    arena.replenish = False
    return arena


def preview(policy, seed, side):
    arena = scene(seed, side)
    controller = LearnedController(policy, seed, deterministic=True)
    history = []
    for _ in range(PREVIEW):
        observed = arena.observe()[0].astype(np.float32)
        if side * (observed[49] - observed[51]) <= 0:
            raise ValueError("missing side-specific chemical signal")
        history.append(observed)
        controller.act(observed)
        arena.advance(np.zeros((1, 4)))
    # The obstacle is identical for both food positions. Snapshot before the
    # next policy call so the first post-preview observation is still unseen.
    arena.obstacles = [Obstacle(44.5, 28, radius=1.1)]
    hidden = arena.observe()[0].astype(np.float32)
    if np.any(hidden[48:53]):
        raise ValueError("food signal remained visible")
    return arena.snapshot(), controller, np.stack(history), hidden


def check_match(left, right):
    _, _, a, hidden_a = left
    _, _, b, hidden_b = right
    nonchemical = np.r_[0:48, 52:59]
    if not np.array_equal(a[:, nonchemical], b[:, nonchemical]):
        raise ValueError("different preview context")
    if not np.array_equal(a[:, 48:52], b[:, [48, 51, 50, 49]]):
        raise ValueError("chemical cues are not mirrored")
    if not np.array_equal(hidden_a, hidden_b):
        raise ValueError("different observations at occlusion")


def follow(arena, controller, observation, windows=HORIZON):
    if windows <= 0:
        raise ValueError("empty horizon")
    trace = hashlib.sha256()
    recovered = intake = None
    reflexes = 0
    body = arena.bodies[0]
    for i in range(1, windows + 1):
        action = controller.act(observation)
        if i == 1:
            first_action = action.tolist()
        trace.update(np.asarray(action, dtype="<f4").tobytes())
        reflexes += int(controller.last["reflex_triggered"])
        arena.advance(action[None])
        observation = arena.observe()[0].astype(np.float32)
        if recovered is None and np.any(observation[48:52]):
            recovered = i
        if intake is None and body.food > 0:
            intake = i
    if abs(body.food + arena.foods[0].amount - SUPPLY) > 1e-10:
        raise ValueError("food imbalance")
    return {
        "first_action": first_action,
        "actions_sha256": trace.hexdigest(),
        "recovery_window": recovered,
        "first_intake_window": intake,
        "food": float(body.food),
        "collisions": body.collisions,
        "reflex_windows": reflexes,
    }


def branch(prepared, reset):
    snapshot, controller, _, hidden = prepared
    arena = World.restore(snapshot)
    observed = arena.observe()[0].astype(np.float32)
    if not np.array_equal(observed, hidden):
        raise ValueError("snapshot observation drift")
    fork = controller.clone()
    if reset:
        fork.reset()
    return follow(arena, fork, observed)


def pair(policy, seed):
    negative = preview(policy, seed, -1)
    positive = preview(policy, seed, 1)
    check_match(negative, positive)
    result = {}
    for name, prepared in (("negative", negative), ("positive", positive)):
        result[name] = {
            "preview_chemical": prepared[2][0, 48:52].tolist(),
            "retain": branch(prepared, False),
            "reset": branch(prepared, True),
        }
        if not policy.recurrent and result[name]["retain"] != result[name]["reset"]:
            raise ValueError("feedforward behavior changed after memory reset")
    a, b = result["negative"], result["positive"]
    if a["reset"]["first_action"] != b["reset"]["first_action"]:
        raise ValueError("preview side leaked into reset action")
    turn = (b["retain"]["first_action"][1] - a["retain"]["first_action"][1]) / 2
    return {
        "seed": seed,
        "occluded_observation_sha256": hashlib.sha256(
            negative[3].astype("<f4").tobytes()
        ).hexdigest(),
        "signed_turn": turn,
        "food_delta": mean(x["retain"]["food"] - x["reset"]["food"] for x in (a, b)),
        **result,
    }


def run(models: Path):
    if sha256_file(models / "manifest.json") != MANIFEST:
        raise ValueError("unexpected model-set manifest")
    policies, manifest = runtime.load_model_set(models)
    records = []
    for item in manifest["models"]:
        policy = policies[item["id"]]
        before = weights_digest(policy)
        cases = [pair(policy, seed) for seed in SEEDS]
        if before != weights_digest(policy):
            raise ValueError("policy weights changed")
        records.append(
            {
                "model": item["id"],
                "architecture": policy.architecture,
                "training_seed": policy.seed,
                "weights_sha256": item["policy_sha256"],
                "pairs": cases,
            }
        )
    sources = (
        Path(__file__),
        Path(world.__file__),
        Path(controllers.__file__),
        Path(runtime.__file__),
    )
    return {
        "schema": "neuroterrarium.preview.v1",
        "split": "dev",
        "model_manifest_sha256": MANIFEST,
        "source_sha256": {p.name: sha256_file(p) for p in sources},
        "seeds": list(SEEDS),
        "action_seconds": ACTION_DT,
        "preview_windows": PREVIEW,
        "closed_loop_windows": HORIZON,
        "deterministic": True,
        "models": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("choose a new output path")
    if args.output.resolve().is_relative_to(args.models.resolve()):
        raise ValueError("output must be outside the model directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = run(args.models)
    atomic_json(args.output, result)
    print(sha256_file(args.output))


if __name__ == "__main__":
    main()
