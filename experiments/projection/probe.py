"""Paired full-graph projection experiment. Use --check, --run or --verify."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
import hashlib
import json
import math
from pathlib import Path
import sys
import argparse
import copy
import fcntl
import shutil
import time
from dataclasses import asdict
import numpy as np
import psutil

from neuroterrarium import registry
from neuroterrarium.interface import MotorReadout, NEURAL_DT_SECONDS

HERE = Path(__file__).resolve().parent
SRC = Path(registry.__file__).parent
CFG = registry.default_path().parent
from neuroterrarium.world import World, Body, Stimulus, ACTION_DT, stream
from neuroterrarium.interface import SensoryEncoder
from neuroterrarium.registry import Registry


def digest(p):
    with p.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def assets():
    manifest = json.loads((CACHE / "manifest.json").read_text())
    assert (
        manifest["identity"]["graph_digest"]
        == json.loads((CFG / "brain-storage-v1.json").read_text())["graph_digest"]
    )
    assert manifest["summary"]["connectome_version"] == "783"
    assert manifest["identity"]["registry_sha256"] == digest(
        CFG / "interface-v783.json"
    )
    assert manifest["identity"]["source_sha256"]["interface.py"] == digest(
        SRC / "interface.py"
    )
    assert manifest["arrays"]["root_ids"]["sha256"] == digest(CACHE / "root_ids.npy")
    ids = np.load(CACHE / "root_ids.npy", mmap_mode="r", allow_pickle=False)
    registry = Registry.load(CFG / "interface-v783.json")
    return registry.resolve(ids), registry.resolve_sides(ids)


def scene(seed, case, length):
    # The scene constructor is the only code that uses the stimulus truth.
    rng = stream(seed, "vision-dec/layout")
    world = World(seed, 1)
    world.foods.clear()
    heading, bearing = rng.uniform(-math.pi, math.pi, 2)
    radius, distance, speed = rng.uniform([1.2, 9.5, 2.5], [2.0, 16.0, 5.5])
    angle = heading + bearing
    ux, uy = math.cos(angle), math.sin(angle)
    body = Body(40.0, 28.0, float(heading))
    world.bodies = [body]
    primary = Stimulus(body.x + distance * ux, body.y + distance * uy, radius)
    world.stimuli = [primary]
    change = 0.8 * radius / (length * ACTION_DT)
    if case.endswith("expansion"):
        primary.growth = float(speed)
    elif case.endswith("contraction"):
        primary.growth = -change
    elif case.endswith("tangential"):
        primary.vx = -speed * uy
        primary.vy = speed * ux
    return world


def net_growth_hz(observation, *, vision_enabled=True):
    """Requested Hz per LPLC2 and LC4 input site. No target, side or motor signal."""
    delta = observation[32:48]
    peak = max(0.0, float(max(delta)))
    # Translation from one bin into another adds as much area as it removes.
    return 200.0 * min(peak, max(0.0, math.fsum(delta))) if vision_enabled else 0.0


LOCKED = "323ad27522d3358eb7d577d1dbb890ad4e34a78726378481fb3ef97fdaccb588"
PROTOCOL = HERE / "protocol.json"
CFG_RUN = json.loads(PROTOCOL.read_text())
BASE, POST = CFG_RUN["baseline_windows"], CFG_RUN["post_windows"]
N = CFG_RUN["neural_steps"]
VISUAL = ("lc4", "lplc2")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def check_mount():
    require(
        OUT.parent.stat().st_dev == device and not OUT.is_symlink(),
        "output device changed",
    )
    require(
        not OUT.exists() or (OUT.is_dir() and OUT.stat().st_dev == device),
        "unexpected destination",
    )


def encode(encoder, obs, arm):
    """Replay only the two visual RNG streams to remove surplus injections."""
    require(arm in CFG_RUN["arms"], "unknown vision arm")
    if arm == "legacy":
        return encoder.encode(obs, steps=N)
    replay = {g: copy.deepcopy(encoder.random[g]) for g in VISUAL}
    tape = encoder.encode(obs, steps=N)
    target = net_growth_hz(obs, vision_enabled=encoder.channels["vision"])
    drop = {}
    for group, rng in replay.items():
        old = encoder.last_rates_hz[group]
        require(0 <= target <= old <= 200, "candidate cannot add events")
        ids = encoder.groups[group]
        draws = rng.random((N, len(ids)))
        require(
            rng.bit_generator.state == encoder.random[group].bit_generator.state,
            "candidate failed to preserve input stream",
        )
        discard = (draws >= target * NEURAL_DT_SECONDS) & (
            draws < old * NEURAL_DT_SECONDS
        )
        for step, cell in zip(*np.nonzero(discard), strict=True):
            drop.setdefault(step, set()).add(int(ids[cell]))
        encoder.last_rates_hz[group] = target
    for step, ids in drop.items():
        kept = [i for i in tape[step] if i not in ids]
        require(len(kept) + len(ids) == len(tape[step]), "injection tape mismatch")
        tape[step] = np.asarray(kept, dtype=np.int64)
    return tape


def initial(seed, case):
    world = scene(seed, case, POST)
    shadow = world.stimuli[0]
    command = asdict(shadow)
    shadow.vx = shadow.vy = shadow.growth = 0.0
    neural_seed = int(stream(seed, "vision-dec/probe").integers(0, 2**32))
    return world, command, neural_seed


def actuate(world, command):
    if world.step == BASE:
        shadow = world.stimuli[0]
        shadow.vx, shadow.vy, shadow.growth = (
            command[k] for k in ("vx", "vy", "growth")
        )


def jobs():
    # Counterbalance arm order across successive environment-condition pairs.
    for i, seed in enumerate(CFG_RUN["seeds"]):
        for j, case in enumerate(CFG_RUN["cases"]):
            order = CFG_RUN["arms"]
            for arm in order if (i + j) % 2 == 0 else order[::-1]:
                yield seed, case, arm


def signature():
    files = [PROTOCOL, Path(__file__), CACHE / "manifest.json"]
    files.extend(
        SRC / (s + ".py")
        for s in (
            "world",
            "brain_cache",
            "data",
            "neural",
            "interface",
            "registry",
            "reference",
        )
    )
    files.extend(
        CFG / (s + ".json")
        for s in ("brain-interface", "brain-storage-v1", "interface-v783", "data-v783")
    )
    return {p.name: digest(p) for p in files}


def plan():
    require(__debug__, "do not run with optimization")
    require(digest(PROTOCOL) == LOCKED, "protocol changed")
    require(
        NEURAL_DT_SECONDS == CFG_RUN["neural_seconds"]
        and N * NEURAL_DT_SECONDS == ACTION_DT == CFG_RUN["action_seconds"],
        "clock changed",
    )
    limits = CFG_RUN["budget"]
    require(
        len(set(jobs())) == len(list(jobs())) == limits["max_episodes"]
        and limits["max_action_windows"] == limits["max_episodes"] * (BASE + POST),
        "episode budget mismatch",
    )
    return signature()


def check():
    """Read-only wiring test with registered sites. No graph or model import."""
    plan()
    check_mount()
    groups, sides = assets()
    count = 0
    for seed in CFG_RUN["seeds"]:
        starts, commands = [], []
        for case in CFG_RUN["cases"]:
            world, command, neural_seed = initial(seed, case)
            starts.append(world.snapshot())
            commands.append(command)
            for t in range(BASE + 2):
                actuate(world, command)
                if t <= BASE:
                    require(
                        not world.observe()[0, 32:48].any(), "moving before command"
                    )
                world.advance([[0.0, 0.0, 0.0, 0.0]])
            require(
                (case == "stationary") == (not world.observe()[0, 32:48].any()),
                "unexpected command onset",
            )
        require(
            all(s == starts[0] for s in starts)
            and len({str(c) for c in commands}) == 4,
            "initial conditions not paired",
        )
        left, right, reference = [
            SensoryEncoder(groups, sides, neural_seed) for _ in range(3)
        ]
        for delta, enabled, expected in (
            ([0.75, 0], True, 150.0),
            ([0.75, -0.25], True, 100.0),
            ([0.75, -0.75], True, 0.0),
            ([1, 0], False, 0.0),
        ):
            obs = np.zeros(59)
            obs[32:34], obs[52] = delta, 0.5
            for encoder in (left, right):
                encoder.channels["vision"] = enabled
            before = obs.copy()
            raw = encode(left, obs, "legacy")
            trial = encode(right, obs, "net_growth")
            # Independent oracle for these fixtures with the desired scalar peak.
            reference.channels["vision"] = enabled
            oracle = obs.copy()
            oracle[32:34] = (expected / 200.0, 0.0)
            expected_tape = reference.encode(oracle)
            require(
                left.snapshot()["random"]
                == right.snapshot()["random"]
                == reference.snapshot()["random"],
                "stream drift",
            )
            require(
                np.array_equal(before, obs)
                and right.last_rates_hz == reference.last_rates_hz,
                "mutation or rate error",
            )
            require(
                all(
                    np.array_equal(x, y) and set(x) <= set(z)
                    for x, y, z in zip(trial, expected_tape, raw, strict=True)
                ),
                "event mismatch",
            )
            count += 1
    require("neuroterrarium.neural" not in sys.modules, "unexpected model import")
    fixture = [
        {
            "action": [0, 0, 0, 0],
            "counts": {"gf": 2},
            "input_hz": {"lc4": 0},
            "total_spikes": 9,
            "distance": 1.0,
            "xy": [i, 0],
            "neural_wall_s": 0.1,
        }
        for i in range(BASE + POST)
    ]
    silent = metrics(fixture, 2)
    require(
        silent["reaction_s"] is None
        and silent["reaction_status"] == "no_response"
        and silent["post_gf_hz_per_cell"] == 50.0
        and silent["post_path"] == POST
        and silent["post_displacement"] == POST,
        "metric invariants",
    )
    fixture[BASE + 1]["action"][2] = 0.5
    require(metrics(fixture, 2)["reaction_s"] == ACTION_DT, "latency origin")
    print(
        json.dumps(
            {
                "check": "wiring only",
                "fixtures": count,
                "jobs": len(list(jobs())),
                "brain_started": False,
                "protocol_sha256": LOCKED,
            }
        )
    )


def metrics(rows, gf_cells):
    require(len(rows) == BASE + POST, "incomplete time series")
    post = rows[BASE:]
    baseline = sum(row["action"][2] for row in rows[:BASE]) / BASE
    latency = next(
        (
            i * ACTION_DT
            for i, row in enumerate(post)
            if row["action"][2] >= 0.5 and row["action"][2] - baseline >= 0.2
        ),
        None,
    )
    gf = sum(row["counts"]["gf"] for row in post)
    return {
        "baseline_escape": baseline,
        "reaction_s": latency,
        "reaction_status": "no_response" if latency is None else "responded",
        "post_visual_hz": sum(row["input_hz"]["lc4"] for row in post) / POST,
        "post_gf_spikes": gf,
        "post_gf_hz_per_cell": gf / (gf_cells * POST * ACTION_DT),
        "post_total_spikes": sum(row["total_spikes"] for row in post),
        "post_escape_integral": sum(row["action"][2] for row in post) * ACTION_DT,
        "post_mean_drive": sum(row["action"][0] for row in post) / POST,
        "post_mean_abs_turn": sum(abs(row["action"][1]) for row in post) / POST,
        "post_path": sum(row["distance"] for row in post),
        "post_displacement": math.dist(rows[BASE - 1]["xy"], post[-1]["xy"]),
        "simulation_s": len(rows) * ACTION_DT,
        "neural_wall_s": sum(row["neural_wall_s"] for row in rows),
    }


def run_episode(job, blank, groups, sides, guard):
    start = time.monotonic()
    seed, case, arm = job
    world, command, neural_seed = initial(seed, case)
    initial_world = world.snapshot()
    encoder = SensoryEncoder(groups, sides, neural_seed)
    brain = blank.fork()
    readout = MotorReadout(sides)
    rows = []
    for t in range(BASE + POST):
        guard()
        actuate(world, command)
        obs = world.observe()[0]
        tape = encode(encoder, obs, arm)
        result = brain.advance(tape)
        require(
            (result.start_step, result.end_step, result.dt_ms)
            == (t * N, (t + 1) * N, NEURAL_DT_SECONDS * 1e3),
            "neural timeline drift",
        )
        counts = result.spike_counts
        action = readout.action(counts)
        body = world.bodies[0]
        before = [body.x, body.y]
        world.advance([action])
        xy = [body.x, body.y]
        require(
            body.action == action.tolist() and world.step == t + 1,
            "body clock or action mismatch",
        )
        rows.append(
            {
                "step": t,
                "t_s": t * ACTION_DT,
                "obs": obs.tolist(),
                "input_hz": encoder.last_rates_hz.copy(),
                "injection_count": sum(map(len, tape)),
                "counts": {k: int(counts[v].sum()) for k, v in groups.items()},
                "gf_left": int(counts[sides["gf_left"]].sum()),
                "gf_right": int(counts[sides["gf_right"]].sum()),
                "total_spikes": int(counts.sum()),
                "action": body.action,
                "xy": xy,
                "heading": body.heading,
                "distance": math.dist(before, xy),
                "neural_wall_s": result.elapsed_seconds,
            }
        )
    return {
        "job": list(job),
        "neural_seed": neural_seed,
        "initial_world": initial_world,
        "stimulus_command": command,
        "gf_cells": len(groups["gf"]),
        "windows": rows,
        "final_rng": encoder.snapshot()["random"],
        "metrics": metrics(rows, len(groups["gf"])),
        "episode_wall_s": time.monotonic() - start,
    }


def atom(name, payload):
    check_mount()
    path = OUT / name
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    require(not tmp.is_symlink() and not path.is_symlink(), "invalid output file")
    with tmp.open("x") as f:
        json.dump(payload, f, allow_nan=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return digest(path)


def summarize(state):
    index = {}
    for job in jobs():
        name = filename(job)
        require(digest(OUT / name) == state["completed"][name], "changed episode")
        data = json.loads((OUT / name).read_text())
        require(
            data["job"] == list(job)
            and data["metrics"] == metrics(data["windows"], data["gf_cells"]),
            "changed episode metrics",
        )
        world, command, neural_seed = initial(*job[:2])
        require(
            data["initial_world"] == world.snapshot()
            and data["neural_seed"] == neural_seed
            and data["stimulus_command"] == command,
            "pair setup mismatch",
        )
        for row in data["windows"]:
            actuate(world, command)
            obs = world.observe()[0]
            rate = (
                200 * max(0.0, max(obs[32:48]))
                if job[2] == "legacy"
                else net_growth_hz(obs)
            )
            require(
                row["step"] == world.step
                and obs.tolist() == row["obs"]
                and row["input_hz"]["lc4"] == row["input_hz"]["lplc2"] == rate
                and row["counts"]["gf"] == row["gf_left"] + row["gf_right"],
                "row mismatch",
            )
            world.advance([row["action"]])
            body = world.bodies[0]
            require(
                [body.x, body.y] == row["xy"] and body.heading == row["heading"],
                "action replay drift",
            )
        index[job] = data
    by_case = {}
    for case in CFG_RUN["cases"]:
        pairs = []
        for seed in CFG_RUN["seeds"]:
            left, right = [index[seed, case, arm] for arm in CFG_RUN["arms"]]
            require(left["final_rng"] == right["final_rng"], "neural streams diverged")
            original, trial = left["metrics"], right["metrics"]
            pairs.append(
                {
                    "seed": seed,
                    "legacy": original,
                    "net_growth": trial,
                    "paired_delta": {
                        k: trial[k] - original[k]
                        for k in original
                        if k.startswith("post_")
                    },
                }
            )
        by_case[case] = pairs
    return {
        "protocol_sha256": LOCKED,
        "purpose": CFG_RUN["purpose"],
        "cases": by_case,
        "simulated_seconds": len(index) * (BASE + POST) * ACTION_DT,
        "neural_steps": len(index) * (BASE + POST) * N,
    }


def filename(job):
    return "-".join(map(str, job)) + ".json"


def run():
    start = time.monotonic()
    source = plan()
    check_mount()
    if OUT.exists() and not (OUT / "progress.json").is_file() and any(OUT.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    OUT.mkdir(exist_ok=True)
    check_mount()
    require(not (OUT / "run.lock").is_symlink(), "invalid lock file")
    lock = (OUT / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = OUT / "progress.json"
    limits = CFG_RUN["budget"]
    if path.exists():
        state = json.loads(path.read_text())
        require(state["source_sha256"] == source, "cannot resume another protocol")
        require(state["status"] == "interrupted", "can only resume stopped jobs")
        state.setdefault("interruptions", []).append(
            {"cause": state.pop("error"), "wall_s": state["wall_s"]}
        )
    else:
        state = {
            "status": "ready",
            "wall_s": 0.0,
            "source_sha256": source,
            "completed": {},
            "max_sampled_rss": 0,
            "loads_s": [],
        }
    previous = state["wall_s"]
    proc = psutil.Process()

    def guard(initial=False):
        check_mount()
        if (OUT / "cancel").exists():
            raise InterruptedError("cancelled")
        if time.monotonic() - start + previous >= limits["max_wall_seconds"]:
            raise TimeoutError("development wall budget reached")
        memory = proc.memory_info().rss
        state["max_sampled_rss"] = max(memory, state["max_sampled_rss"])
        if (
            memory > limits["max_rss_bytes"]
            or psutil.virtual_memory().available
            < limits[
                "min_initial_available_bytes"
                if initial
                else "min_running_available_bytes"
            ]
            or shutil.disk_usage(OUT.parent).free < limits["min_free_bytes"]
        ):
            raise InterruptedError("resource reserve reached")

    def save(status):
        state.update(status=status, wall_s=time.monotonic() - start + previous)
        atom("progress.json", state)

    try:
        guard(initial=True)
        save("running")
        for variable, folder in (("NUMBA_CACHE_DIR", "numba"), ("TMPDIR", "tmp")):
            target = OUT / folder
            require(not target.is_symlink(), "invalid temporary directory")
            target.mkdir(exist_ok=True)
            os.environ[variable] = str(target)
        from neuroterrarium.brain_cache import load_cache

        stamp = time.monotonic()
        cached = load_cache(CACHE.parent)
        state["loads_s"].append(time.monotonic() - stamp)
        require(cached.summary["profile"] == CFG_RUN["profile"], "wrong graph profile")
        state["graph"] = {
            k: cached.summary[k]
            for k in ("profile", "neurons", "directed_pairs", "synaptic_contacts")
        }
        state["graph"]["graph_digest"] = cached.brain.graph_digest
        registry = Registry.load(CFG / "interface-v783.json")
        groups = registry.resolve(cached.root_ids)
        sides = registry.resolve_sides(cached.root_ids)
        for job in jobs():
            guard()
            name = filename(job)
            if name in state["completed"]:
                require(
                    digest(OUT / name) == state["completed"][name],
                    "resume checksum mismatch",
                )
                continue
            require(not (OUT / name).exists(), "untracked episode requires review")
            episode = run_episode(job, cached.brain, groups, sides, guard)
            state["completed"][name] = atom(name, episode)
            save("running")
            print(
                json.dumps(
                    {
                        "episode": job,
                        "wall_s": state["wall_s"],
                        "gf": episode["metrics"]["post_gf_spikes"],
                    }
                ),
                flush=True,
            )
        require(source == signature(), "source changed mid-run")
        result = summarize(state)
        guard()
        state["summary_sha256"] = atom("summary.json", result)
        save("complete")
        print(json.dumps(state), flush=True)
    except BaseException as e:
        state["error"] = type(e).__name__
        save(
            "interrupted"
            if isinstance(e, (KeyboardInterrupt, InterruptedError))
            else "failed"
        )
        raise
    finally:
        lock.close()


def verify():
    check_mount()
    state = json.loads((OUT / "progress.json").read_text())
    require(
        state["status"] == "complete" and state["source_sha256"] == plan(),
        "unfinished run",
    )
    require(digest(OUT / "summary.json") == state["summary_sha256"], "summary digest")
    report = summarize(state)
    require(
        report == json.loads((OUT / "summary.json").read_text()), "summary mismatch"
    )
    print(
        json.dumps(
            {
                "verified": "episode hashes, paired streams, metrics and action replay",
                "episodes": len(state["completed"]),
                "simulation_s": report["simulated_seconds"],
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    for option in ("check", "run", "verify"):
        commands.add_argument("--" + option, action="store_true")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    cmd = parser.parse_args()
    OUT = cmd.output.absolute()
    device = OUT.parent.stat().st_dev
    CACHE = cmd.data_dir / "full-csr-v1"
    (run if cmd.run else verify if cmd.verify else check)()
