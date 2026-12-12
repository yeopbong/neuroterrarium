"""Exploratory full-graph olfactory input test on a verified local v783 cache.

Invoke with python experiments/olfaction/probe.py --check or --run.
The application keeps its own input mask, registry and snapshots.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import psutil

from neuroterrarium.data import sha256_file
from neuroterrarium.interface import MotorReadout, SensoryEncoder, NEURAL_DT_SECONDS
from neuroterrarium.registry import Registry
from neuroterrarium.world import World, Body, Food, stream, ACTION_DT, BODY_DT, RAYS

PROFILE = "experimental-olfaction-v783"
CONFIG_SHA = "ea83c3a00d3ab035e5dd927a7e0606ab200805bfe82abcc8d4dcb2b7754f475b"
EXPERIMENTAL_SHA = "f6d26b850a9329f47442b38a0766bddd2c497a8b052a5128c193c385c8c65e17"
INPUT_SEEDS = (783121, 783122)
SIDES = ("left", "right")
CONDITIONS = ("intact", "sham", "chemical_off", "cut_orn_output")
WINDOWS, STEPS = 25, 200
HZ, TONIC = 120, 15
LIMITS = {
    "wall_seconds": 600,
    "max_rss_bytes": 1536 * 2**20,
    "min_free_ram_bytes": 2 * 2**30,
    "min_free_disk_bytes": 5 * 2**30,
    "max_trial_bytes": 4 * 2**20,
    "cpu_threads": 1,
}
PLAN = [(seed, side, cond) for seed in INPUT_SEEDS for side in SIDES for cond in CONDITIONS]
PLAN.extend((seed, "none", "no_food") for seed in INPUT_SEEDS)


def check(good, label):
    if not good:
        raise ValueError(label)


def encode_json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode_json(value)).hexdigest()


def peak_rss():
    return int(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == "Darwin" else 1024)
    )


def scene(side):
    check(side in (*SIDES, "none"), "unknown stimulus side")
    w = World(51245, count=1, scenario="open")
    w.bodies = [Body(40.0, 28.0, 0.0)]
    w.replenish = False
    w.foods = [] if side == "none" else [Food(40.0, 28.0 + (14.0 if side == "left" else -14.0))]
    return w


class Odor:
    """Only lateral samples from the supplied observation feed the candidate ORNs."""

    def __init__(self, seed, groups):
        self.groups = {k: v for k, v in groups.items() if k.startswith("ORN_")}
        check(set(self.groups) == {t + "_" + s for t in ("ORN_DM1", "ORN_VA2") for s in SIDES}, "odor groups")
        check(
            all(
                isinstance(a, np.ndarray)
                and a.ndim == 1
                and a.dtype.kind in "iu"
                and len(a) > 0
                and a.min() >= 0
                for a in self.groups.values()
            ),
            "invalid indices",
        )
        cells = np.concatenate(list(self.groups.values()))
        check(len(cells) == len(set(cells.tolist())), "duplicate ORN")
        self.rng = {k: stream(seed, "neural-input/odor/" + k) for k in self.groups}

    def events(self, observation):
        check(
            isinstance(observation, np.ndarray)
            and observation.shape == (59,)
            and observation.dtype.kind in "fiu",
            "shared observation",
        )
        local = observation[[49, 51]]
        check(np.isfinite(local).all() and np.all((local >= 0) & (local <= 1)), "chemical sample")
        rates, counts, events = {}, {}, [[] for _ in range(STEPS)]
        for k, cells in self.groups.items():
            rates[k] = HZ * float(local[0 if k.endswith("_left") else 1])
            draws = self.rng[k].random((STEPS, len(cells)))
            t, j = np.nonzero(draws < rates[k] * NEURAL_DT_SECONDS)
            counts[k] = len(t)
            for tick, neuron in zip(t, cells[j], strict=True):
                events[int(tick)].append(int(neuron))
        return rates, counts, events


def state_digest(brain):
    h = hashlib.sha256()
    h.update(str(brain.step).encode())
    for key in (
        "v_mV",
        "g_mV",
        "last_spike_steps",
        "output_disconnected",
        "input_disconnected",
        "spike_clamped",
        "_queue_counts",
    ):
        h.update(memoryview(getattr(brain, key)))
    for slot, n in enumerate(brain._queue_counts):
        h.update(memoryview(brain._queue[slot, :n]))
    return h.hexdigest()


def trial(case, rest, base_groups, sides, groups, guard):
    check(case in PLAN and rest.graph_digest == EXPERIMENTAL_SHA and rest.step == 0, "trial identity")
    seed, side, condition = case
    brain = rest.fork()
    w = scene(side)
    enc = SensoryEncoder(base_groups, sides, seed, tonic_hz=TONIC)
    odor, readout = Odor(seed, groups), MotorReadout(sides)
    recorded = {**{k: v for k, v in groups.items() if not k.startswith("ORN_")}, **readout.sides}
    selected = np.concatenate(list(recorded.values()))
    check(len(selected) == len(recorded) == 12, "monitor identity")
    orn = np.concatenate(list(odor.groups.values()))
    if condition == "cut_orn_output":
        brain.set_interventions(disconnect_output=orn)
    elif condition == "sham":
        brain.set_interventions(disconnect_output=[])
    check(int(brain.output_disconnected.sum()) == (len(orn) if condition == "cut_orn_output" else 0), "cut")
    history = []
    elapsed = []
    for window in range(WINDOWS):
        guard()
        obs = w.observe()[0]
        delivered = obs.copy()
        if condition == "chemical_off":
            delivered[48:52] = 0
        base = enc.encode(delivered, steps=STEPS)
        check(
            enc.last_rates_hz == {"sugar": 0, "lplc2": 0, "lc4": 0, "dna02": TONIC}, "unexpected non-odor cue"
        )
        rates, external, events = odor.events(delivered)
        tape = [b.tolist() + e for b, e in zip(base, events, strict=True)]
        result = brain.advance(tape, record_indices=selected, record_spikes=True)
        check(result.start_step == window * STEPS and result.end_step == (window + 1) * STEPS, "neural time")
        counts = {
            k: int(result.spike_counts[indices].sum()) for k, indices in {**recorded, **odor.groups}.items()
        }
        times = {
            k: result.spike_steps[result.spike_neurons == i].tolist()
            for k, i in zip(recorded, selected, strict=True)
        }
        check(all(len(times[k]) == counts[k] for k in recorded), "spike timestamps")
        action = readout.action(result.spike_counts)
        w.advance(action[None, :])
        body = w.bodies[0]
        check(w.step == window + 1 and np.array_equal(body.action, action), "body update")
        history.append(
            dict(
                step=window,
                observation=obs.tolist(),
                delivered_chemical=delivered[48:52].tolist(),
                rates_hz={**enc.last_rates_hz, **rates},
                input_events=external,
                baseline_events=[(t, b.tolist()) for t, b in enumerate(base) if len(b)],
                tape_sha256=digest(tape),
                counts=counts,
                spike_steps=times,
                all_spikes=int(result.spike_counts.sum()),
                state_trace_sha256=hashlib.sha256(result.v_mV.tobytes() + result.g_mV.tobytes()).hexdigest(),
                last_mV={
                    k: [float(result.v_mV[-1, i]), float(result.g_mV[-1, i])] for i, k in enumerate(recorded)
                },
                action=action.tolist(),
                applied=body.action,
                position=[body.x, body.y, body.heading],
            )
        )
        elapsed.append(result.elapsed_seconds)
    return {
        "history": history,
        "advance_seconds": elapsed,
        "state_sha256": state_digest(brain),
        "final_stream_sha256": digest(
            {k: g.bit_generator.state for k, g in {**enc.random, **odor.rng}.items()}
        ),
        "peak_rss_bytes": peak_rss(),
        "simulated_seconds": w.time,
    }


def compare(records):
    rows = []
    for seed in INPUT_SEEDS:
        absent = records[seed, "none", "no_food"]
        for side in SIDES:
            on, sham, off, cut = (records[seed, side, c] for c in CONDITIONS)
            check(
                on["history"] == sham["history"] and on["state_sha256"] == sham["state_sha256"], "sham mismatch"
            )
            check(off["state_sha256"] == absent["state_sha256"], "chemical off vs removal")
            check(len({row["final_stream_sha256"] for row in (on, sham, off, cut, absent)}) == 1, "RNG drift")

            def series(row, key):
                return [window[key] for window in row["history"]]

            def spikes(row, key):
                return [window["counts"][key] for window in row["history"]]

            for rec in (cut, off, sham, on):
                check(series(rec, "baseline_events") == series(absent, "baseline_events"), "baseline drift")
            check(
                series(off, "action") == series(cut, "action") == series(absent, "action"),
                "isolated circuit mismatch",
            )
            check(
                all(not any(x.values()) for rec in (absent, off) for x in series(rec, "input_events")),
                "input off",
            )
            check(
                all(sum(x.values()) > 0 for rec in (on, cut) for x in series(rec, "input_events")),
                "missing odor events",
            )
            check(on["history"][0]["tape_sha256"] == cut["history"][0]["tape_sha256"], "first paired input")
            check(all(not any(obs[48:52]) for obs in series(absent, "observation")), "removal")
            keys = list(on["history"][0]["counts"])
            pns = [k for k in keys if k.startswith(("DM1_lPN", "VA2_adPN"))]
            for k in keys:
                if not k.startswith("ORN_"):
                    check(spikes(cut, k) == spikes(off, k), "uncut response")
            rows.append(
                dict(
                    input_seed=seed,
                    side=side,
                    spikes={
                        c: {k: sum(spikes(r, k)) for k in keys}
                        for c, r in zip(CONDITIONS, (on, sham, off, cut), strict=True)
                    },
                    pn_counts_changed=any(spikes(on, k) != spikes(cut, k) for k in pns),
                    dna02_counts_changed=any(
                        spikes(on, "dna02_" + s) != spikes(cut, "dna02_" + s) for s in SIDES
                    ),
                    action_changed=series(on, "action") != series(cut, "action"),
                    abs_action_delta_sum=np.abs(np.array(series(on, "action")) - series(cut, "action"))
                    .sum(0)
                    .tolist(),
                    signed_yaw_delta_rad=on["history"][-1]["position"][2] - cut["history"][-1]["position"][2],
                    final_position={c: r["history"][-1]["position"] for c, r in (("intact", on), ("cut", cut))},
                )
            )
    return rows


def profile_path():
    return Path(__file__).with_name("config.json")


def load_profile(path=None):
    path = Path(path) if path else profile_path()
    check(
        not path.is_symlink() and path.is_file() and path.stat().st_size < 128 * 1024,
        "missing or oversized olfaction configuration",
    )
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == CONFIG_SHA, "olfaction configuration checksum")
    cfg = json.loads(raw)
    expected = dict(
        seeds=list(INPUT_SEEDS),
        world_seed=51245,
        sides=list(SIDES),
        conditions=list(CONDITIONS),
        empty_control_per_seed=True,
        windows=WINDOWS,
        steps=STEPS,
        neural_dt_s=NEURAL_DT_SECONDS,
        body_dt_s=BODY_DT,
        action_dt_s=ACTION_DT,
        obs_indices=[49, 51],
        gain_hz=HZ,
        tonic_hz=TONIC,
        food_offset=14,
    )
    check(
        cfg["profile"] == PROFILE
        and cfg["schema"] == "neuroterrarium.olfaction.v1"
        and cfg["materialization"] == 783
        and cfg["annotation_version"] == "v2.1.0"
        and cfg["graph_sha256"] == EXPERIMENTAL_SHA
        and cfg["protocol"] == expected
        and RAYS == 16
        and STEPS * NEURAL_DT_SECONDS == ACTION_DT,
        "olfaction profile mismatch",
    )
    return cfg


def cell_groups(cells):
    groups = {}
    check(
        len(cells) == len({r["index"] for r in cells}) == len({r["root_id"] for r in cells}) == 139,
        "missing or duplicate olfactory cell",
    )
    for row in cells:
        root = row["root_id"]
        check(
            type(root) is str
            and root.isascii()
            and root.isdecimal()
            and str(int(root)) == root
            and 0 < int(root) < 2**63,
            "root ID must be a canonical decimal string",
        )
        check(
            type(row["index"]) is int and row["index"] >= 0 and row["side"] in SIDES,
            "invalid cell index or side",
        )
        check(
            row["role"]
            == ("candidate_input" if row["hemibrain_type"].startswith("ORN_") else "candidate_monitor"),
            "olfactory role",
        )
    for t, sizes in {"ORN_DM1": (35, 33), "ORN_VA2": (34, 33), "DM1_lPN": (1, 1), "VA2_adPN": (1, 1)}.items():
        for side, n in zip(SIDES, sizes, strict=True):
            ids = [c["index"] for c in cells if c["hemibrain_type"] == t and c["side"] == side]
            check(len(ids) == n and ids == sorted(ids), "class, side or index order")
            groups[t + "_" + side] = np.asarray(ids, dtype=np.int64)
    return groups


def verify_sites(cfg, data_dir, arrays):
    groups = cell_groups(cfg["cells"])
    selected = {c["root_id"]: c for c in cfg["cells"]}
    table = data_dir / cfg["sources"]["annotations"]["filename"]
    check(sha256_file(table) == cfg["sources"]["annotations"]["sha256"], "annotation checksum")
    seen = set()
    with table.open(encoding="utf-8", newline="") as file:
        for ann in csv.DictReader(file, delimiter="\t"):
            if ann["hemibrain_type"] not in ("ORN_DM1", "ORN_VA2", "DM1_lPN", "VA2_adPN"):
                continue
            root = ann["root_id"]
            check(root in selected and root not in seen, "olfactory neuron identity mismatch")
            seen.add(root)
            check(
                all(
                    (ann[k] or None) == selected[root][k]
                    for k in ("side", "hemibrain_type", "known_nt", "top_nt", "status")
                ),
                "olfactory annotation mismatch",
            )
    check(seen == selected.keys(), "missing olfactory annotations")
    mask = arrays["input_mask"].copy()
    pns = {r["index"]: r for r in selected.values() if r["role"] == "candidate_monitor"}
    stats = {}
    for row in selected.values():
        i = row["index"]
        check(
            i < len(mask) and str(arrays["root_ids"][i]) == row["root_id"] and not mask[i],
            "olfactory root, index or base input mismatch",
        )
        span = slice(*map(int, arrays["indptr"][i : i + 2]))
        weights = arrays["weights_mV"][span]
        check(
            len(weights) > 0 and np.all(weights > 0) and row["model_presynaptic_sign"] == 1,
            "presynaptic sign differs from the registered model",
        )
        if i in pns:
            continue
        mask[i] = True
        posts = arrays["post_indices"][span]
        targets = pns.keys() & set(posts.tolist())
        check(targets, "missing direct ORN to PN connection")
        for j in targets:
            pn = pns[j]
            label = "/".join([row["hemibrain_type"], row["side"], pn["hemibrain_type"], pn["side"]])
            item = stats.setdefault(label, dict(pairs=0, contacts=0))
            item["pairs"] += 1
            item["contacts"] += round(float(weights[posts == j].item()) / 0.275)
    check(stats == cfg["connections"] and int(mask.sum()) == 472, "v783 connection or site mismatch")
    mask.flags.writeable = False
    return groups, mask


def preflight(data_dir):
    from neuroterrarium.brain_cache import _verified_arrays

    cfg = load_profile()
    data_dir = Path(data_dir)
    arrays, summary, manifest, _ = _verified_arrays(data_dir)
    identity = manifest["identity"]
    check(all(identity[k] == v for k, v in cfg["profile_identity"].items()), "base graph profile")
    check(summary["source_sha256"] == {k: v["sha256"] for k, v in cfg["sources"].items()}, "source mismatch")
    groups, mask = verify_sites(cfg, data_dir, arrays)
    h = hashlib.sha256(b"neuroterrarium.lif-csr.v1\0")
    h.update(np.asarray([len(mask)], dtype="<i8").tobytes())
    for a in (arrays["indptr"], arrays["post_indices"], arrays["weights_mV"], mask):
        h.update(memoryview(a))
    check(h.hexdigest() == EXPERIMENTAL_SHA, "olfactory graph digest mismatch")
    return arrays, groups, mask, identity


def protocol(identity):
    import numba
    import neuroterrarium.world as world

    return dict(
        schema="neuroterrarium.olfaction-protocol.v1",
        profile=PROFILE,
        base_identity=identity,
        data_license="CC-BY-NC-4.0",
        attribution="FlyWire v783 and Schlegel et al. annotations, see experiments/olfaction/config.json",
        config_sha256=CONFIG_SHA,
        graph_sha256=EXPERIMENTAL_SHA,
        source_sha256=sha256_file(Path(__file__)),
        world_sha256=sha256_file(Path(world.__file__)),
        plan=PLAN,
        limits=LIMITS,
        parameters=load_profile()["protocol"],
        runtime=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            numba=numba.__version__,
            arch=platform.machine(),
        ),
    )


def save(path, value):
    payload = encode_json({"sha256": digest(value), "record": value})
    check(len(payload) <= LIMITS["max_trial_bytes"] and not path.is_symlink(), "output file")
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".partial")
    with tmp.open("xb") as file:
        file.write(payload)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def load(path):
    check(
        not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= LIMITS["max_trial_bytes"],
        "record size",
    )

    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "duplicate record field")
        return obj

    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    check(
        isinstance(obj, dict) and set(obj) == {"record", "sha256"} and digest(obj["record"]) == obj["sha256"],
        "record checksum or envelope",
    )
    return obj["record"]


def validate_case(doc, key, case):
    check(
        isinstance(doc, dict)
        and set(doc) == {"schema", "profile", "protocol", "case", "complete", "result"}
        and doc["schema"] == "neuroterrarium.olfaction-trial.v1"
        and doc["profile"] == PROFILE
        and doc["protocol"] == key
        and doc["case"] == list(case)
        and doc["complete"] is True,
        "expected a completed olfaction trial for this protocol",
    )
    r = doc["result"]
    check(
        isinstance(r, dict)
        and set(r)
        == {
            "history",
            "advance_seconds",
            "state_sha256",
            "final_stream_sha256",
            "peak_rss_bytes",
            "simulated_seconds",
        }
        and len(r["history"]) == WINDOWS
        and r["simulated_seconds"] == WINDOWS * ACTION_DT
        and len(r["advance_seconds"]) == WINDOWS
        and all(math.isfinite(x) and x > 0 for x in r["advance_seconds"]),
        "partial trial",
    )
    for name in ("state_sha256", "final_stream_sha256"):
        value = r[name]
        check(
            type(value) is str and len(value) == 64 and all(x in "0123456789abcdef" for x in value),
            "invalid state digest",
        )
    motor_keys = {t + "_" + s for t in ("DM1_lPN", "VA2_adPN", "mn9", "gf", "dna01", "dna02") for s in SIDES}
    odor_keys = {t + "_" + s for t in ("ORN_DM1", "ORN_VA2") for s in SIDES}
    world = scene(case[1])
    for i, w in enumerate(r["history"]):
        check(
            w["step"] == i
            and len(w["observation"]) == 59
            and w["action"] == w["applied"]
            and len(w["action"]) == 4
            and len(w["position"]) == 3
            and set(w["counts"]) == motor_keys | odor_keys
            and set(w["spike_steps"]) == motor_keys
            and set(w["input_events"]) == odor_keys
            and all(type(v) is int and v >= 0 for v in w["counts"].values())
            and all(
                w["counts"][k] == len(ts)
                and ts == sorted(set(ts))
                and all(type(t) is int and STEPS * i <= t < STEPS * (i + 1) for t in ts)
                for k, ts in w["spike_steps"].items()
            ),
            "invalid trial window",
        )
        check(world.observe()[0].tolist() == w["observation"], "observation replay mismatch")
        chemistry = [0.0] * 4 if case[2] == "chemical_off" else w["observation"][48:52]
        check(
            w["delivered_chemical"] == chemistry
            and all(w["rates_hz"][k] == HZ * chemistry[1 if k.endswith("_left") else 3] for k in odor_keys),
            "delivered odor mismatch",
        )
        world.advance(np.asarray([w["action"]]))
        body = world.bodies[0]
        check(
            body.action == w["action"] and [body.x, body.y, body.heading] == w["position"],
            "action replay mismatch",
        )
    return r


def check_budget(start, directory=None):
    check(time.monotonic() - start < LIMITS["wall_seconds"], "session time limit")
    check(psutil.virtual_memory().available >= LIMITS["min_free_ram_bytes"], "memory reserve")
    check(peak_rss() < LIMITS["max_rss_bytes"], "process memory limit")
    if directory is not None:
        check(shutil.disk_usage(directory).free >= LIMITS["min_free_disk_bytes"], "disk reserve")


def validate_mount(mount, output):
    volume = Path(mount)
    check(volume.is_mount() and not volume.is_symlink(), "output volume is unavailable")
    target = Path(output).resolve()
    check(target.is_relative_to(volume.resolve()), "output is outside the requested volume")
    while not target.exists():
        target = target.parent
    check(target.stat().st_dev == volume.stat().st_dev, "output volume changed")


def run(data_dir, output, *, check_only=False, require_mount=None):
    from neuroterrarium.neural import SparseBrain

    start = time.monotonic()
    if require_mount is not None:
        validate_mount(require_mount, output)
    check_budget(start)
    arrays, groups, mask, identity = preflight(data_dir)
    config = protocol(identity)
    key = digest(config)
    if check_only:
        return dict(
            status="verified",
            scope="cache, registration and protocol only",
            profile=PROFILE,
            protocol=key,
            graph_sha256=EXPERIMENTAL_SHA,
            inputs=int(mask.sum()),
        )
    folder = Path(output) / key
    check(not folder.is_symlink(), "linked protocol directory")
    if require_mount is not None:
        validate_mount(require_mount, output)
    folder.mkdir(parents=True, exist_ok=True)
    device = folder.stat().st_dev

    def guard():
        if require_mount is not None:
            validate_mount(require_mount, output)
        check(folder.stat().st_dev == device and not folder.is_symlink(), "output volume changed")
        check_budget(start, folder)

    guard()
    cfgpath = folder / "protocol.json"
    if cfgpath.exists():
        check(digest(load(cfgpath)) == key, "existing protocol mismatch")
    else:
        save(cfgpath, config)
    result_path = folder / "result.json"
    previous = load(result_path) if result_path.exists() else None
    if previous is not None:
        check(
            previous.get("schema") == "neuroterrarium.olfaction-result.v1"
            and previous.get("profile") == PROFILE
            and previous.get("protocol") == key
            and previous.get("all_trials_complete") is True,
            "existing result mismatch",
        )
    rest = SparseBrain.from_csr(
        arrays["indptr"], arrays["post_indices"], arrays["weights_mV"], mask, expected_digest=EXPERIMENTAL_SHA
    )
    reg = Registry.load()
    base, sides = reg.resolve(arrays["root_ids"]), reg.resolve_sides(arrays["root_ids"])
    t0 = time.monotonic()
    rest.fork().advance([[]], record_indices=[int(groups["DM1_lPN_left"][0])], record_spikes=True)
    warmup = time.monotonic() - t0
    records, index = {}, {}
    for case in PLAN:
        guard()
        path = folder / ("-".join(map(str, case)) + ".json")
        if previous is not None:
            check(
                not path.is_symlink()
                and path.is_file()
                and path.stat().st_size <= LIMITS["max_trial_bytes"]
                and previous["files"].get(path.name) == sha256_file(path),
                "previously completed case changed",
            )
        if not path.exists():
            result = trial(case, rest, base, sides, groups, guard)
            guard()
            save(
                path,
                dict(
                    schema="neuroterrarium.olfaction-trial.v1",
                    profile=PROFILE,
                    protocol=key,
                    case=case,
                    complete=True,
                    result=result,
                ),
            )
        records[case] = validate_case(load(path), key, case)
        index[path.name] = sha256_file(path)
    comparisons = compare(records)
    positive = all(c["pn_counts_changed"] for c in comparisons)
    summary = dict(
        schema="neuroterrarium.olfaction-result.v1",
        profile=PROFILE,
        protocol=key,
        files=index,
        comparisons=comparisons,
        peak_rss_bytes=peak_rss(),
        warmup_seconds=warmup,
        session_wall_seconds=time.monotonic() - start,
        all_trials_complete=True,
        pn_control_passed=positive,
        scope="Exploratory paired trials on one geometry.",
    )
    guard()
    if previous is None:
        save(result_path, summary)
    else:
        check(
            previous["files"] == index
            and previous["comparisons"] == comparisons
            and previous["pn_control_passed"] is positive,
            "previous summary mismatch",
        )
    check(positive, "no PN count response in one or more positive controls")
    return dict(
        status="complete", profile=PROFILE, protocol=key, trials=len(records), pn_control_passed=positive
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("olfaction-results"))
    parser.add_argument(
        "--require-mount", type=Path, help="Guard the output volume against accidental unmounting"
    )
    args = parser.parse_args(argv)
    import numba

    numba.set_num_threads(1)
    print(
        json.dumps(
            run(args.data_dir, args.output, check_only=args.check, require_mount=args.require_mount),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
