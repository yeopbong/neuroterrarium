"""Read-only comparison of fresh smoke results, grouped by the paired map ID."""

import argparse
import json
from pathlib import Path
from statistics import mean

from curriculum_dev import KINDS
from dev_ppo import load_development, reference, resolve_output


def checked_rows(record, seeds):
    if record["split"] != "dev" or record["deterministic"] is not True:
        raise ValueError("unexpected evaluation split or inference mode")
    rows = {(row["seed"], row["scene"]): row for row in record["episodes"]}
    required = {(seed, scene) for seed in seeds for scene in KINDS}
    if len(record["episodes"]) != len(rows) or set(rows) != required:
        raise ValueError("incomplete development strata")
    for row in rows.values():
        if row["status"] not in {"terminated", "time_limit"}:
            raise ValueError("incomplete episode")
    pairs = {pair["seed"]: pair for pair in record["memory_probe"]["pairs"]}
    if len(record["memory_probe"]["pairs"]) != len(pairs) or set(pairs) != set(seeds):
        raise ValueError("unmatched memory probe")
    return rows, pairs


def compare(old, new, seeds):
    a, history_a = checked_rows(old, seeds)
    b, history_b = checked_rows(new, seeds)
    changes = {}
    for kind in KINDS:
        subset = [(s, kind) for s in seeds]
        metrics = {}
        for key in ("food", "energy_cost", "collisions", "reflex_interventions"):
            metrics[key] = [mean(rows[case][key] for case in subset) for rows in (a, b)]
        metrics["intake_count"] = [
            sum(rows[k]["food"] > 0 for k in subset) for rows in (a, b)
        ]
        changes[kind] = metrics

    def memory(rows):
        entries = [rows[seed] for seed in seeds]
        return {
            "retained_signed_turn": mean(p["retained_signed_turn"] for p in entries),
            "food_delta": mean(p["food_delta"] for p in entries),
            "intake_branches": sum(
                p[side][mode]["intake_window"] is not None
                for p in entries
                for side in ("negative", "positive")
                for mode in ("retain", "reset")
            ),
        }

    return {
        "columns": ["before", "after"],
        "scenes": changes,
        "paired_seeds": seeds,
        "memory": [memory(x) for x in (history_a, history_b)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--architecture", choices=reference.ARCHITECTURES, required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-mount", type=Path, metavar="VOLUME")
    args = parser.parse_args()
    arch = args.architecture
    dev, cfg = load_development()
    seed = cfg["seeds"][0]
    run = resolve_output(args.output, args.require_mount)
    report = json.loads((run / "run.json").read_text())
    expected = {
        "architecture": arch,
        "seed": seed,
        "status": "complete",
        "protocol_status": "smoke",
        "parameters_changed": True,
        "transitions": cfg["total_transitions"],
        "config_sha256": dev.config_digest(cfg),
        "source_sha256": dev.behavior_source_digest(),
    }
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f"unexpected result field {key}")
    for name in ("before", "after"):
        if json.loads((run / f"dev-{name}.json").read_text()) != report[f"dev_{name}"]:
            raise ValueError("conflicting development logs")
    final = run / "checkpoints" / f"transitions-{cfg['total_transitions']:010d}"
    for directory, key in [
        (run / "checkpoints" / "initial", "initial_weights_sha256"),
        (final, "weights_sha256"),
    ]:
        _, _, state = dev._verified_checkpoint(directory)
        if (
            state["config_sha256"] != expected["config_sha256"]
            or state["source_sha256"] != expected["source_sha256"]
            or state["policy"]["architecture"] != arch
            or state["policy"]["seed"] != seed
        ):
            raise ValueError("checkpoint identity mismatch")
        if dev.sha256_file(directory / "policy.safetensors") != report[key]:
            raise ValueError("weight checksum mismatch")
    if report["initial_weights_sha256"] == report["weights_sha256"]:
        raise ValueError("unchanged model")
    result = compare(report["dev_before"], report["dev_after"], cfg["dev_seeds"])
    result.update(expected)
    result.update(
        {
            "weights_sha256": report["weights_sha256"],
            "initial_weights_sha256": report["initial_weights_sha256"],
            "dev_before": report["dev_before"],
            "dev_after": report["dev_after"],
        }
    )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
