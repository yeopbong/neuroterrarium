"""Run one fixed development curriculum with the original PPO implementation."""

from __future__ import annotations

import argparse
import json
import os
import re
from contextlib import chdir
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

if __name__ == "__main__":
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "smoke.json"

from neuroterrarium import training as reference

from curriculum_dev import GAMMA, Curriculum
from memory_probe import evaluate_policy


def mount_device(mount):
    if (
        not mount.is_mount()
        or mount.is_symlink()
        or mount.stat().st_dev == mount.parent.stat().st_dev
    ):
        raise OSError("external development volume required")
    return mount.stat().st_dev


def load_development():
    cfg = reference.read_training_config(CONFIG)
    if (
        cfg["gamma"] != GAMMA
        or cfg["status"] != "smoke"
        or cfg["torch_threads"] != 1
        or cfg["total_transitions"] != 32768
        or cfg["seeds"] != [4721]
        or cfg["num_envs"] != 4
        or cfg["dev_seeds"] != [15601, 15602, 15603, 15604]
    ):
        raise ValueError("development budget or discount changed")
    windows = cfg["total_transitions"] // cfg["num_envs"]

    class Environment(Curriculum):
        def __init__(self, *args, world_steps_budget=windows, **kwargs):
            if world_steps_budget != windows:
                raise ValueError("per-world curriculum duration changed")
            super().__init__(*args, world_steps_budget=world_steps_budget, **kwargs)

    # Bind the same trainer in a private namespace. Normal imports retain the
    # original environment, optimizer, source checks and evaluation behavior.
    source = Path(reference.__file__).resolve()
    spec = spec_from_file_location("neuroterrarium.training_development", source)
    dev = module_from_spec(spec)
    spec.loader.exec_module(dev)
    dev.TaskEnv = Environment
    dev.evaluate_policy = evaluate_policy
    extension = (
        HERE / "dev_ppo.py",
        HERE / "curriculum_dev.py",
        HERE / "memory_probe.py",
        CONFIG,
        source.parent / "interface.py",
    )

    def provenance():
        return {
            **reference.behavior_source_digest(),
            **{p.name: reference.sha256_file(p) for p in extension},
        }

    dev.behavior_source_digest = provenance
    return dev, cfg


def resume_pointer(run):
    if any(p.is_symlink() for p in run.rglob("*")):
        raise ValueError("links in development run")
    marker = run / "latest.json"
    if not marker.exists():
        return run / "checkpoints" / "initial"
    data = json.loads(marker.read_text())
    if not re.fullmatch(
        r"checkpoints/(?:initial|transitions-[0-9]{10})", data["checkpoint"]
    ):
        raise ValueError("invalid checkpoint identifier")
    checkpoint = run / data["checkpoint"]
    if reference.sha256_file(checkpoint / "manifest.json") != data["manifest_sha256"]:
        raise ValueError("checkpoint digest mismatch")
    return checkpoint


def resolve_output(output: Path, mount: Path | None):
    if output.is_symlink():
        raise OSError("output directory must not be a link")
    output = output.resolve()
    if mount is not None:
        device = mount_device(mount)
        if not output.is_relative_to(mount.resolve()) or output == mount.resolve():
            raise OSError("output must be below the required volume")
        existing = next(p for p in (output, *output.parents) if p.exists())
        if existing.stat().st_dev != device:
            raise OSError("output device mismatch")
    return output


def execute(output, architecture, mount=None, resume=False):
    dev, cfg = load_development()
    seed = cfg["seeds"][0]
    if architecture not in cfg["architectures"]:
        raise ValueError("unknown architecture")
    mount = None if mount is None else mount.absolute()
    output = resolve_output(output, mount)
    if resume:
        if not output.is_dir():
            raise FileNotFoundError("no run to resume")
    else:
        output.mkdir(parents=True, exist_ok=False)
    with chdir(output):
        device = output.stat().st_dev
        run = Path(".")

        def resources(path):
            if mount is not None and mount_device(mount) != device:
                raise OSError("development volume changed")
            if path.stat().st_dev != device:
                raise OSError("output device changed")
            return reference.measure_resources(path)

        dev.measure_resources = resources
        blocked = dev.resource_violations(cfg, resources(run), 0)
        if blocked:
            raise RuntimeError(blocked)
        saved = resume_pointer(run) if resume else None
        if resume and (run / "run.json").exists():
            result = json.loads((run / "run.json").read_text())
            if result.get("status") == "complete":
                raise FileExistsError("completed smoke run")
        if (run / "cancel").exists():
            raise RuntimeError("cancellation marker present")
        return dev.train(
            cfg,
            run,
            architecture=architecture,
            seed=seed,
            resume_from=saved,
            cancel_file=run / "cancel",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--architecture", choices=reference.ARCHITECTURES, required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-mount", type=Path, metavar="VOLUME")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    reference.torch.set_num_interop_threads(1)
    report = execute(args.output, args.architecture, args.require_mount, args.resume)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "status",
                    "transitions",
                    "parameters_changed",
                    "interruption_reason",
                    "weights_sha256",
                )
            }
        )
    )
    return 0 if report["status"] == "complete" and report["parameters_changed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
