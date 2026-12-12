# Curriculum smoke test

From the repository root, activate the project environment. Choose a fresh output directory for each run.

```sh
PYTHONPATH=src python -m pytest -q experiments/curriculum/test_curriculum.py
PYTHONPATH=src python experiments/curriculum/dev_ppo.py --architecture recurrent --output runs/recurrent
PYTHONPATH=src python experiments/curriculum/compare_dev.py --architecture recurrent --output runs/recurrent
```

Use `feedforward`, `recurrent` or `hybrid`. For external storage, pass `--require-mount VOLUME` with an output directory below that mount. Create a file named `cancel` in the run directory to stop after an update. Clear the marker before restarting with `--resume`. The trainer checks the configuration, source hashes and checkpoint files.

## Protocol

Each architecture uses seed 4721 with architecture-specific initialization and sampling streams. Four worlds collect 32,768 transitions in 64 PPO updates. The runner binds the curriculum and development evaluator in a separate instance of the package training module. It uses the original optimizer, action transform, recurrent state handling and audit format. These smoke runs have one seed each, no tuning or checkpoint selection, and no formal ranking.

At episode reset, the mix shifts at 15% and 50% of each world's budget. Initial maps emphasize short approaches. Later maps introduce wider bearings, food relocation, delayed occlusion, and paired moving disks with or without physical consequences. The six task probabilities and reward coefficients are in `smoke.json`. There is one finite ration. Potential shaping uses the distance to physical contact and the remaining fraction. It is disabled for relocation. Energy cost excludes the increase from consumed food.

Before and after optimization, deterministic policies run on the same four development seeds across all six tasks. A separate memory check holds the body still for six preview windows. At occlusion the complete observation must match for mirrored food positions. Both branches then act normally, one retaining state and the other clearing it once. Unreached recovery or intake times are `null`.

The comparison command verifies the run and both checkpoints, then prints the raw development episodes and paired summaries. No smoke checkpoint replaces a model in the application.
