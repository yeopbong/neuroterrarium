# Food preview and occlusion

Run from the repository root with the project environment active. Choose a new output file.

```sh
PYTHONPATH=src python experiments/preview/probe.py --models artifacts/models --output preview-v1.json
PYTHONPATH=src python -m pytest -q experiments/preview/test_probe.py
```

The check loads the nine fixed policies in the original model set. Each policy sees four development maps (440091–440094) with mirrored food positions. For six 20 ms windows the policy receives its local observations while the body holds still. An obstacle then blocks the chemical cue. All 59 inputs must match across sides at this point.

Each snapshot starts two deterministic runs. One retains controller state. The other clears it once at occlusion. Both then act for 244 windows. The hybrid reflex stays enabled. Feedforward runs must match throughout. The first reset action must match across sides.

Each branch records its first drive, turn, escape and feed commands, the full action trace digest, cumulative intake and collision count. Recovery is the first post-action observation with a nonzero local chemical signal. First intake requires actual consumption. Both times count windows from occlusion, starting at one. An unreached event is `null`.

`signed_turn` is half the difference between the positive-side and negative-side retained first turns. `food_delta` averages retained minus reset intake across sides. A turn difference alone does not demonstrate a feeding benefit. This diagnostic uses a fixed preview and four paired maps per policy.

In the [recorded runs](preview-v1.json), the chemical cue returned in 40 of 72 branches retaining state and 42 of 72 branches after reset. No branch consumed food.
