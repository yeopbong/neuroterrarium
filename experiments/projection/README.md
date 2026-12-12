# Visual expansion and matched controls

Run from the repository root in the installed Python environment with the full v783 cache prepared. Use a new output directory on a volume with at least 10 GiB free.

```sh
python experiments/projection/probe.py --check --data-dir data --output projection-run
python experiments/projection/probe.py --run --data-dir data --output projection-run
python experiments/projection/probe.py --verify --data-dir data --output projection-run
```

The [protocol](protocol.json) pairs two encoders across three development seeds and four visual stimuli. Each run starts from rest. Both arms use the same neural input streams, complete graph, tonic drive, motor filter and body. Subsequent observations depend on that body's actions.

The application uses the largest positive change among 16 projection bins. The candidate caps it at the positive change in their sum. Each multiplies the result by 200 Hz and injects events at LC4 and LPLC2. This engineering filter can suppress apparent expansion during turns. Approaching a stationary object can still produce input, and a shrinking object can mask a growing one.

In these [recorded trials](summary.json), all 12 original runs crossed the surge threshold at the command window, before any stimulus motion could be seen. With the new filter, the three expanding shadows crossed after 80, 60 and 40 simulated milliseconds. None of the nine control scenes reached threshold. These short trials cannot establish biological selectivity.

`--verify` checks [source and episode digests](progress.json), replays the recorded actions and recomputes the summaries. To repeat the neural computation use `--run` with a new directory. An interrupted run can resume at episode boundaries with the same arguments. Place a file named `cancel` in its output directory to stop.

Neural activity and mixed trajectories retain [FlyWire attribution and CC BY-NC 4.0 terms](../../docs/data.md).
