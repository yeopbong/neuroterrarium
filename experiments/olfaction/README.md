# Bilateral food-cue probe

This optional experiment adds 135 antennal receptor neurons as input sites on the complete FlyWire v783 graph. It monitors four projection neurons and uses the standard motor readout. The application, cache and trained policies stay unchanged.

From the repository root, use an environment with NeuroTerrarium 0.1.1 installed and the standard data cache prepared.

```sh
python experiments/olfaction/probe.py --check --data-dir data
python experiments/olfaction/probe.py --run --data-dir data --output olfaction-results
python -m pytest -q experiments/olfaction/test_olfaction.py
```

The tests need the project's test extra. To guard a removable output disk, add `--require-mount` with its mount point and choose an output directory on that volume. The probe can run offline. It checks the complete cache, exact root IDs, side labels, signed connections and modified graph digest. Running the same command again verifies completed trials and resumes at a trial boundary. Main application snapshots are incompatible.

## Interpretation

Two neural input seeds share one geometry. Each seed runs 500 ms with food on either side in four conditions and one empty scene. The controls use an empty intervention, zero delivered chemical samples or blocked ORN transmission at synaptic arrival. All conditions keep the same injection mask, including the zero refractory duration of externally driven cells.

Both receptor classes receive independent stochastic input at 120 Hz times the local sample on their side. Observation indices 49 and 51 correspond to positive and negative lateral offsets. Positive yaw turns toward positive Y from heading zero. The 15 Hz tonic drive to DNa02 remains active. The gain and chemical field are engineering assumptions.

Each protocol directory contains `protocol.json`, 18 trial records and `result.json`. The `record` field holds the payload and `sha256` covers its canonical JSON. Compare PN spike counts, DNa02 responses and signed yaw separately. The positive control requires an intact versus disconnected PN count difference in every paired case. A change in movement alone cannot establish odor localization or improved foraging.

In the [recorded trials](result.json), both placements changed projection activity and motor output. Final yaw had the same sign for both placements and seeds. These trials do not demonstrate directional food seeking.

## Sources and license

[Semmelhack and Wang](https://doi.org/10.1038/nature07983) link Or42b/DM1 and Or92a/VA2 to low-concentration vinegar attraction. These associations guide class selection. [Gaudry et al.](https://doi.org/10.1038/nature11747) studied lateralized olfactory stimulation and bilateral projections. [Rayshubskiy et al.](https://doi.org/10.7554/eLife.102230.3) tested steering after broader olfactory stimulation.

The [configuration](config.json) identifies the v783 sources, individual cells and transformations. FlyWire connectivity, annotations, derived cell records and neural activity follow [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Please cite [Dorkenwald et al.](https://doi.org/10.1038/s41586-024-07558-y), [Schlegel et al.](https://doi.org/10.1038/s41586-024-07686-5) and [Shiu et al.](https://doi.org/10.1038/s41586-024-07763-9). The probe code uses the repository's [MIT license](../../LICENSE). See the [third-party notices](../../THIRD_PARTY_NOTICES.md).
