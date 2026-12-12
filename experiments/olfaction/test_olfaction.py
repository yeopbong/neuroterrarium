"""Olfactory protocol, local observations and cross-profile safeguards."""

import json
import time

import numpy as np
import pytest

from experiments.olfaction import probe as odor
from neuroterrarium.neural import SparseBrain
from neuroterrarium.world import Obstacle


@pytest.fixture
def groups():
    return odor.cell_groups(odor.load_profile()["cells"])


def test_exact_mapping_and_side_evidence(groups):
    profile = odor.load_profile()
    roots = {row["index"]: row["root_id"] for row in profile["cells"]}
    assert len(roots) == 139 and all(type(r) is str and int(r) > 2**53 for r in roots.values())
    assert groups["DM1_lPN_left"].tolist() == [100454]
    assert roots[100454] == "720575940630770042"
    assert roots[7499] == "720575940609460491"
    assert groups["VA2_adPN_right"].tolist() == [7499]
    assert profile["connections"]["ORN_DM1/right/DM1_lPN/left"] == {"pairs": 33, "contacts": 1664}
    assert profile["data_license"] == "CC-BY-NC-4.0"
    assert profile["profile_identity"]["graph_digest"] != odor.EXPERIMENTAL_SHA


def test_profile_prevents_source_drift(tmp_path):
    path = tmp_path / "olfaction.json"
    cfg = odor.load_profile()
    cfg["cells"][0]["side"] = "right"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="checksum"):
        odor.load_profile(path)


@pytest.mark.parametrize("change", ["lossy_id", "duplicate_index", "unknown_side", "missing"])
def test_bad_registration(change):
    cells = odor.load_profile()["cells"]
    if change == "lossy_id":
        cells[0]["root_id"] = int(cells[0]["root_id"]) // 128 * 128
    elif change == "duplicate_index":
        cells[0]["index"] = cells[1]["index"]
    elif change == "unknown_side":
        cells[0]["side"] = "unknown"
    else:
        cells.pop()
    with pytest.raises(ValueError):
        odor.cell_groups(cells)


def test_odor_rates_and_locality(groups):
    left, right = (odor.scene(side).observe()[0] for side in ("left", "right"))
    assert left[49] == right[51] > right[49] == left[51]
    assert left[52] == right[52] == 0
    rates, counts, events = odor.Odor(40, groups).events(left)
    assert rates["ORN_DM1_left"] == pytest.approx(55, abs=1e-14, rel=0)
    assert rates["ORN_VA2_right"] == 45
    assert sum(counts.values()) == sum(map(len, events)) > 0
    assert all(len(row) == len(set(row)) for row in events)
    other = left.copy()
    other[[0, 32, 48, 50, 52, 54, 55, 56]] = 1
    assert odor.Odor(40, groups).events(other) == (rates, counts, events)
    occluded = odor.scene("left")
    occluded.obstacles = [Obstacle(40, 35)]
    assert not any(odor.Odor(40, groups).events(occluded.observe()[0])[2])


def test_independent_seed_and_disabled_consumption(groups):
    a, b = odor.Odor(53, groups), odor.Odor(53, groups)
    cue = odor.scene("right").observe()[0]
    assert a.events(cue)[2] != odor.Odor(54, groups).events(cue)[2]
    assert not any(b.events(odor.scene("none").observe()[0])[2])
    assert a.events(cue) == b.events(cue)
    with pytest.raises(ValueError):
        odor.Odor(53, dict(groups, ORN_DM1_left=groups["ORN_DM1_right"]))


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.001, 1.001])
def test_reject_invalid_chemical_sample(groups, value):
    observation = odor.scene("left").observe()[0]
    observation[49] = value
    with pytest.raises(ValueError, match="chemical sample"):
        odor.Odor(1, groups).events(observation)


def test_can_never_restore_a_main_profile_snapshot_as_trial(tmp_path):
    case = odor.PLAN[0]
    key = odor.digest(case)
    snapshot = {"schema": "neuroterrarium.snapshot.v1", "state": {}, "sha256": odor.digest({})}
    file = tmp_path / "case.json"
    file.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError):
        odor.load(file)
    odor.save(file, snapshot)
    with pytest.raises(ValueError, match="olfaction trial"):
        odor.validate_case(odor.load(file), key, case)
    with pytest.raises(ValueError, match="olfaction trial"):
        odor.validate_case(
            {
                "schema": "neuroterrarium.olfaction-trial.v1",
                "profile": odor.PROFILE,
                "protocol": "wrong",
                "case": list(case),
                "complete": True,
                "result": {},
            },
            key,
            case,
        )


def test_injection_site_identity_changes_snapshot_compatibility():
    a = SparseBrain(3, [0, 1], [1, 2], [10, 20], input_neurons=[0])
    b = SparseBrain(3, [0, 1], [1, 2], [10, 20], input_neurons=[0, 1])
    assert a.graph_digest != b.graph_digest
    with pytest.raises(ValueError, match="graph"):
        b.restore(a.snapshot())
    with pytest.raises(ValueError, match="graph"):
        a.restore(b.snapshot())


def test_corruption_and_partial_case(tmp_path):
    f = tmp_path / "case.json"
    key = odor.digest(odor.PLAN)
    doc = dict(
        schema="neuroterrarium.olfaction-trial.v1",
        profile=odor.PROFILE,
        protocol=key,
        case=list(odor.PLAN[0]),
        complete=False,
        result={},
    )
    odor.save(f, doc)
    with pytest.raises(ValueError, match="completed"):
        odor.validate_case(odor.load(f), key, odor.PLAN[0])
    f.write_bytes(f.read_bytes().replace(b"false", b"true"))
    with pytest.raises(ValueError, match="checksum"):
        odor.load(f)


def test_budget_refuses_expired_run():
    with pytest.raises(ValueError, match="time limit"):
        odor.check_budget(time.monotonic() - odor.LIMITS["wall_seconds"] - 1)


def test_missing_volume_never_creates_output(tmp_path):
    unavailable = tmp_path / "absent"
    with pytest.raises(ValueError, match="volume"):
        odor.validate_mount(unavailable, unavailable / "trial")
    assert not unavailable.exists()
