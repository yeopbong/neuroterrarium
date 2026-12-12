"""Control cases on the same world and observation schema as the experiment."""

import numpy as np
import probe
import pytest
import torch
from neuroterrarium.controllers import Policy, weights_digest
from neuroterrarium.world import RADIUS, World


class Diagnostic:
    """Neutral hold or a fixed two-turn path selected by the preview cue."""

    def __init__(self, sign=0):
        self.step = 0
        self.sign = sign
        self.last = {"reflex_triggered": False}

    def act(self, observation):
        i = self.step
        self.step += 1
        if not self.sign:
            return np.array([0, 0, 0, 1])
        if i < 5:
            return np.array([0, self.sign, 0, 0])
        if i < 55:
            return np.array([1, 0, 0, 1])
        if i < 62:
            return np.array([0, -self.sign, 0, 1])
        return np.array([int(i < 99), 0, 0, 1])


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("seed", probe.SEEDS)
def test_matched_pair_and_controls(seed):
    p = Policy("recurrent", 761)
    negative, positive = (probe.preview(p, seed, side) for side in (-1, 1))
    probe.check_match(negative, positive)
    for side, prepared in [(-1, negative), (1, positive)]:
        snapshot, _, history, obs = prepared
        arena = World.restore(snapshot)
        assert arena.step == 6
        assert np.array_equal(obs, arena.observe()[0].astype(np.float32))
        assert not obs[48:53].any()
        assert obs[0] > 0
        food = arena.foods[0]
        assert side * (food.y - arena.bodies[0].y) > 0
        assert food.x - 40 > 1.2 + RADIUS
        assert not arena.visible([40, 28], [food.x, food.y])
        assert history.shape == (6, 59)
        assert np.all(history[:, 55:] == 0)
        sign = int(np.sign(history[0, 49] - history[0, 51]))
        eaten = probe.follow(arena, Diagnostic(sign), obs)
        assert 0 < eaten["recovery_window"] < eaten["first_intake_window"]
        assert eaten["food"] == pytest.approx(0.5)
        idle = probe.follow(World.restore(snapshot), Diagnostic(), obs, windows=20)
        assert idle["first_intake_window"] is None
        assert idle["recovery_window"] is None
        assert idle["food"] == 0
    positive[3][55] = 1
    with pytest.raises(ValueError, match="at occlusion"):
        probe.check_match(negative, positive)


@pytest.mark.parametrize("architecture", ["feedforward", "recurrent", "hybrid"])
def test_memory_controls_and_fixed_weights(architecture):
    p = Policy(architecture, 761).eval()
    before = weights_digest(p)
    result = probe.pair(p, probe.SEEDS[0])
    assert weights_digest(p) == before
    a, b = result["negative"], result["positive"]
    assert a["reset"]["first_action"] == b["reset"]["first_action"]
    if architecture == "feedforward":
        assert a["reset"] == a["retain"]
        assert b["reset"] == b["retain"]
    else:
        assert a["reset"]["actions_sha256"] != a["retain"]["actions_sha256"]


def test_invalid_model_set(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="model-set manifest"):
        probe.run(tmp_path)
