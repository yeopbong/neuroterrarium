"""Small development regression tests."""

import json
import unittest

import numpy as np
import pytest
from neuroterrarium.controllers import Policy, weights_digest

from curriculum_dev import GAMMA, KINDS, SUPPLY, advance, make_scene, potential
from dev_ppo import HERE, load_development, mount_device, reference


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = reference.torch.get_num_threads()
    reference.torch.set_num_threads(1)
    yield
    reference.torch.set_num_threads(previous)


class Development(unittest.TestCase):
    def setUp(self):
        self.dev, self.cfg = load_development()

    def test_mount(self):
        with self.assertRaises(OSError):
            mount_device(HERE)

    def test_unchanged_reference(self):
        self.assertIsNot(reference.TaskEnv, self.dev.TaskEnv)
        self.assertEqual(reference.TaskEnv.__name__, "TaskEnv")
        self.assertEqual(
            self.dev.PPOTrainer.collect.__code__.co_code,
            reference.PPOTrainer.collect.__code__.co_code,
        )
        self.assertEqual(
            self.dev.PPOTrainer.update.__code__.co_code,
            reference.PPOTrainer.update.__code__.co_code,
        )
        self.assertIn("memory_probe.py", self.dev.behavior_source_digest())
        self.assertIs(self.dev.train.__globals__["TaskEnv"], self.dev.TaskEnv)

    def test_stage_and_resume(self):
        env = self.dev.TaskEnv(8891)
        self.assertEqual(env.world_steps_budget, 8192)
        for window, expected in [(0, 0), (1228, 0), (1229, 1), (4095, 1), (4096, 2)]:
            env.windows = window
            env.reset("hidden")
            self.assertEqual(expected, env.stage)
        for _ in range(5):
            env.step([0.0, 0.0, 0.0, 0.0])
        clone = self.dev.TaskEnv.restore(json.loads(json.dumps(env.snapshot())))
        a = env.step([0.2, 0.1, 0.0, 1.0])
        b = clone.step([0.2, 0.1, 0.0, 1.0])
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[1:], b[1:])
        self.assertEqual(len(env.world.obstacles), 1)
        bad = env.snapshot()
        bad["world_steps_budget"] -= 1
        with self.assertRaises(ValueError):
            self.dev.TaskEnv.restore(bad)

    def test_untrained_probe(self):
        for name in reference.ARCHITECTURES:
            policy = Policy(name, self.cfg["seeds"][0], self.cfg["hidden_size"])
            before = weights_digest(policy)
            summary = self.dev.evaluate_policy(
                policy, [self.cfg["dev_seeds"][0]], episode_steps=100
            )
            self.assertEqual(len(summary["episodes"]), 6)
            pair = summary["memory_probe"]["pairs"][0]
            self.assertEqual(
                pair["negative"]["reset"]["first_action"],
                pair["positive"]["reset"]["first_action"],
            )
            self.assertEqual(weights_digest(policy), before)
            self.assertTrue(policy.training)
            if name == "feedforward":
                self.assertEqual(pair["retained_signed_turn"], 0)
                self.assertEqual(pair["food_delta"], 0)
            self.assertTrue(np.isfinite(summary["mean_return"]))
            json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("scene", KINDS)
def test_static_hold_spin_and_conservation(scene):
    for turn in (0, 1):
        arena, events = make_scene(489811, 0, "dev", scene)
        for _ in range(110):
            _, reward, _, _ = advance(arena, events, [0, turn, 0, 1])
            assert reward < 0
            assert arena.bodies[0].food == 0
            assert arena.foods[0].amount == SUPPLY


def test_discounted_potential_and_food():
    arena, events = make_scene(489811, 0, "dev", "near")
    start = potential(arena, events)
    total = 0
    for index in range(170):
        contact = arena.observe()[0][52]
        _, _, _, parts = advance(arena, events, [0 if contact else 0.7, 0, 0, 1])
        total += GAMMA**index * parts[-1]
        assert arena.bodies[0].food + arena.foods[0].amount == pytest.approx(SUPPLY)
    assert arena.bodies[0].food > 0
    assert total == pytest.approx(GAMMA**170 * potential(arena, events) - start)


def test_training_resume_consistency(tmp_path):
    dev, cfg = load_development()
    direct = dev.PPOTrainer(cfg, "recurrent", 4721)
    direct.update(direct.collect(32))
    point = direct.save_checkpoint(tmp_path / "step")
    restored = dev.PPOTrainer.resume(point, cfg)
    a, b = direct.collect(32), restored.collect(32)
    for key in ("raw_action", "applied_action", "log_probability", "hidden", "reward"):
        assert reference.torch.equal(a[key], b[key])
    assert direct.update(a) == restored.update(b)
    assert weights_digest(direct.policy) == weights_digest(restored.policy)
    incompatible = cfg.copy()
    incompatible["gamma"] = 0.99
    with pytest.raises(ValueError, match="configuration or source"):
        dev.PPOTrainer.resume(point, incompatible)
