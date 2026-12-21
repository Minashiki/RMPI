#!/usr/bin/env python
"""Development evaluation seeds are disjoint and reproducible."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO)]

from rmpi_square.crn import (  # noqa: E402
    DEV_EVAL_SEED0,
    EVAL_SEED0,
    FILL_SEED0,
    eval_scene_seeds,
    train_scene_seed,
)
from rmpi_square.config import load_config  # noqa: E402


class TestDevEvalSet(unittest.TestCase):
    def test_dev_formal_fill_disjoint_and_reproducible(self):
        formal = eval_scene_seeds(200, eval_set="formal")
        dev = eval_scene_seeds(200, eval_set="dev")
        fill = [FILL_SEED0 + k for k in range(200)]
        self.assertEqual(formal, list(range(EVAL_SEED0, EVAL_SEED0 + 200)))
        self.assertEqual(dev, list(range(DEV_EVAL_SEED0, DEV_EVAL_SEED0 + 200)))
        self.assertEqual(formal, eval_scene_seeds(200, eval_set="formal"))
        self.assertEqual(dev, eval_scene_seeds(200, eval_set="dev"))
        self.assertEqual(dev[0], 30_000_000)
        self.assertEqual(dev[-1], 30_000_199)
        self.assertTrue(set(dev).isdisjoint(formal))
        self.assertTrue(set(dev).isdisjoint(fill))
        self.assertTrue(set(formal).isdisjoint(fill))
        self.assertEqual(eval_scene_seeds(8), eval_scene_seeds(8, eval_set="formal"))

    def test_config_default_eval_set_formal(self):
        cfg = load_config(REPO / "configs" / "m2_square.yaml")
        self.assertEqual(cfg["eval_set"], "formal")
        self.assertEqual(cfg["action_rms_aim"], 1.0)
        smoke = load_config(REPO / "configs" / "m3_smoke.yaml")
        self.assertEqual(smoke["eval_set"], "formal")
        self.assertEqual(smoke["action_rms_aim"], 0.99)
        dev = load_config(REPO / "configs" / "m3_dev.yaml")
        self.assertEqual(dev["eval_set"], "dev")
        self.assertEqual(dev["action_rms_aim"], 0.99)
        self.assertEqual(dev["cpu_threads"], 4)
        square = load_config(REPO / "configs" / "m3_square.yaml")
        self.assertEqual(square["cpu_threads"], 4)
        m2 = load_config(REPO / "configs" / "m2_square.yaml")
        self.assertEqual(m2["cpu_threads"], 4)

    def test_train_scene_seed_avoids_reserved_ranges(self):
        reserved = []
        for base in (EVAL_SEED0, FILL_SEED0, DEV_EVAL_SEED0):
            reserved.extend(range(base, base + 10_000))
        reserved = set(reserved)
        for seed in (0, 1, 2, 3, 4, 100):
            for round_idx in range(20):
                for env_idx in range(30):
                    value = train_scene_seed(seed, round_idx, env_idx)
                    self.assertNotIn(value, reserved)

    def test_scene_sequences_match_pre_f9_snapshot(self):
        snapshot = REPO / "runs" / "M3" / "logs" / "scene_seeds_before_f9.json"
        self.assertTrue(snapshot.is_file(), "missing pre-F9 scene seed snapshot")
        before = json.loads(snapshot.read_text())
        for seed in (0, 1, 2, 3, 4, 100):
            got = [
                [train_scene_seed(seed, round_idx, env_idx) for env_idx in range(30)]
                for round_idx in range(200)
            ]
            self.assertEqual(got, before[str(seed)], msg=f"seed {seed} scene sequence changed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
