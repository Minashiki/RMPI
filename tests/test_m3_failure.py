#!/usr/bin/env python
"""train.py writes failure.json and exits non-zero on FloatingPointError."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
FPO = REPO / "third_party" / "fpo-control" / "manipulation_experiments"
DOCS = REPO / "Docs" / "response_matched_policy_improvement"
sys.path[:0] = [str(REPO), str(FPO), str(DOCS)]

from rmpi_square.sfg import NonFiniteError  # noqa: E402
import rmpi_square.train as train  # noqa: E402


@unittest.skipUnless(__import__("torch").cuda.is_available(), "CUDA required")
class TestTrainFailure(unittest.TestCase):
    def test_non_finite_writes_failure_and_exits(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            argv = [
                "train.py",
                "--config",
                str(REPO / "configs" / "m3_smoke.yaml"),
                "--method",
                "frozen",
                "--seed",
                "0",
                "--out",
                str(out),
            ]

            def boom(*args, **kwargs):
                raise NonFiniteError("critic_loss", "got nan")

            with mock.patch.object(sys, "argv", argv), mock.patch.object(train, "evaluate_policy", boom):
                with self.assertRaises(SystemExit) as ctx:
                    train.main()
            self.assertEqual(ctx.exception.code, 1)
            failure = json.loads((out / "failure.json").read_text())
            self.assertEqual(failure["reason"], "non_finite")
            self.assertEqual(failure["quantity"], "critic_loss")
            self.assertIn("env_steps", failure)
            self.assertIn("round", failure)
            self.assertFalse((out / "summary.json").exists())

    def test_other_exception_writes_failure_and_reraises(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            argv = [
                "train.py",
                "--config",
                str(REPO / "configs" / "m3_smoke.yaml"),
                "--method",
                "frozen",
                "--seed",
                "0",
                "--out",
                str(out),
            ]

            def boom(*args, **kwargs):
                raise RuntimeError("synthetic failure")

            with mock.patch.object(sys, "argv", argv), mock.patch.object(train, "evaluate_policy", boom):
                with self.assertRaises(RuntimeError):
                    train.main()
            failure = json.loads((out / "failure.json").read_text())
            self.assertEqual(failure["reason"], "RuntimeError")
            self.assertFalse((out / "summary.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
