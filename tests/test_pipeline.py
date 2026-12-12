import asyncio
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from experiment.config import ARMS, STAGES, load_config
from experiment.pipeline import ROOT, execute
from experiment.report import build_report
from experiment.storage import ResponseCache, save_json


class PipelineTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.conf = load_config(ROOT / "experiment.example.json", ["tinker://mid/weights/t0",
                                "tinker://post/sampler_weights/t0", "example/base"])
        self.events = []
        events = self.events
        class FakeBackend:
            def __init__(self, settings):
                self.stage = "T0"

            async def open_arm(self, spec, *, resume_path=None):
                self.source = spec["source"]
                events.append(("open", self.source, resume_path))

            async def train_stage(self, rows, *, stage):
                events.append(("train", self.source, stage, len(rows)))
                self.stage = stage
                return {"examples": len(rows)}

            async def save_checkpoint(self, name):
                return {k: f"tinker://test/{folder}/{name}" for k, folder in
                        [("state_path", "weights"), ("sampler_path", "sampler_weights")]}

            async def open_sampler(self, spec, path=None):
                events.append(("sample-from", spec["source"], path))

            async def generate(self, messages, *, seed, assistant_prefix=""):
                events.append(("generate", seed))
                return "A"

            async def close(self, status="success"):
                pass
        self.backend = FakeBackend

    async def run_command(self, command, arms=ARMS, backend=None, stages=STAGES):
        with redirect_stdout(io.StringIO()):
            await execute(command, ROOT, self.out, self.conf, arms, stages,
                          ["eval1"], 1, backend_factory=backend or self.backend)

    async def test_three_arms_nine_checkpoints_and_cache(self):
        await self.run_command("run")
        self.assertEqual([e[-1] for e in self.events if e[0] == "train"], [525] * 6)
        self.assertEqual(len(list(self.out.glob("evaluations/*/*/*/summary.json"))), 9)
        for arm in ARMS:
            saved = json.loads((self.out / arm / "checkpoints.json").read_text())["checkpoints"]
            self.assertEqual(set(saved), set(STAGES))
            self.assertEqual(len({v["state_path"] for v in saved.values()}), 3)
        full = json.loads(next(self.out.glob("evaluations/*/comparison.json")).read_text())
        self.assertEqual(set(full["arms"]), set(ARMS))
        self.assertIn("eval1/ood", full["mid_minus_no_mid_recovery_pp"])
        with sqlite3.connect(next(self.out.glob("evaluations/*/*/*/*.sqlite"))) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM results").fetchone()[0], 8)
        before = list(self.events)
        await self.run_command("run")
        self.assertEqual(before, self.events)
        self.conf["training"]["batch_size"] += 1
        with self.assertRaisesRegex(ValueError, "differs"):
            await self.run_command("train")

    async def test_stage_boundary_recovery_uses_t1_optimizer(self):
        base = self.backend
        class Interrupted(base):
            async def train_stage(self, rows, *, stage):
                if stage == "T2":
                    raise RuntimeError("simulated interruption")
                return await super().train_stage(rows, stage=stage)
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            await self.run_command("train", [ARMS[0]], Interrupted)
        registry = self.out / ARMS[0] / "checkpoints.json"
        before = json.loads(registry.read_text())["checkpoints"]
        self.assertEqual(set(before), {"T0", "T1"})
        await self.run_command("train", [ARMS[0]])
        self.assertIn(("open", self.conf["models"][ARMS[0]]["source"], before["T1"]["state_path"]), self.events)
        self.assertEqual([e[2] for e in self.events if e[0] == "train"], ["T1", "T2"])

    async def test_response_cache_concurrency_and_persistence(self):
        path = self.out / "stage.sqlite"
        cache = ResponseCache(path)
        calls = []
        async def generate(messages, *, seed, assistant_prefix):
            calls.append(seed)
            await asyncio.sleep(0)
            return "reply"
        args = ("target", [{"role": "user", "content": "hello"}], generate)
        self.assertEqual(await asyncio.gather(*(cache.call(*args, seed=4) for _ in range(5))), ["reply"] * 5)
        await cache.close()
        cache = ResponseCache(path)
        await cache.call(*args, seed=4)
        await cache.call(*args, seed=5, assistant_prefix="Answer:")
        await cache.close()
        self.assertEqual(calls, [4, 5])

    def test_recovery_sign_and_zero_denominator(self):
        for arm, vals in zip(ARMS[:2], ((0.2, 0.8, 0.3), (0.2, 0.7, 0.6))):
            for stage, val in zip(STAGES, vals):
                save_json(self.out / arm / stage / "summary.json",
                          {"eval2": {"rates": {"test": val, "empty": None}}})
        report = build_report(self.out)
        self.assertEqual(report["arms"][ARMS[0]]["eval2/test"]["t1_minus_t2_recovery_pp"], 50)
        self.assertEqual(report["mid_minus_no_mid_recovery_pp"], {"eval2/test": 40})
