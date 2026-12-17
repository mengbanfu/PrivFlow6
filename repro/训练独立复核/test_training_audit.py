"""用真实 smoke02 做只读集成验证。所有故障注入仅修改内存中的返回值。"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import Mock, patch

sys.dont_write_bytecode = True
import audit_training as audit
from checkpoint_reader import literal_metadata, read_adapter
import preference_replay as replay


class MathTests(unittest.TestCase):
    def test_chosen_n_and_sft(self):
        # 正确答案 N。策略从 (-1,-3) 到 (-3,-1)，beta=1/4，所以 margin 为 1。
        base = [-1, -3]
        p = [-3, -1]
        dpo = replay.metrics(p, base, "N", dict(beta=0.25, objective="dpo"))
        sft = replay.metrics(p, base, "N", dict(beta=0.25, objective="sft"))
        self.assertEqual((dpo["chosen_logp"], dpo["rejected_logp"]), (-1, -3))
        self.assertEqual((dpo["reference_chosen"], dpo["reference_rejected"]), (-3, -1))
        self.assertEqual((dpo["margin"], dpo["reward_accuracy"], dpo["pref_accuracy"]), (1, 1, 1))
        self.assertAlmostEqual(dpo["loss"], math.log1p(math.exp(-1)))
        self.assertEqual(sft["loss"], 1)
        self.assertEqual(sft["dpo_loss"], dpo["loss"])

    def test_ties_and_large_negative_margin(self):
        cfg = dict(beta=1, objective="dpo")
        for truth in ("Y", "N"):
            m = replay.metrics([-1, -1], [-1, -1], truth, cfg)
            self.assertEqual(m["reward_accuracy"], 0)
            self.assertEqual(m["pref_accuracy"], int(truth == "N"))
            self.assertEqual(m["loss"], math.log(2))
        self.assertEqual(replay.metrics([-1001, -1], [-1, -1], "Y", cfg)["loss"], 1000)

    def test_warmup_cosine_floor(self):
        cfg = dict(lr=3e-5, warmup_ratio=.06)
        for step, factor in [(1, 1 / 36), (36, 1), (318, .55), (600, .1)]:
            self.assertAlmostEqual(replay.learning_rate(cfg, step, 600), factor * cfg["lr"], places=15)

    def test_no_baseline_checkpoint_and_earliest_tie(self):
        values = [0.1, 0.8, 0.9, 0.7, 0.7]
        points = [dict(step=i, loss=x) for i, x in enumerate(values)]
        self.assertEqual([p["step"] for p in audit.improvements(points)], [1, 3])

    def test_reference_is_batch_specific(self):
        a = replay.Example("a", 99, "Y", 1, "t", 0)
        b = replay.Example("b", 99, "N", 1, "t", 0)
        batches = {"a|b": [[-1, -3], [-3, -1]], "b|a": [[-3, -1], [-3, -1]]}
        values = {"a": [-1, -3], "b": [-3, -1]}
        spec = dict(freeze_sha="F", initial=None, code={}, versions={})
        tag = dict(selection=["a|b", "b|a"], freeze="F", initial=None, code={}, versions={})
        cache = dict(batches=batches, values=values, checksum=replay.digest([values, batches]),
                     order=["Y+EOS", "N+EOS"], tag=replay.digest(tag))
        report = replay.verify_reference(cache, spec, [(1, [[a, b]]), (2, [[b, a]])], [])
        self.assertEqual(report["repeated_choice_flips"], 1)
        records = [dict(id=x, logp_Y=-3, logp_N=-1, ref_Y=-3, ref_N=-1) for x in "ba"]
        cfg = dict(beta=.1, objective="dpo")
        stats = replay.replay(records, [[b, a]], cache, cfg, True, "合成测试")
        self.assertEqual(stats["margin"], 0)
        records[1].update(ref_Y=-1, ref_N=-3)
        with self.assertRaisesRegex(ValueError, "参考值"):
            replay.replay(records, [[b, a]], cache, cfg, True, "首见错配")

    def test_illegal_json_or_probabilities(self):
        for data in ('{"x":NaN}', '{"x":Infinity}', '{"x":1e1000}', '{"x":1,"x":0}'):
            with self.assertRaises(ValueError):
                replay.loads(data)
        for x in ([0, 0], [-1, 1], [-1, float("-inf")], [True, -1]):
            with self.assertRaises(ValueError):
                replay.valid_pair(x, "非法分数")

    def test_metadata_is_not_executable(self):
        with self.assertRaisesRegex(ValueError, "不支持的元数据对象"):
            literal_metadata(b"\x80\x02cother_module\narbitrary_name\n.")

    def test_adapter_wrong_shape_nonfinite_or_zero_B(self):
        key = "tiny.lora_B.weight"
        meta = json.dumps({key: {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]}}).encode()
        for value, shape, why in [(0, (1, 1), "全零"), (float("nan"), (1, 1), "非有限"),
                                  (1.0, (2, 1), "形状")]:
            path = Mock()
            path.open.return_value = io.BytesIO(struct.pack("<Q", len(meta)) + meta + struct.pack("<f", value))
            with self.assertRaisesRegex(ValueError, why):
                read_adapter(path, {key: shape})

    def test_paths(self):
        for name in ("../smoke02", "D:/etc", "1_smoke", "测试", ".."):
            with self.assertRaises(ValueError):
                audit.name_of(name)
        for name in ("../report.json", "log.csv", "a/b.json", "x.py"):
            with self.assertRaises(ValueError):
                audit.report_path(name)


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.log = audit.HOME / "logs/smoke02"

    def test_complete_live_files(self):
        actual = audit.audit("smoke02")
        self.assertEqual(actual["status"], "PASS", actual.get("reason"))
        self.assertEqual(actual["resumed_at"], [1])
        self.assertEqual(actual["training"]["steps"], 3)
        self.assertEqual(actual["parameters"]["trainable"], 3211264)
        self.assertEqual(actual["artifacts"]["best"]["step"], 3)
        self.assertEqual(actual["reloads"][0]["changed_vs_base"], 0)
        self.assertEqual(actual["reloads"][0]["mismatch_choices"], 0)
        self.assertNotIn("torch", sys.modules)

    def test_no_summary_or_no_reload_never_passes(self):
        orig = Path.is_file
        for missing in ("summary.json", "reload.json"):
            with patch.object(Path, "is_file", new=lambda p: False if p.name == missing else orig(p)):
                self.assertEqual(audit.audit("smoke02")["status"], "INCOMPLETE")

    def test_invalid_label(self):
        row = replay.lines(audit.HOME / "datasets/P2/val.jsonl")[0]
        row["rejected"] = row["chosen"]
        with self.assertRaisesRegex(ValueError, "rejected"):
            replay.labeled(row)

    def test_bad_reference_checksum(self):
        cache = replay.read(self.log / "reference.json")
        cache["batches"][next(iter(cache["batches"]))][0][0] -= .2
        with patch.object(audit, "read", side_effect=lambda p: cache if p.name == "reference.json" else replay.read(p)):
            result = audit.audit("smoke02")
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("reference.checksum", result["reason"])

    def test_wrong_pair_order_and_metrics_detected(self):
        bad = [("training_pairs.jsonl", "顺序", lambda r: r["records"].reverse()),
               ("steps.jsonl", "loss", lambda r: r.update(loss=0)),
               ("steps.jsonl", "学习率", lambda r: r.update(learning_rate=0)),
               ("validation.jsonl", "margin", lambda r: r.update(margin=1))]
        for file, text, change in bad:
            def replace(path):
                rows = replay.lines(path)
                if path.name == file:
                    change(rows[0])
                return rows
            with self.subTest(file=file, field=text), patch.object(audit, "lines", side_effect=replace):
                result = audit.audit("smoke02")
                self.assertEqual(result["status"], "FAIL")
                self.assertIn(text, result["reason"])

    def test_reload_truth_and_decisions(self):
        spec = replay.read(self.log / "spec.json")
        summary = replay.read(self.log / "summary.json")
        cfg = spec["config"]
        samples = replay.corpus(audit.HOME, cfg, spec["freeze_sha"])
        _, _, _, val = replay.schedule(samples, cfg)
        cache = replay.read(self.log / "reference.json")
        chosen = replay.lines(self.log / "val_rows.jsonl")[-1]["records"]
        data = replay.read(self.log / "reload.json")
        data["records"][0]["current"]["choice"] = "N"
        with patch.object(audit, "read", return_value=data), self.assertRaisesRegex(ValueError, "choice"):
            audit.audit_reload(self.log / "reload.json", "smoke02", val, chosen, cache, summary, spec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
