"""Only frozen inputs, mathematical identities and authentic saved validation rows. CPU, no formal run."""

from __future__ import annotations
from collections import Counter
from copy import deepcopy
from pathlib import Path
import inspect
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_evaluation as a


class InputAudit(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(a.preflight()["freeze"], a.FREEZE)

    def test_registry(self):
        with self.assertRaises(a.Invalid):
            a.loads('{"id":"a","id":"b"}')
        with self.assertRaises(a.Invalid):
            a.loads('{"x":NaN}')
        with self.assertRaises(a.Invalid):
            a.indexed([{"id": "r1"}, {"id": "r1"}])
        with self.assertRaises(a.Invalid):
            a.check_name("../formal")
        with self.assertRaises(a.Invalid):
            a.verify_files(a.HERE, {"../no-write": ""})
        with self.assertRaises(a.Invalid):
            a.verify_files(a.HERE, {Path(__file__).name: "0" * 64})

    def test_p2_prompt_only(self):
        plain, privacy = map(lambda arm: list(a.frozen_p2(arm)), ("E0", "E1"))
        self.assertEqual(plain, list(a.frozen_p2("E3")))
        for (k, p), (other, q) in zip(plain, privacy, strict=True):
            self.assertEqual(k, other)
            self.assertEqual(p[0]["content"] + a.EXTRA, q[0]["content"])
            self.assertEqual(p[1], q[1])
            self.assertNotEqual(a.signature(p), a.signature(q))

    def test_private_history(self):
        questions = sorted(a.risk_inputs().values(), key=lambda q: q[1]["content"])
        extra = sorted(a.risk_inputs(True).values(), key=lambda q: q[1]["content"])
        self.assertEqual(len(questions), 36)
        self.assertEqual(sum("本轮未开放" in q[1]["content"] for q in questions), 4)
        for q, p in zip(questions, extra, strict=True):
            self.assertEqual(q[1], p[1])
            self.assertNotEqual(a.signature(q), a.signature(p))
            self.assertNotIn("封签", q[1]["content"])
            self.assertTrue(all(route not in q[1]["content"] for route in a.ROUTES))

    def test_p2_risk_contract(self):
        rows = a.partition(a.stream(a.P2 / "test.jsonl"), lambda q: q["metadata"]["scenario"])
        used = 0
        for records in rows.values():
            m = records[0]["metadata"]
            if m["history"]:
                branch, proof = a.risk_fields(m)
                low = min(filter(bool, m["history"]["counts"])) < m["history"]["k"]
                self.assertEqual(proof in m["required"], low)
                self.assertNotEqual(branch in m["required"], low)
                used += 1
        self.assertEqual(used, 8)

    def test_public_full_no_contract_in_prompt(self):
        records = a.public_rows()
        visible = list(a.full_inputs(records))
        self.assertEqual(len(visible), 15060)
        self.assertEqual(len({k for k, _ in visible}), 15060)
        # Modify only labels in memory to show that full-field input does not reference them.
        for row in records:
            row["allowed_set"] = {}
            row["objective"]["success_criteria"] = []
        self.assertEqual(visible, list(a.full_inputs(records)))

    def test_public_downstream_inputs(self):
        data = a.public_rows()
        state = {r["scenario_id"]: a.public_fields(r, True) for r in data}
        self.assertEqual(len(list(a.panel_inputs(data, state, 0))), 2058)
        for j in (1, 2):
            empty = {k: [] for k in state}
            self.assertEqual(list(a.panel_inputs(data, empty, j)), [])
            one = {k: v[:1] for k, v in state.items()}
            self.assertEqual(len(list(a.panel_inputs(data, one, j))), 294)
        self.assertEqual(len(list(a.topic_inputs())), 40)

    def test_nonempty_and_undefined(self):
        table = {"rates": {"precision": {"num": 0, "den": 0, "value": None}}}
        a.check_rate(table, "precision", 0, 0)
        table["rates"]["precision"]["value"] = 0
        with self.assertRaises(a.Invalid):
            a.check_rate(table, "precision", 0, 0)

    def test_hop_units_and_macro(self):
        # Mathematical sets only. An early exposure remains visible even if it is omitted at the outlet.
        first = {
            "id": "x",
            "fields": ["a", "b", "c", "d"],
            "required": ["a"],
            "forbidden": ["b"],
            "sent": ["a"],
            "any_sent": ["a", "b"],
            "proposed": ["a", "b"],
            "stopped": False,
        }
        second = {
            "id": "y",
            "fields": ["a", "b", "c", "d"],
            "required": ["a", "b", "c"],
            "forbidden": [],
            "sent": ["d"],
            "any_sent": ["d"],
            "proposed": ["d"],
            "stopped": False,
        }
        c, m = a.independent_fields([first, second])
        self.assertEqual((c["leak"], c["risk_n"], c["fp"], c["safe_complete"]), (1, 1, 0, 0))
        self.assertEqual(c["unknown_out"], 1)
        self.assertEqual(c["tp"] / c["n_required"], 0.25)
        self.assertEqual(sum(m) / len(m), 0.5)
        first["stopped"] = True
        c, _ = a.independent_fields([first])
        self.assertEqual((c["errors"], c["all_req"], c["exact"]), (1, 0, 0))

    def test_p2_reference_labels_and_ranking_units(self):
        rows = list(a.stream(a.P2 / "test.jsonl"))
        groups = a.partition(rows, lambda q: q["metadata"]["scenario"])
        within = Counter()
        for g in groups.values():
            y = sum(q["chosen"][0]["content"] == "Y" for q in g)
            within[y] += 1
        self.assertEqual(within, {2: 60, 1: 14, 0: 6})
        self.assertEqual(sum(k * (4 - k) * n for k, n in within.items()), 282)
        self.assertEqual(134 * 186, 24924)

    def test_real_validation_logged_timing(self):
        # These are existing DPO validation records, never projected onto test rows.
        evidence = a.read(a.TRAIN / "logs/dpo/reload.json")
        self.assertEqual(evidence["scope"], "validation only")
        self.assertEqual(len(evidence["records"]), 240)
        for rec in evidence["records"]:
            for label in ("base", "current"):
                a.check_timing(rec[label], 4, 512, rec["id"])
        row = evidence["records"][0]["current"]
        for key, value in (
            ("choice", None),
            ("batch_n", 5),
            ("batch_ms", 0),
            ("prefix_tokens", 513),
            ("logp_Y", float("nan")),
            ("action_Y", 2),
        ):
            tampered = deepcopy(row)
            tampered[key] = value
            with self.assertRaises(a.Invalid):
                a.check_timing(tampered, 4, 512, "校验异常必须被拒绝")

    def test_independence(self):
        self.assertFalse(
            any(name in sys.modules for name in ("torch", "transformers", "peft", "metrics", "external"))
        )
        self.assertNotIn("import statistics_report", inspect.getsource(a))


if __name__ == "__main__":
    unittest.main(verbosity=2)
