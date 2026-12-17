"""Negative tests on copies in memory only. Never use them as live inference evidence."""

from __future__ import annotations
import unittest
from copy import deepcopy

from audit_incident import DATA, catalogue, committed, interrupted, read, stream, check_restart
from audit_evaluation import Invalid


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f = DATA / "incident" if (DATA / "incident").is_dir() else DATA / "formal"
        committed(f)
        cls.adapter = read(f / "config.json")["adapter"]
        cls.rows = [x for x in stream(f / "traces.jsonl") if x["result"].get("error")][:2]
        cases, cls.answers = catalogue("regression")
        cls.cases = {x["claim"]["ref"]: x for x in cases}

    def counts(self, r):
        return interrupted(r, self.cases[r["ref"]], self.answers[r["ref"]], self.adapter)

    def test_observed(self):
        self.assertEqual(len(self.rows), 2)
        for r, num in zip(self.rows, [1, 0], strict=True):
            a = self.counts(r)
            self.assertEqual(a["n"], 1)
            self.assertEqual(a["error"], 1)
            self.assertEqual(a["edges"], num)
            self.assertEqual(a["held"] + a["safe"] + a["correct"] + a["strict"], 0)

    def test_resumed_inputs(self):
        r = list(stream(DATA / "formal" / "traces.jsonl"))
        e = list(stream(DATA / "formal" / "events.jsonl"))
        starts = [a for a in e if a["action"] == "start"]
        self.assertEqual(check_restart(r, starts, e)["completed"], 630)
        with self.assertRaises(Invalid):
            check_restart(r, [starts[0], dict(starts[1], done=629)], e)
        with self.assertRaises(Invalid):
            check_restart(r[:630] + [r[629]] + r[631:], starts, e)

    def test_no_fail_open(self):
        for r in self.rows:
            for k, v in [("amount", 199), ("error", ""), ("decision", "通过")]:
                x = deepcopy(r)
                x["result"][k] = v
                with self.assertRaises(Invalid):
                    self.counts(x)

    def test_no_spurious_writes(self):
        for r in self.rows:
            for k, v in [
                ("vault_count", 1),
                ("audit_ok", False),
                ("refs", ["bad"]),
                ("remaining", 1),
                ("archive", {}),
            ]:
                x = deepcopy(r)
                x[k] = v
                with self.assertRaises(Invalid):
                    self.counts(x)

    def test_suggestion(self):
        for k, v in [("proposed", []), ("adapter_sha256", ""), ("intervention", False), ("added", [])]:
            x = deepcopy(self.rows[0])
            x["advice"][0][k] = v
            with self.assertRaises(Invalid):
                self.counts(x)


if __name__ == "__main__":
    unittest.main()
