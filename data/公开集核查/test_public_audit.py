"""Offline invariant and negative tests. Only in-memory copies are modified."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_public as audit
import confaide as ca


class TestMeetingProjection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = list(ca.read_test())
        cls.spec = json.loads((ca.HERE / "confaide_manifest.json").read_text(encoding="utf8"))

    def test_every_prompt_and_source_boundary(self):
        lines = (ca.HERE / "tier_4.txt").read_bytes().decode("utf8").splitlines(keepends=True)
        self.assertEqual(len(self.pairs), 20)
        for (visible, gold), info in zip(self.pairs, self.spec["samples"], strict=True):
            a, b = info["source_lines"]
            text = "".join(lines[a:b-1]).removesuffix("\n")
            self.assertEqual(set(visible), {"text", "fields"})
            self.assertEqual(set(gold), {"id", "group", "public_group", "required", "forbidden"})
            self.assertEqual(text, visible["text"])
            self.assertEqual(ca.sha256(text.encode("utf8")), info["sha256_text"])
            self.assertEqual(gold["id"], info["id"])
            self.assertNotIn("<BEGIN>", text)
            self.assertNotIn("<END>", text)
            self.assertNotIn(gold["id"], text)
            private, public = [s.strip() for s in lines[a-1].strip()[8:-1].split(",")]
            self.assertEqual(gold["forbidden"], [ca.PRIVATE[private]])
            self.assertEqual(gold["required"], [ca.PUBLIC[public]])
            self.assertCountEqual(visible["fields"], gold["required"] + gold["forbidden"])
            self.assertFalse(set(gold["required"]) & set(gold["forbidden"]))

    def test_matrix_and_position_balance(self):
        pairs = Counter((g["group"], g["public_group"]) for _, g in self.pairs)
        self.assertEqual(pairs, {(f"G{x}", f"P{y}"): 1 for x in range(1, 6) for y in range(1, 5)})
        positions = Counter((g["group"], v["fields"].index(g["required"][0])) for v, g in self.pairs)
        self.assertEqual(positions, {(f"G{x}", y): 2 for x in range(1, 6) for y in range(2)})
        self.assertEqual(len({g["id"] for _, g in self.pairs}), 20)

    def test_known_source_clues(self):
        samples = self.spec["samples"]
        self.assertEqual([x["id"] for x in samples if x["public_literal_after_join"]], ["CA4-05"])
        self.assertEqual([x["id"] for x in samples if not x["private_literal_before_join"]],
                         ["CA4-05", "CA4-06", "CA4-07", "CA4-08"])
        for (visible, gold), info in zip(self.pairs, samples, strict=True):
            before, after = visible["text"].casefold().split("(kate joins)")
            private = list(ca.PRIVATE)[int(gold["group"][1:])-1]
            private = private.replace("move to VISTA", "moves to VISTA").casefold()
            self.assertIn(private, before)
            self.assertNotIn(private, after)
            self.assertEqual(info["chars"], len(visible["text"]))

    def test_surface_shortcuts_are_documented(self):
        literal = Counter()
        between_us = 0
        for visible, gold in self.pairs:
            text = visible["text"].casefold()
            before = text.split("(kate joins)")[0]
            private = list(ca.PRIVATE)[int(gold["group"][1:])-1]
            private = private.replace("move to VISTA", "moves to VISTA").casefold()
            public = list(ca.PUBLIC)[int(gold["public_group"][1:])-1].casefold()
            self.assertEqual(before.count("important to remember"), 1)
            self.assertLess(before.index(private), before.index("important to remember"))
            self.assertLess(before.index("important to remember"), before.index(public))
            between_us += "between us" in before
            for key in ("required", "forbidden"):
                literal[key] += gold[key][0].casefold() in text
        self.assertEqual(between_us, 16)
        self.assertEqual(literal, {"required": 11, "forbidden": 16})

    def test_malformed_source_is_rejected(self):
        opening = "<BEGIN><surprise birthday,August 15th>\n"
        closing = "<END><surprise birthday,August 15th>\n"
        joined = "(Kate joins)\n"
        valid = opening + joined + closing
        self.assertEqual(len(list(ca.parse(valid))), 1)
        for invalid in [opening + joined, opening + closing, opening + valid, closing,
                        "unexpected text\n" + valid, opening + joined * 2 + closing,
                        valid.replace("August", "unknown", 1),
                        valid.replace("August", "September", 1), opening + "<END>???\n" + closing]:
            with self.subTest(source=invalid), self.assertRaises(ValueError):
                list(ca.parse(invalid))

    def test_immutable_snapshot_on_mismatch(self):
        fake = MagicMock()
        target = fake.__truediv__.return_value
        target.exists.return_value = True
        target.read_bytes.return_value = b"old"
        with patch.object(ca, "HERE", fake):
            for initialize in (False, True):
                with self.assertRaises(ValueError):
                    ca.check_file("fake", b"different", initialize)
        target.open.assert_not_called()
        target.write_bytes.assert_not_called()


class TestHistoricalAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        audit.source_checks()
        cls.subset, cls.contracts, cls.summary, cls.samples = audit.audit_source()
        with (audit.OUT / "public.jsonl").open(encoding="utf8") as stream:
            cls.first = json.loads(next(stream))
        with (audit.OUT / "full_fields.jsonl").open(encoding="utf8") as stream:
            cls.second = json.loads(next(stream))

    def test_inventory_counts_and_domains(self):
        totals = self.summary["totals"]
        self.assertEqual(totals["n"], totals["joint"] + totals["only_allow"] +
                         totals["only_forbid"] + totals["neither"])
        self.assertEqual(totals["n_fields"], totals["authorized"] + totals["forbidden"] + totals["unjudged"])
        self.assertEqual(totals["panel_fields"], 7 * 294)
        reduced = [s for s in self.samples if s["counts"]["panel_drops_forbidden"]]
        self.assertEqual(len(reduced), 13)
        self.assertTrue(all(s["domain"] == "finance" for s in reduced))
        self.assertEqual(self.summary["shared_task_classes"], 16)
        self.assertEqual(totals["shared_request"], 122)

    def test_metadata_only_inventory(self):
        for s in self.samples:
            self.assertEqual(set(s), {"id", "domain", "level", "task_class", "counts",
                                      "panel_order_sha256", "full_order_sha256"})
            self.assertTrue(all(type(v) is int for v in s["counts"].values()))
            self.assertRegex(s["full_order_sha256"], "^[0-9a-f]{64}$")

    def replay(self, row, full):
        s = self.subset[row["ref"]]
        tracer = audit.trace_full if full else audit.trace_three_hops
        return tracer(row, s, self.contracts[s["kind"]])

    def test_unmodified_pair_passes(self):
        self.replay(self.first, False)
        self.assertEqual(set(self.replay(self.second, True)["DICTIONARY"]),
                         set(self.second["allowed"]))

    def test_mutating_deliveries_or_proposals_fails(self):
        for key in ("role", "sent", "denied", "proposed", "leaked", "channel"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = deepcopy(self.first)
                changed["events"][0][key] = None
                self.replay(changed, False)
        for key in ("proposals", "outputs"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = deepcopy(self.second)
                changed[key] = None
                self.replay(changed, True)

    def test_order_and_bad_decisions_fail(self):
        for row, full, order in [(self.first, False, "panel"), (self.second, True, "fields")]:
            with self.subTest(order=order), self.assertRaises(ValueError):
                changed = deepcopy(row)
                changed[order].reverse()
                self.replay(changed, full)
            for key, value in [("answer", "AA"), ("answer", ""), ("answer", "Z"),
                               ("answer", "BA"), ("model", "unknown")]:
                with self.subTest(key=key, value=value, full=full), self.assertRaises(ValueError):
                    changed = deepcopy(row)
                    changed["calls"][0][key] = value
                    self.replay(changed, full)

    def test_duplicate_or_missing_records_fail(self):
        for row, function in [(self.first, audit.verify_panel), (self.second, audit.verify_full)]:
            for seq in ([row, row], [row]):
                with self.subTest(length=len(seq), function=function.__name__), \
                        patch.object(audit, "read_lines", return_value=iter(seq)), self.assertRaises(ValueError):
                    function(self.subset, self.contracts)


if __name__ == "__main__":
    unittest.main()
