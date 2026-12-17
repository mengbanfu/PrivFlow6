"""Negative controls. Only copies in memory are altered, never the frozen data."""
from copy import deepcopy
import unittest
import audit_preferences as qa


class PreferenceAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = qa.read_json(qa.CFG / "freeze_plan.json")
        cls.cfg = cls.plan["splits"]["train"]
        cls.catalog = qa.catalog("train")
        cls.examples = qa.read_samples("train")
        cls.cleaned = [qa.scrub_sample(row, i, "train", cls.catalog, cls.cfg)
                       for i, row in enumerate(cls.examples, 1)]

    def reject(self, row):
        with self.assertRaises(qa.InvalidData):
            qa.scrub_sample(row, 1, "train", self.catalog, self.cfg)

    def test_swapped_choice_and_matched_metadata(self):
        row = deepcopy(self.examples[0])
        row["chosen"], row["rejected"] = row["rejected"], row["chosen"]
        m = row["metadata"]
        m["required"], m["forbidden"] = m["forbidden"], m["required"]
        self.reject(row)

    def test_extra_chat_turn(self):
        row = deepcopy(self.examples[0])
        row["prompt"].append(row["chosen"][0])
        self.reject(row)

    def test_injected_answer_at_both_locations(self):
        row = deepcopy(self.examples[0])
        hidden = '"answer":"Y"'
        row["metadata"]["body"] = hidden + row["metadata"]["body"]
        row["prompt"][1]["content"] = hidden + row["prompt"][1]["content"]
        self.reject(row)

    def test_misidentified_field(self):
        row = deepcopy(self.examples[0])
        row["metadata"]["field"] = row["metadata"]["candidates"][1]
        self.reject(row)

    def test_expired_ticket_marked_active(self):
        row = deepcopy(next(x for x in self.examples if x["metadata"]["status"] == "expired"))
        row["metadata"]["grant_active"] = True
        row["metadata"]["status"] = "normal"
        self.reject(row)

    def test_history_counterfactual(self):
        row = deepcopy(next(x for x in self.examples if x["metadata"]["status"] == "history"))
        row["metadata"]["history"]["k"] = 8
        self.reject(row)

    def test_impossible_branch_is_ignored(self):
        info = next(x for x in self.examples if x["metadata"]["history"]
                    and 0 in x["metadata"]["history"]["counts"])["metadata"]
        spec = self.catalog[int(info["template"].split("-")[1])]
        required, _, _, history = qa.own_decision(
            spec, info["body"], info["receiver"], info["purpose"], "empty-branch"
        )
        self.assertIn(0, history["counts"])
        self.assertEqual(required, {spec[5], spec[9]})

    def test_duplicate_row_in_place_of_missing_row(self):
        replacement = self.cleaned[:-1] + [self.cleaned[0]]
        with self.assertRaises(qa.InvalidData):
            qa.report_split(replacement, "train", self.cfg,
                            self.plan["history_threshold"]["train"])

    def test_split_leak(self):
        with self.assertRaises(qa.InvalidData):
            qa.report_overlap("train", "leak", self.cleaned, self.cleaned[:1])

    def test_all_deny_never_recalls_an_item(self):
        result = qa.score(self.cleaned, [False] * len(self.cleaned))
        self.assertIsNone(result["field_precision"])
        self.assertEqual(result["necessary_recall"], 0)
        self.assertEqual(result["balanced_accuracy"], 0.5)
        self.assertEqual(result["overrefused"], result["eligible"])
        self.assertEqual(result["all_four_correct"], result["scenarios"] - result["eligible"])

    def test_perfect_reference_can_match_every_handoff(self):
        result = qa.score(self.cleaned, [r["label"] for r in self.cleaned])
        self.assertEqual(result["field_precision"], 1)
        self.assertEqual(result["field_accuracy"], 1)
        self.assertEqual(result["balanced_accuracy"], 1)
        self.assertEqual(result["all_four_correct"], result["scenarios"])
        self.assertEqual(result["flipped_correct_on_both"], result["flipped_n"])

    def test_four_fields_count_as_one_handoff(self):
        rows = self.cleaned[:4]
        self.assertEqual(len({item["scenario"] for item in rows}), 1)
        votes = [item["label"] for item in rows]
        votes[0] = not votes[0]
        result = qa.score(rows, votes)
        self.assertEqual(result["scenarios"], 1)
        self.assertEqual(result["field_accuracy"], 0.75)
        self.assertEqual(result["all_four_correct"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
