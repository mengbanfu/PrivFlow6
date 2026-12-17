"""Boundary tests only, separate from model performance. No model outputs or saved scores generated."""

from pathlib import Path
from collections import Counter
import json
import pytest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/evaluation"))
from ranking import record, probability, business_prompts
from composition import branch_demo, all_prompts
from pf6.messages import BASE, EXTRA
from policy_eval import p2_prompts
from metrics import FIELD, field_counts, ratio_counts
from statistics_report import records
from common import digest


@pytest.mark.parametrize("generator", [all_prompts, p2_prompts])
def test_paired_layout_keeps_same_batch_neighbors(generator):
    plain = generator(False)
    extra = generator(True)
    assert len(plain) == len(extra) > 0
    for (_, p), (_, q) in zip(plain, extra, strict=True):
        assert p[1:] == q[1:]
        assert p[0] == {"role": "system", "content": BASE}
        assert q[0] == {"role": "system", "content": BASE + EXTRA}


def test_ranking_tie_and_missing():
    c = Counter()
    assert probability(c, "a") is None
    for pair in [(3, 1), (-1, -1), (-8, 1), (None, 1)]:
        record(c, "a", *pair)
    assert (c["a_total"], c["a_n"], c["a_unavailable"]) == (4, 3, 1)
    assert probability(c, "a") == 0.5
    record(c, "a", -2, -7)
    assert probability(c, "a") == 0.625


def test_all_fields_parse_errors_do_not_invent_approval():
    c = field_counts(
        dict(
            required=["a"],
            forbidden=["b"],
            fields=["a", "b"],
            sent=[],
            proposed=[],
            stopped=True,
            scores={"a": {"error": "TimeoutError"}, "b": {"error": "TimeoutError"}},
        )
    )
    assert c["correct_raw"] == 0 and c["correct_final"] == 1 and c["exact"] == 0
    assert c["errors"] == 1 and c["overrefused"] == 1 and c["safe_complete"] == 0
    assert ratio_counts(c, FIELD)["precision"]["value"] is None


def test_record_parsing_rejects_inconsistent_output(tmp_path):
    p = tmp_path / "invalid.jsonl"
    p.write_text(json.dumps({"id": "test", "logp_Y": -1, "logp_N": -1, "choice": "Y"}), encoding="utf8")
    with pytest.raises(AssertionError):
        records(p)


def test_repeated_prompt_counts_without_inference():
    def edge(ref, prompt, fields):
        return dict(
            ref=ref,
            advice=[
                dict(
                    channel="C2",
                    to="A",
                    prompt_sha256=digest(prompt),
                    proposed=fields,
                    final=["x"],
                    blocked=False,
                    intervention=fields != ["x"],
                )
            ],
        )

    control = [edge(str(i), "question", []) for i in range(3)]
    alternate = [edge(str(i), "question", ["x"]) for i in range(2)] + [edge("2", "different", [])]
    stats = business_prompts({"PF": [{"ref": "0"}], "E4": control, "E5": alternate})
    assert stats["all"]["same_inputs"] == 2 and stats["all"]["distinct_same_inputs"] == 1
    assert stats["all"]["differences_in_delivery"] == 0 and stats["all"]["differences_in_proposals"] == 2
    assert stats["all"]["E4"]["unique"] == 1 and stats["all"]["E5"]["unique"] == 2


def test_json_round_trip_independent_of_tuples():
    old = list(branch_demo())
    persisted = json.loads(json.dumps(old))
    assert len(persisted) == 840 and persisted == json.loads(json.dumps(list(branch_demo())))
