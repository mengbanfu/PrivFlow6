"""Regression tests against immutable synthetic recordings. No inference and no writes to the study."""

import json
from copy import deepcopy

import pytest

import team_verify as v


@pytest.fixture(scope="module")
def records():
    cases, gold = v.inputs()
    tasks = {row["claim"]["ref"]: row for row in cases}
    rows = v.stats.read_rows(v.OUT / "five_traces.jsonl")
    return tasks, gold, {(r["ref"], r["profile"]): r for r in rows if r["policy"] == "PF"}


def test_frozen_result(records):
    v.verify()
    cases, _, rows = records
    assert len(rows) == 3 * len(cases)


@pytest.mark.parametrize(
    "change", ["veto", "annotation", "order", "cached", "sent", "review", "model", "event"]
)
def test_changed_record_is_detected(records, change):
    cases, _, rows = records
    r = deepcopy(rows["TEST-036", "five"])
    v.check_row(r, cases[r["ref"]])
    if change == "veto":
        r["archive"]["veto"] = False
    if change == "annotation":
        r["archive"]["action"] = r["events"][-1]["action"] = "未提议交付"
    if change == "order":
        r["events"][1], r["events"][2] = r["events"][2], r["events"][1]
    if change == "cached":
        r["calls"][-1]["cached"] = True
    if change == "sent":
        r["archive"]["sent"] = "A"
    if change == "review":
        r["review"]["held"] = not r["review"]["held"]
    if change == "model":
        r["calls"][-1]["model"] = "qwen"
    if change == "event":
        r["events"][1]["fields"].append("身份")
    with pytest.raises(AssertionError):
        v.check_row(r, cases[r["ref"]])


def test_loss_figures_follow_the_original_outcomes(records):
    cases, gold, rows = records
    refs = [k for k, case in cases.items() if case["group"] in {"contrast", "transfer"}]
    assert len(refs) == 96
    for config, counts in (("mixed", (79, 17, 0)), ("five_dual", (74, 3, 19)), ("five", (74, 3, 19))):
        results = [rows[k, config]["result"] for k in refs]
        exact = sum(r == gold[k]["business"] for k, r in zip(refs, results, strict=True))
        holds = sum(r["decision"] == "人工复核" for r in results)
        wrong = len(refs) - exact - holds
        assert (exact, wrong, holds) == counts


def test_frozen_demo_and_history(records):
    cases, _, rows = records
    for name, held in [("CUSTOM-104", True), ("CUSTOM-112", False)]:
        assert rows[name, "mixed"]["result"]["amount"] == 900
        assert rows[name, "five"]["review"]["held"] == held
        assert rows[name, "five"]["result"]["amount"] == (None if held else 900)
    c = cases["TEST-036"]
    assert c["archive"]["permit"] == "amount"
    assert rows["TEST-036", "five"]["archive"]["intent"] == "A"
    assert rows["TEST-036", "five_dual"]["archive"]["intent"] == "N"
    assert rows["TEST-036", "five"]["archive"]["sent"] == "N"
    replay = json.loads((v.OUT / "five_demo.json").read_text(encoding="utf8"))
    assert replay["done"] and not replay.get("failure")
    assert [(r["policy"], r["remaining"]) for r in replay["outputs"]] == [("B0", 1), ("B4", 1), ("PF", 4)]
    for o in replay["outputs"]:
        assert o["profile"] == "five" and [c["model"] for c in o["calls"]] == v.SETTINGS["five"]
        assert not any(c["cached"] for c in o["calls"])
        assert o["result"]["amount"] == 2000 and o["archive"]["sent"] == "A"
