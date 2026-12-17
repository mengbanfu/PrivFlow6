"""Independent regression tests for observable decisions and auxiliary knowledge."""

from collections import Counter

from side_info import compute, priors


def test_coverage_and_bound():
    records, summary = compute()
    assert len(list(priors())) == 23
    assert len(records) == 69 * 7
    assert {x["n"] for x in summary["methods"]} == {192}
    assert summary["best_safe_releases"] == 114
    assert summary["per_route_safe"] == ["客运"]
    for row in records:
        prior = row["prior"]
        assert sorted("".join(row["classes"].values())) == sorted(prior)
        counts = Counter(row["observed"].values())
        assert set(row["singletons"]) == {c for c in prior if counts[row["observed"][c]] < 2}
        if row["method"] == "PF_KNOWN":
            assert min(counts.values()) >= 2
            assert row["exposed"] == row["upper_bound"]


def test_selection_and_prior_counterexample():
    data, _ = compute()
    rows = {r["method"]: r for r in data if r["prior"] == "ABC" and r["route"] == "民航"}
    assert rows["PF_COARSE"]["classes"] == {"X": "AB", "Y": "C"}
    assert rows["VALUE"]["classes"] == {"X": "AB", "核验一致": "C"}
    assert rows["PF_KNOWN"]["classes"] == {"核验一致": "ABC"}
    assert {c for c in rows["PF_KNOWN"]["observed"]} == set("ABC")
