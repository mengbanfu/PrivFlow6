"""Cross-check S4 math and the deployed ledger. These tests never invoke a model."""

from collections import Counter
from fractions import Fraction
from itertools import product

import pytest

from privacy import guard
from risk_bounds import (
    SETTINGS,
    enumerate_posteriors,
    limit,
    partitions,
    posterior,
    visible_risk,
)


def test_bounded_prior_extremes():
    summary = enumerate_posteriors()
    assert len(summary) == 4
    assert sum(r["cases"] for r in summary) == 2863
    assert posterior(2, 0, 1) == Fraction(1, 2)
    assert posterior(2, 0, 2) == Fraction(2, 3)
    assert posterior(2, 1, 1) == 1
    assert posterior(3, 1, 2) == Fraction(2, 3)
    assert posterior(4, 1, 2) == Fraction(1, 2)
    for n in [0, 9]:
        with pytest.raises(ValueError):
            posterior(n, 0, 1)


def test_value_conditioned_denial_reveals_a_singleton():
    # City A gets the proof; receiving the proof singles it out.
    assert visible_risk((0, 1, 1, 1), (False, True), 0, 1) == (1, 3)
    assert visible_risk((0, 1, 1, 1), (False, False), 0, 1) == (0, 0)


@pytest.mark.parametrize("d,gamma", SETTINGS)
def test_deployed_policy_matches_exact_oracle_for_all_splits(monkeypatch, d, gamma):
    k = limit(d, gamma)
    contexts = worlds = 0
    for group, zones in partitions():
        x = {city for city, z in zip(group, zones, strict=True) if z == 0}

        def partition(field, route, x=x):
            return x

        # Inject only the hypothetical public partition, not an approval or a risk decision.
        monkeypatch.setattr(guard, "partition", partition)
        observed = []
        actions = []
        for city in group:
            ledger = guard.Ledger("PF", k)
            ledger.known["审批", "*"] = set(group)
            given, minimum = ledger.consider("审批", "C5", "zone", "铁路", city)
            actions.append((given, minimum))
            obs = ("X" if city in x else "Y") if given else "proof"
            observed.append(obs)
            assert city in ledger.known["审批", "*"]
        assert len(set(actions)) == 1
        sizes = Counter(observed)
        assert all(posterior(s, d, gamma) <= Fraction(1, 2) for s in sizes.values())
        choices = [visible_risk(zones, pair, d, gamma) for pair in product([False, True], repeat=2)]
        assert sum(z != "proof" for z in observed) == max(m for err, m in choices if not err)
        worlds += len(group)
        contexts += 1
    assert contexts == 144
    assert worlds == 1088
