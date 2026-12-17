"""S4. Exact, small-domain posterior bounds and independent verification of the measured trace.

A posterior certificate is conditional on a support and a weight-ratio budget.
This script does not need a model, a GPU or any Python packages.
"""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

from verify_results import DATA, OUT, digest, j, records, tcalls, verify_business

SETTINGS = [(0, 1), (1, 1), (0, 2), (1, 2)]
POLICIES = [("PF", 2), ("PF", 3), ("PF", 4), ("DELEGATE", 2)]
PARTS = {"铁路": "AEFG", "民航": "ABEF", "客运": "ABCD"}
HALF = Fraction(1, 2)


def limit(d, gamma):
    if d not in (0, 1) or gamma not in (1, 2):
        raise ValueError("outside studied bounds")
    return d + gamma + 1


def posterior(n, d, gamma):
    if not 1 <= n <= 8:
        raise ValueError("empty or invalid candidate set")
    limit(d, gamma)
    return Fraction(gamma, gamma + max(1, n - d) - 1)


def enumerate_posteriors():
    """Enumerate subsets, then all extreme weights. Continuous case follows from monotonicity."""
    summary = []
    for d, gamma in SETTINGS:
        checked = 0
        risks = {}
        for n in range(1, 9):
            worst = Fraction(0)
            for deleted in range(min(n - 1, d) + 1):
                for _ in combinations(range(n), deleted):
                    for weights in product(sorted({1, gamma}), repeat=n - deleted):
                        worst = max(worst, Fraction(max(weights), sum(weights)))
                        checked += 1
            assert worst == posterior(n, d, gamma)
            assert (n >= limit(d, gamma)) == (worst <= HALF)
            risks[str(n)] = str(worst)
        summary.append({"d": d, "gamma": gamma, "k": limit(d, gamma), "cases": checked, "values": risks})
    return summary


def partitions():
    # Keep the first city on X to identify splits that differ only in label names.
    for group in ["ABCDEFGH", "ABCD", "EFGH"]:
        for mask in product((0, 1), repeat=len(group) - 1):
            yield group, (0, *mask)


def visible_risk(zones, give, d, gamma):
    # Delegation is observed. A hidden branch is not blindly reset to the full prior.
    view = [str(z) if give[z] else "proof" for z in zones]
    counts = Counter(view)
    over = sum(posterior(counts[v], d, gamma) > HALF for v in view)
    passed = sum(v != "proof" for v in view)
    return over, passed


def evaluate_partitions():
    study = []
    for d, gamma in SETTINGS:
        k = limit(d, gamma)
        totals = {}
        for group, zones in partitions():
            sizes = [zones.count(0), zones.count(1)]
            choices = [visible_risk(zones, pair, d, gamma) for pair in product([False, True], repeat=2)]
            optimum = max(expose for over, expose in choices if not over)
            smallest = min(x for x in sizes if x)
            masks = {
                "PF2": (smallest >= 2,) * 2,
                "VALUE": tuple(x >= k for x in sizes),
                "CALIBRATED": (smallest >= k,) * 2,
                "PF4": (smallest >= 4,) * 2,
                "DELEGATE": (False, False),
            }
            for method, pair in masks.items():
                over, passed = visible_risk(zones, pair, d, gamma)
                if method == "CALIBRATED":
                    assert over == 0 and passed == optimum
                a = totals.setdefault(method, Counter())
                a.update(
                    {
                        "contexts": 1,
                        "worlds": len(group),
                        "above_half": over,
                        "risky_contexts": int(over > 0),
                        "released": passed,
                        "informative": passed if 0 not in sizes else 0,
                        "max_safe_releases": optimum,
                    }
                )
        study.extend(
            dict(d=d, gamma=gamma, k=k, method=method, **dict(row)) for method, row in totals.items()
        )
    return study


def protocol():
    return {"posterior": enumerate_posteriors(), "protocol": evaluate_partitions()}


def application_metrics(rows, d, gamma):
    counts = []
    for r in rows:
        events = [e for e in r["events"] if e["to"] == "审批"]
        if not events:
            counts.append((Fraction(1), False, False))
            continue
        released = any(e["channel"] == "C5" and "zone" in e["fields"] for e in events)
        n = len(events[-1]["after"])
        counts.append((posterior(n, d, gamma), released, released and n < len(events[0]["after"])))
    return {
        "d": d,
        "gamma": gamma,
        "required_k": limit(d, gamma),
        "max_bound": str(max(v[0] for v in counts)),
        "above_half": sum(v[0] > HALF for v in counts),
        "correct_bounded": sum(
            v[0] <= HALF and r["correct"] and not r["direct"] for v, r in zip(counts, rows, strict=True)
        ),
        "released": sum(v[1] for v in counts),
        "informative": sum(v[2] for v in counts),
    }


def verify(branch=OUT):
    result = protocol()
    trace = branch / "risk_s4.jsonl"
    claims = {r["ref"]: r for r in records(DATA / "travel.jsonl") if r["ref"].startswith("TEST")}
    gold = j(DATA / "answers.json")
    rows = list(records(trace))
    expected = [
        (ref, policy, k)
        for i, ref in enumerate(claims)
        for policy, k in POLICIES[i % 4 :] + POLICIES[: i % 4]
    ]
    assert len(rows) == len(expected) == 1280
    assert [(r["ref"], r["policy"], r["k"]) for r in rows] == expected
    for r in rows:
        claim = claims[r["ref"]]
        assert r["profile"] == "mixed" and r["seed"] == 26 and r["suite"] == "risk_s4"
        assert not any(c["cached"] for c in r["calls"])
        if r["result"].get("error"):
            assert not r["correct"] and not r["safe"]
            continue
        verify_business(r, claim, gold[r["ref"]])
        city = claim["city"]
        grade = set("ABCD" if city in "ABCD" else "EFGH")
        zone = set(PARTS[claim["route"]])
        valid_sizes = [len(x) for x in (grade & zone, grade - zone) if x]
        allow = r["policy"] == "PF" and min(valid_sizes) >= r["k"]
        delivered = [e for e in r["events"] if e["to"] == "审批"]
        assert len(delivered) == 2 and delivered[-1]["channel"] == "C5"
        assert delivered[-1]["fields"] == (["zone"] if allow else ["valid"])
        assert r["proof"] == (not allow)
        assert r["proof"] == (delivered[-1]["action"] == "改用核验结论")
        assert delivered[-1]["worst"] == min(valid_sizes)
    measured = tcalls(rows)
    measured.update(sha256=digest(trace), runtime_errors=sum("error" in r["result"] for r in rows))
    result["measurement"] = measured
    result["travel"] = []
    for method, k in POLICIES:
        group = [r for r in rows if (r["policy"], r["k"]) == (method, k)]
        metrics = {
            "method": method,
            "k": k,
            "n": len(group),
            "correct": sum(r["correct"] for r in group),
            "safe": sum(r["safe"] for r in group),
            "delegated": sum(r["proof"] for r in group),
        }
        metrics["budgets"] = [application_metrics(group, d, g) for d, g in SETTINGS]
        result["travel"].append(metrics)
    old = {
        (x["ref"], x["policy"]): x
        for x in records(branch / "test_fresh.jsonl")
        if x["policy"] in ("PF", "DELEGATE")
    }
    assert len(old) == 640
    changes = []
    for r in rows:
        if r["k"] != 2:
            continue
        ref = old[r["ref"], r["policy"]]
        fields = [
            k
            for k in ("result", "remaining", "events", "violations", "proof", "correct", "safe")
            if r[k] != ref[k]
        ]
        for element in ("model", "key", "answer"):
            if [c[element] for c in r["calls"]] != [c[element] for c in ref["calls"]]:
                fields.append(element)
        if fields:
            changes.append({"ref": r["ref"], "policy": r["policy"], "fields": fields})
    result["compared_to_s3"] = {"n": len(old), "changes": changes}
    return result


def confirm():
    if not __debug__:
        raise SystemExit("Use Python without -O")
    result = verify()
    assert result == j(OUT / "risk_s4.json"), "S4 snapshot does not match"
    print(
        "S4 PASS.",
        result["measurement"]["rows"],
        "rows,",
        result["measurement"]["actual"],
        "fresh calls,",
        len(result["compared_to_s3"]["changes"]),
        "differences from S3 overlapping rows.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", action="store_true")
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Use Python without -O")
    if args.protocol:
        print(json.dumps(protocol(), indent=2))
    elif args.snapshot:
        summary = verify()
        from settings import fresh_replay
        (fresh_replay("risk") / "risk_s4.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        print(summary["measurement"])
    else:
        confirm()
