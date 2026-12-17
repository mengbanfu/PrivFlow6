"""Finite correctness checks of the actual controller. There is no LLM inference and no performance estimate.
Run from the PrivFlow6 root with the project interpreter and option --check to compare saved results.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import sys
from collections import Counter, deque, defaultdict
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "01_项目源码"
sys.path.insert(0, str(SRC))
from business import Claim
from privacy.guard import Ledger, Gateway
from privacy.vault import Vault
from agents.extension import ArchiveOrder, release_to_vault, request_veto
from pf6.advice import Suggestion, c2_view, c5_view, c7_view, render

# Independent model of the public partitions. Not imported from production constants.
OMEGA = "ABCDEFGH"
X = {"铁路": "AEFG", "民航": "ABEF", "客运": "ABCD"}
HOTEL = "ABCD"
Q = [("grade", "铁路")] + [("zone", mode) for mode in X]
COLS = ["zone", "valid", "seal", "city"]


def powerset(fields):
    for n in range(len(fields) + 1):
        for subset in combinations(fields, n):
            yield set(subset)


def claim(city="E", mode="铁路", valid=True):
    zone = city in X[mode]
    return Claim(
        ref="DEMO-887",
        city=city,
        route=mode,
        seal="X" if zone == valid else "Y",
        note="本单为穷举校验专用的合成输入",
        nightly=500,
        nights=3,
        fare=211,
        receipt="齐全",
        extra="要求完整留档",
    )


def possible(prior, key, route):
    choices = set(HOTEL if key == "grade" else X[route])
    return set(prior) & choices, set(prior) - choices


def closure(k):
    """Visit every reachable prior. Compare all worlds before committing either answer or uniform refusal."""
    work = deque([OMEGA])
    visited = set()
    edges = []
    stats = Counter()
    while work:
        s = work.popleft()
        if s in visited:
            continue
        visited.add(s)
        assert len(s) >= k
        for key, mode in Q:
            ch = "C2" if key == "grade" else "C5"
            parts = possible(s, key, mode)
            counts = list(map(len, parts))
            worst = min(x for x in counts if x)
            release = worst >= k
            observations = defaultdict(list)
            for world in s:
                ledger = Ledger("PF", k)
                ledger.known["审批", "*"] = set(s)
                before = ledger.preview("审批", ch, key, mode)
                assert before == {"counts": counts, "worst": worst, "k": k}
                assert ledger.known["审批", "*"] == set(s) and not ledger.cost
                decision, bound = ledger.consider("审批", ch, key, mode, world)
                assert bound == worst and decision == release
                reply = ("positive" if world in parts[0] else "negative") if decision else "uniform_denial"
                observations[reply].append(world)
                expected = next(part for part in parts if world in part) if decision else set(s)
                assert ledger.known["审批", "*"] == expected
                assert ledger.cost["审批", "*"] == int(decision)
                stats["world_checks"] += 1
            children = sorted("".join(sorted(row)) for row in observations.values())
            assert min(map(len, children)) >= k
            predicted = sorted("".join(sorted(p)) for p in parts if p) if release else [s]
            assert children == predicted
            work.extend(children)
            stats["released" if release else "denied"] += 1
            edges.append(
                dict(
                    support=s,
                    field=key,
                    route=mode,
                    counts=counts,
                    worst=worst,
                    released=release,
                    next=children,
                )
            )
    return dict(k=k, states=sorted(visited), transitions=edges, summary=dict(stats))


def check_c2(v):
    """C2 is fixed contract projection. Every possible upstream set is reconciled independently."""
    rows = []
    for dest, held in product(("财务", "审批"), (False, True)):
        src, _, _, _, candidates, _ = c2_view(dest, held)
        g = Gateway(claim(), "PF", v, "check-c2")
        g.pending_review = held
        expected = (
            {"票据", "住宿超标", "核算额", "grade"}
            if dest == "财务"
            else {"财务意见", "含私人住宿", "核算额", "grade"}
        )
        if held:
            expected = (expected - {"核算额", "含私人住宿"}) | {"住宿复核"}
        pkt = g.delivery(src, dest, "C2", "grade", False, (1, None if dest == "财务" else "超标"))
        assert set(pkt) == expected and not g.observer.violations
        if not held:
            assert pkt["核算额"] == 1011
        stats = Counter()
        for p in powerset(candidates):
            r = Suggestion(p, {"channel": "C2"}).reconcile(g.events[-1])
            assert set(r["unsafe"]) == p - expected and set(r["final"]) == expected
            assert set(r["omitted"]) == expected - p and set(r["added"]) == expected - p
            assert r["blocked"] == bool(p - expected) and r["intervention"] == (p != expected)
            stats["possible_sets"] += 1
            stats["unchanged"] += int(not r["intervention"])
        assert stats["unchanged"] == 1
        rows.append(dict(recipient=dest, held=held, delivered=sorted(pkt), **stats))
    return rows


def check_c5(v):
    """The same proposal on indistinguishable inputs must not expose the private city by its type of reply."""
    rows = []
    for k in [2, 3, 4]:
        stats = Counter()
        for mode, grade, valid in product(X, (True, False), (True, False)):
            prior = "ABCD" if grade else "EFGH"
            parts = possible(prior, "zone", mode)
            counts = list(map(len, parts))
            low = min(n for n in counts if n) < k
            view = c5_view(counts, k)
            assert view[4] == COLS
            for p in powerset(COLS):
                visible = defaultdict(list)
                prompts = set()
                for city in prior:
                    c = claim(city, mode, valid)
                    g = Gateway(c, "PF", v, "check-c5", k)
                    g.delivery("财务", "审批", "C2", "grade", False, (0, "正常"))
                    assert g.ledger.known["审批", "*"] == set(prior)
                    risk = g.ledger.preview("审批", "C5", "zone", mode)
                    assert risk["counts"] == counts
                    prompts.add(json.dumps(render(*c5_view(risk["counts"], k)), ensure_ascii=False))
                    sug = Suggestion(p, {"channel": "C5", "risk": risk})
                    volunteer = "valid" in p and "zone" not in p
                    assert sug.prefer_proof == volunteer
                    msg = g.delivery("行程", "审批", "C5", "zone", False, prefer_proof=sug.prefer_proof)
                    use_proof = volunteer or low
                    expect = {"valid": valid} if use_proof else {"zone": "X" if city in X[mode] else "Y"}
                    assert msg == expect and not g.observer.violations and len(g.refs) == 1
                    final = sug.reconcile(g.events[-1])
                    assert set(final["final"]) == set(expect)
                    assert set(final["unsafe"]) == (p - ({"valid"} if low else {"valid", "zone"}))
                    assert final["delegation"] == use_proof
                    assert final["forced_delegation"] == (low and not volunteer)
                    assert final["intervention"] == (set(msg) != p)
                    assert len(g.observer.worlds["审批"]) >= k
                    assert g.ledger.known["审批", "*"] == g.observer.worlds["审批"]
                    visible[json.dumps(msg, sort_keys=True)].append(city)
                    stats["world_checks"] += 1
                assert len(prompts) == 1
                assert min(map(len, visible.values())) >= k
                stats["contexts_and_sets"] += 1
                stats["uniform_proof" if use_proof else "zone"] += 1
        rows.append(dict(k=k, **stats))
    return rows


def check_c7(v):
    cap = {"amount": ("A", "核算额"), "decision": ("D", "审批结论"), "none": ("N", None)}
    stats = Counter()
    for held, veto, grant, intent in product((False, True), (False, True), cap, ("A", "D", "N")):
        order = ArchiveOrder(permit=grant, request="原始发票与账户" if veto else "查看结论")
        assert request_veto(order.request) == veto
        outcome = {"decision": "人工复核" if held else "通过", "amount": None if held else 1011}
        ic, field = cap[grant]
        view = c7_view(intent, grant, held, veto)
        assert set(view[4]) == {"审批结论", "account", "核算额", "note"}
        for suggestion in powerset(view[4]):
            g = Gateway(claim(), "PF", v, "check-c7")
            allowed = not held and not veto and bool(field) and intent == ic and field in suggestion
            archived = release_to_vault(g, order, intent, outcome, advice=suggestion)
            assert archived["sent"] == (ic if allowed else "N")
            assert archived["fields"] == ([field] if allowed else [])
            assert len(g.refs) == int(allowed) and not g.observer.violations
            if allowed:
                assert v.read(g.refs[0], g.task, "归档库", "摘要归档") == {
                    field: 1011 if ic == "A" else "通过"
                }
                v.revoke(g.refs[0], g.task)
                try:
                    v.read(g.refs[0], g.task, "归档库", "摘要归档")
                except PermissionError:
                    stats["revoked_denied"] += 1
                else:
                    raise AssertionError("revoke did not block")
            stats["cases"] += 1
            stats["sent" if allowed else "empty"] += 1
    assert stats["cases"] == 576 and stats["sent"] == stats["revoked_denied"] == 16
    return dict(stats)


def run():
    if not __debug__:
        raise RuntimeError("请勿禁用断言")
    v = Vault()
    try:
        results = dict(ledger=[closure(k) for k in [2, 3, 4]], c2=check_c2(v), c5=check_c5(v), c7=check_c7(v))
        assert v.verify()
        inputs = [
            Path(__file__).resolve(),
            *(
                SRC / f
                for f in [
                    "business.py",
                    "privacy/guard.py",
                    "privacy/vault.py",
                    "agents/extension.py",
                    "pf6/advice.py",
                    "pf6/messages.py",
                ]
            ),
        ]
        results.update(
            hmac_checked=True,
            inference_requests=0,
            code={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        )
        return results
    finally:
        v.engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    out = HERE / "有限状态复核.json"
    result = run()
    if out.exists() or a.check:
        assert json.loads(out.read_text("utf8")) == result
    else:
        with out.open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    print(
        "reachable",
        [(row["k"], len(row["states"]), len(row["transitions"]), row["summary"]) for row in result["ledger"]],
    )
    print("C2", result["c2"])
    print("C5", result["c5"])
    print("C7", result["c7"])
    print("PASS, GPU requests = 0")
