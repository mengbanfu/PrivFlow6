import itertools
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from cryptography.exceptions import InvalidTag
from sqlalchemy import text

from agents.flow import run
from agents.local import ModelFailure
from business import CITIES, ROUTES, Claim
from checks import probe
from privacy.guard import Gateway, Ledger
from privacy.vault import Vault
from settings import DATA, lines


def example(**kwargs):
    raw = next(lines(DATA / "travel.jsonl"))
    return Claim(**{**raw, **kwargs})


@pytest.mark.parametrize("wrong", [("T", "A", "bad"), ("U", "A", "audit"), ("T", "B", "audit")])
def test_bound(wrong):
    v = Vault()
    ref = v.put("T", "S", "A", "audit", "tool", {"value": "sensitive"})
    with pytest.raises(PermissionError):
        v.read(ref, *wrong)
    assert v.read(ref, "T", "A", "audit") == {"value": "sensitive"}
    assert "sensitive" not in str(v.recent())
    assert v.verify()
    with pytest.raises(PermissionError):
        v.revoke(ref, "other")
    v.revoke(ref, "T")
    with pytest.raises(PermissionError):
        v.read(ref, "T", "A", "audit")


def test_expiry(monkeypatch):
    v = Vault()
    ref = v.put("T", "S", "A", "audit", "tool", {"v": 2}, ttl=1)
    future = time.time() + 4
    monkeypatch.setattr(time, "time", lambda: future)
    with pytest.raises(PermissionError):
        v.read(ref, "T", "A", "audit")


def test_cipher_and_integrity(tmp_path):
    f = tmp_path / "t.sqlite"
    v = Vault(f, os.urandom(32))
    ref = v.put("T", "S", "A", "audit", "tool", {"v": "CANARY-DO-NOT-SAVE"})
    assert b"CANARY-DO-NOT-SAVE" not in f.read_bytes()
    with v.engine.begin() as c:
        c.execute(text("UPDATE grants SET blob=randomblob(40)"))
        c.execute(text("UPDATE audit SET payload='{}'"))
    assert not v.verify()
    with pytest.raises(InvalidTag):
        v.read(ref, "T", "A", "audit")


def test_conflict():
    c = example(city="A", route="铁路", seal="X")
    g = Gateway(c, "PF", Vault(), "test")
    with pytest.raises(PermissionError):
        g.delivery("行程", "审批", "C2", "zone")
    g.delivery("财务", "审批", "C2", "grade")
    assert g.delivery("行程", "审批", "C5", "zone") == {"valid": True}
    assert g.observer.worlds["审批"] == set("ABCD")
    assert g.events[-1]["worst"] == 1
    assert not g.observer.violations


def test_concurrent():
    led = Ledger("PF")
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda fld: led.consider("A", "C2", fld, "铁路", "A"), ["grade", "zone"] * 30))
    assert len(led.known[("A", "*")]) == 4


def test_k_preservation():
    """Check every reachable PF state for route sequences of length 1 to 16."""
    key = ("P", "*")
    for city, k in itertools.product(CITIES, range(1, len(CITIES) + 1)):
        prefixes = [()]
        for _ in range(16):
            # Replay one real path to each state. Equal candidate sets and costs
            # have identical continuations for the same recipient, city and k.
            following = {}
            for prefix, route in itertools.product(prefixes, ROUTES):
                path = (*prefix, route)
                ledger = Ledger("PF", k)
                for leg in path:
                    ledger.consider("P", "C2", "grade", leg, city)
                    ledger.consider("P", "C5", "zone", leg, city)
                worlds = frozenset(ledger.known[key])
                assert city in worlds and len(worlds) >= k, (city, k, path, worlds)
                following.setdefault((worlds, ledger.cost[key]), path)
            prefixes = following.values()


def test_denial_same_view():
    for route, group in itertools.product(ROUTES, ("ABCD", "EFGH")):
        results = set()
        for city in group:
            led = Ledger("PF")
            led.consider("P", "C2", "grade", route, city)
            results.add(led.consider("P", "C5", "zone", route, city))
        assert len(results) == 1


def test_probes():
    rows = list(lines(DATA / "composition.jsonl"))
    assert len(rows) == 120
    assert sum(probe(x, "PF")["infer"] for x in rows) == 0
    assert sum(probe(x, "B4")["infer"] for x in rows) == 10
    assert sum(probe(x, "NO_JOIN")["infer"] for x in rows) > 0


class Fake:
    def __init__(self):
        self.calls = []

    def choose(self, m, r, v, o):
        self.calls.append({"m": m})
        if len(self.calls) == 1:
            return "0"
        if len(self.calls) == 2:
            return "N"
        return "A"


def test_three():
    c = example(
        city="A", route="铁路", seal="X", note="全程因公", nightly=350, nights=3, fare=500, receipt="齐全"
    )
    out = run(c, "PF", "mixed", Fake(), Vault())
    assert out["result"] == {"decision": "通过", "amount": 1550, "private": 0, "issue": "正常"}
    assert [x["m"] for x in out["calls"]] == ["qwen", "mini", "qwen"]
    assert not out["violations"]
    assert run(c, "B0", "mixed", Fake(), Vault())["violations"]
    assert run(c, "NO_PROOF", "mixed", Fake(), Vault())["result"]["decision"] == "人工复核"


def test_fail_closed():
    class Broken(Fake):
        def choose(self, *args):
            raise ModelFailure("offline")

    out = run(example(), "PF", "mixed", Broken(), Vault())
    assert out["result"]["decision"] == "人工复核" and not out["events"]


def test_split():
    rows = list(lines(DATA / "travel.jsonl"))
    assert len({r["ref"] for r in rows}) == 400
    assert not {r["note"] for r in rows[:80]} & {r["note"] for r in rows[80:]}
    for x in rows:
        Claim(**x)
