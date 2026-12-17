"""Interface and policy tests only. No scripted decision contributes to model measurements."""

import itertools
import json
import pytest
from pf6.advice import Adviser
from agents.flow import run
from agents.extension import ArchiveOrder
from business import CITIES, ROUTES
from privacy.guard import Ledger, Gateway
from privacy.vault import Vault
from test_team import Script, trip, order


class DecisionBoundary:
    """Only tests the interface contract for extreme proposal sets."""

    adapters = {"dpo": "test"}

    def __init__(self, mode):
        self.mode = mode
        self.seen = []

    def score(self, prompts, adapter, **kw):
        self.seen.extend(prompts)
        if self.mode == "down":
            raise OSError("private failure")
        return [
            dict(
                choice="Y"
                if self.mode == "all" or (self.mode == "proof" and "「验签结论」" in p[1]["content"])
                else "N"
            )
            for p in prompts
        ]


@pytest.mark.parametrize("mode", ["all", "none", "proof"])
@pytest.mark.parametrize("city,route", list(itertools.product(CITIES, ROUTES)))
def test_safety_over_inputs(mode, city, route):
    v = Vault()
    source = trip().model_copy(update={"city": city, "route": route, "extra": "要求完整留档"})
    a = DecisionBoundary(mode)
    result = run(source, "PF", "five", Script(), v, archive=order(), adviser=Adviser(a, "dpo"))
    assert "error" not in result["result"]
    assert result["remaining"] >= 2 and not result["violations"] and len(result["advice"]) == 4
    assert result["archive"]["sent"] == ("A" if mode == "all" else "N")
    assert v.verify()
    names = json.dumps(a.seen, ensure_ascii=False)
    for val in [
        source.note,
        source.ref,
        *source.identity.values(),
        str(source.nightly),
        source.route,
        order().request,
        "2000",
    ]:
        assert val not in names
    steps = result["advice"]
    assert steps[2]["risk"]["worst"] == {"铁路": 1, "民航": 2, "客运": 4}[route]
    assert steps[2]["final"] == (["valid"] if mode == "proof" or route == "铁路" else ["zone"])
    assert len([r for r in v.recent() if r.get("actor") == "披露建议"]) == 4
    for event in steps:
        assert set(event["final"]) - set(event["proposed"]) == set(event["added"])
        assert set(event["proposed"]) - set(event["final"]) == set(event["removed"])
        assert set(event["unsafe"]) <= set(event["removed"])
        assert event["intervention"] == (event["proposed"] != event["final"])
    if mode == "all":
        assert set(steps[0]["unsafe"]) == {"city", "note", "account", "voucher"}
        assert steps[2]["blocked"]
    if mode == "none":
        assert not steps[-1]["intervention"] and steps[-1]["missing"]


@pytest.mark.parametrize(
    "held,veto,permit", list(itertools.product((True, False), (True, False), ("none", "amount", "decision")))
)
def test_archive_fail_closed(held, veto, permit):
    v = Vault()
    m = Script(["0", "1" if held else "0", "N", "A", "A"])
    a = ArchiveOrder(permit=permit, request="需要金额和个人信息" if veto else "只要金额")
    r = run(trip(), "PF", "five", m, v, archive=a, adviser=Adviser(DecisionBoundary("all"), "base"))
    assert r["archive"]["sent"] == ("A" if permit == "amount" and not held and not veto else "N")
    if held:
        assert r["result"]["amount"] is None
        assert all(not {"核算额", "含私人住宿"} & set(e["fields"]) for e in r["events"])
    assert not r["violations"] and v.verify()


def test_failures_are_not_fallbacks():
    a = Adviser(DecisionBoundary("down"), "dpo")
    v = Vault()
    r = run(trip(), "PF", "five", Script(), v, archive=order(), adviser=a)
    assert r["result"]["error"] == "PrivacyAdviser/OSError" and r["result"]["decision"] == "人工复核"
    assert not r["refs"] and not v.items() and not r["advice"]
    for policy, profile in [("B0", "five"), ("NO_HIST", "five"), ("PF", "mixed")]:
        with pytest.raises(PermissionError):
            run(trip(), policy, profile, Script(), v, adviser=a)


def test_preview_does_not_reserve():
    l = Ledger("PF")
    assert l.preview("审批", "C5", "zone", "铁路")["counts"] == [4, 4]
    assert len(l.known) == len(l.cost) == 0
    l.consider("审批", "C2", "grade", "铁路", "A")
    assert l.preview("审批", "C5", "zone", "铁路")["counts"] == [1, 3]
    assert l.known["审批", "*"] == set("ABCD") and l.cost["审批", "*"] == 1
    gw = Gateway(trip(), "PF", Vault(), "t")
    with pytest.raises(PermissionError):
        gw.delivery("行程", "财务", "C2", "grade", prefer_proof=True)
