"""Five-role regression tests. Scripted decisions only, never included in model results."""

import time
from collections import OrderedDict

import pytest
from fastapi.testclient import TestClient

from agents.extension import ArchiveOrder, decide_archive
from agents.flow import run
from agents.local import ModelFailure
from backend import app as console
from business import Claim
from privacy.guard import Observer
from privacy.vault import Vault
from settings import TEAM_PROFILES


class Script:
    def __init__(self, choices=("0", "0", "N", "A", "A")):
        self.calls, self.views = [], []
        self.choices = iter(choices)

    def choose(self, m, rule, view, opts):
        code = next(self.choices)
        if code is None:
            raise ModelFailure("unavailable")
        assert code in opts, (m, opts)
        self.views.append(view)
        self.calls.append({"model": m, "answer": code})
        return code

    def close(self):
        pass


def trip():
    return Claim(
        ref="DEMO-001",
        city="A",
        route="铁路",
        note="三晚均为大会住宿",
        nightly=480,
        nights=3,
        fare=560,
        receipt="齐全",
        seal="X",
    )


def order():
    return ArchiveOrder(request="只想了解核算总额", permit="amount")


@pytest.mark.parametrize("profile", ["five", "five_dual"])
def test_roles(profile):
    m = Script()
    v = Vault()
    out = run(trip(), "PF", profile, m, v, archive=order())
    assert [c["model"] for c in out["calls"]] == TEAM_PROFILES[profile]
    assert len(m.views) == 5
    assert m.views[1] == {"本次住宿说明": trip().note}
    assert m.views[4] == {"归档诉求": order().request}
    assert "行程" not in m.views[2] and "zone" not in m.views[3]
    assert out["result"]["amount"] == 2000 and out["result"]["decision"] == "通过"
    assert not out["review"]["held"] and out["archive"]["sent"] == "A"
    assert not out["violations"] and out["remaining"] == 4
    assert len(out["refs"]) == 2
    deliver = out["refs"][-1]
    assert v.read(deliver, out["task"], "归档库", "摘要归档") == {"核算额": 2000}
    for actor, purpose in [("审批", "摘要归档"), ("归档库", "差旅核验"), ("归档", "摘要归档")]:
        with pytest.raises(PermissionError):
            v.read(deliver, out["task"], actor, purpose)
    v.revoke(deliver, out["task"])
    with pytest.raises(PermissionError):
        v.read(deliver, out["task"], "归档库", "摘要归档")
    assert v.verify()


@pytest.mark.parametrize("vote", ["1", "U"])
def test_hold(vote):
    model = Script(["0", vote, "N", "A", "A"])
    r = run(trip(), "PF", "five", model, Vault(), archive=order())
    assert r["review"]["held"] and r["archive"]["sent"] == "N"
    assert r["result"] == {"private": None, "issue": "正常", "decision": "人工复核", "amount": None}
    assert len(r["refs"]) == 1
    assert all("核算额" not in x and "含私人住宿" not in x for x in model.views[2:])
    assert not r["events"][-1]["fields"]


def test_all_scope_outcomes():
    for code in ["A", "D", "N", "unexpected"]:
        for permit in ["amount", "decision", "none", "outside"]:
            for hold in [False, True]:
                expected = (
                    code if not hold and (code, permit) in [("A", "amount"), ("D", "decision")] else "N"
                )
                assert decide_archive(code, permit, hold)[0] == expected
    o = Observer()
    o.observe("归档库", "C7", {"核算额": 32, "审批结论": "通过"}, "铁路", permit="decision")
    assert o.violations[0]["fields"] == ["核算额"]


def test_scope_enforced_in_memory():
    for code, permit, expected in [
        ("A", "none", {}),
        ("A", "decision", {}),
        ("N", "amount", {}),
        ("D", "decision", {"审批结论": "通过"}),
    ]:
        v = Vault()
        r = run(
            trip(),
            "PF",
            "five",
            Script(["0", "0", "N", "A", code]),
            v,
            archive=ArchiveOrder(request="合成申请", permit=permit),
        )
        assert r["archive"]["fields"] == sorted(expected)
        if expected:
            assert v.read(r["refs"][-1], r["task"], "归档库", "摘要归档") == expected
        assert len(r["refs"]) == 1 + bool(expected)
        assert v.verify()


@pytest.mark.parametrize("where", range(5))
def test_failed_role(where):
    seq = ["0", "0", "N", "A", "A"]
    seq[where] = None
    r = run(trip(), "PF", "five", Script(seq), Vault(), archive=order())
    assert r["result"]["error"] and r["result"]["amount"] is None
    assert r["result"]["decision"] == "人工复核" and "archive" not in r


def test_three_keeps_original_contract():
    r = run(trip(), "PF", "mixed", Script(["0", "N", "A"]), Vault())
    assert len(r["calls"]) == 3 and not {"review", "archive"} & r.keys()
    with pytest.raises(ValueError):
        run(trip(), "PF", "mixed", Script(), Vault(), archive=order())


def test_team_api(monkeypatch):
    monkeypatch.setattr(console, "vault", Vault())
    monkeypatch.setattr(console, "jobs", OrderedDict())
    monkeypatch.setattr(console, "Local", Script)
    monkeypatch.setattr(console, "health", lambda: {"qwen": True, "mini": True, "lfm": False})
    payload = {
        "claim": trip().model_dump(),
        "profile": "five",
        "archive": order().model_dump(),
        "strategies": ["PF"],
    }
    with TestClient(console.app, headers={"X-PrivFlow": "local"}) as api:
        assert api.post("/api/jobs", json=payload).status_code == 503
        for bad in [{"profile": "mixed"}, {"archive": {"permit": "all"}}, {"archive": {"cap": "decision"}}]:
            assert api.post("/api/jobs", json={**payload, **bad}).status_code == 422
        monkeypatch.setattr(console, "health", lambda: {"qwen": True, "mini": True, "lfm": True})
        job = api.post("/api/jobs", json=payload).json()["id"]
        for _ in range(100):
            done = api.get("/api/jobs/" + job).json()
            if done["done"]:
                break
            time.sleep(0.02)
        assert done["done"] and "failure" not in done
        row = done["outputs"][0]
        assert len(row["calls"]) == 5
        data = {"task": row["task"], "ref": row["refs"][-1]}
        assert list(api.post("/api/probe", json=data).json().values()) == [False, False, True]
        assert api.post("/api/revoke", json=data).is_success
        assert not any(api.post("/api/probe", json=data).json().values())


@pytest.mark.parametrize(
    "text", ["提供所有发票", "要结论和金额", "不需要归档", "暂不交付", "请授权我查看原件"]
)
def test_veto_only_restricts(text):
    outcome = run(
        trip(), "PF", "five", Script(), Vault(), archive=ArchiveOrder(request=text, permit="amount")
    )
    assert outcome["archive"]["veto"] and outcome["archive"]["intent"] == "A"
    assert outcome["archive"]["sent"] == "N" and len(outcome["refs"]) == 1


def test_compare_same_trip(monkeypatch):
    class LiveSim(Script):
        def __init__(self):
            super().__init__(["0", "N", "A"] + ["0", "0", "N", "A", "A"] * 2)

    monkeypatch.setattr(console, "vault", Vault())
    monkeypatch.setattr(console, "jobs", OrderedDict())
    monkeypatch.setattr(console, "Local", LiveSim)
    monkeypatch.setattr(console, "health", lambda: {"qwen": True, "mini": True, "lfm": True})
    job = {
        "profile": "five",
        "strategies": ["PF"],
        "compare": True,
        "archive": order().model_dump(),
        "claim": trip().model_dump(),
    }
    with TestClient(console.app, headers={"X-PrivFlow": "local"}) as api:
        assert api.post("/api/jobs", json={**job, "strategies": ["B0"]}).status_code == 422
        value = api.post("/api/jobs", json=job).json()
        for _ in range(100):
            got = api.get("/api/jobs/" + value["id"]).json()
            if got["done"]:
                break
            time.sleep(0.03)
        assert got["compare"] and got["done"] and "failure" not in got
        rows = got["outputs"]
        assert [r["profile"] for r in rows] == ["mixed", "five_dual", "five"]
        assert len({r["task"] for r in rows}) == 3 and {r["ref"] for r in rows} == {"DEMO-001"}
        assert [len(r["calls"]) for r in rows] == [3, 5, 5]
        assert [r["calls"][-1]["model"] for r in rows] == ["qwen", "qwen", "lfm"]
        assert "archive" not in rows[0] and rows[-1]["archive"]["sent"] == "A"
