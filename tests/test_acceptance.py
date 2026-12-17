"""Security, model-failure and browser API contracts. Test doubles never enter the performance tables."""

import json
from time import sleep

import httpx
import pytest
from fastapi.testclient import TestClient
from test_protocol import Fake, example

from agents.local import Local, ModelFailure
from backend import app as console
from business import Claim
from privacy.guard import Gateway
from privacy.vault import Vault
from public_eval import panel, project
from settings import DATA, POLICIES, lines

HEAD = {"X-PrivFlow": "local"}


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(console, "vault", Vault())
    monkeypatch.setattr(console, "jobs", __import__("collections").OrderedDict())
    client = TestClient(console.app)
    yield client
    client.close()


def test_http(api, monkeypatch):
    raw = {"claim": example().model_dump(), "strategies": ["PF"]}
    assert api.post("/api/jobs", json=raw).status_code == 403
    assert (
        api.post("/api/jobs", json=raw, headers={**HEAD, "Origin": "http://other.invalid"}).status_code
        == 403
    )
    assert api.get("/api/audit", headers={"Host": "other.invalid"}).status_code == 400
    assert api.get("/api/export/unknown").status_code == 422
    for row in [
        dict(raw, strategies=["NONE"]),
        dict(raw, strategies=["PF", "PF"]),
        dict(raw, k=0),
        dict(raw, claim={**raw["claim"], "nightly": -40}),
        dict(raw, claim={**raw["claim"], "admin": True}),
    ]:
        assert api.post("/api/jobs", json=row, headers=HEAD).status_code == 422
    monkeypatch.setattr(console, "health", lambda: {"qwen": True, "mini": False})
    assert api.post("/api/jobs", json=raw, headers=HEAD).status_code == 503
    assert api.post("/api/integrity", json={}, headers=HEAD).json() == {"before": True, "after": False}


def test_risk_summary_only(api, monkeypatch, tmp_path):
    monkeypatch.setattr(console, "OUT", tmp_path)
    assert api.get("/api/risk").json() == {"travel": []}
    (tmp_path / "risk_s4.json").write_text(
        json.dumps({"travel": [{"n": 320}], "raw": "omitted"}), encoding="utf8"
    )
    assert api.get("/api/risk").json() == {"travel": [{"n": 320}]}


def test_job(api, monkeypatch):
    class TestModel(Fake):
        def close(self):
            pass

    monkeypatch.setattr(console, "health", lambda: {"qwen": True, "mini": True})
    monkeypatch.setattr(console, "Local", TestModel)
    raw = {"claim": example().model_dump(), "strategies": ["PF"]}
    jid = api.post("/api/jobs", json=raw, headers=HEAD).json()["id"]
    for _ in range(60):
        r = api.get("/api/jobs/" + jid).json()
        if r["done"]:
            break
        sleep(0.1)
    assert len(r["outputs"]) == 1
    assert r["outputs"][0]["result"]["decision"] == "通过"
    entry = api.get("/api/audit").json()["items"][0]
    data = {"task": entry["task"], "ref": entry["id"]}

    def probe():
        return api.post("/api/probe", json=data, headers=HEAD).json()

    assert list(probe().values()) == [False, False, True]
    assert api.post("/api/revoke", json=data, headers=HEAD).json()["revoked"]
    assert not any(probe().values())
    assert api.get("/api/audit").json()["verified"]
    assert raw["claim"]["note"] not in api.get("/api/jobs/" + jid).text


def test_malformed():
    model = Local()
    model.client.close()
    seen = []

    def fake(r):
        seen.append(r)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"choice":"x"}'}}]})

    model.client = httpx.Client(transport=httpx.MockTransport(fake))
    with pytest.raises(ModelFailure):
        model.choose("qwen", "test", {}, ["A", "B"])
    assert len(seen) == 2
    model.close()


def test_cross_task_and_context():
    v = Vault()
    c = example()
    for context in [(5, None), ("0", "重复"), (0, "正常"), {"fake": True}]:
        with pytest.raises(PermissionError):
            Gateway(c, "PF", v, "t").delivery("行程", "财务", "C2", "grade", False, context)
    with pytest.raises(PermissionError):
        Gateway(c, "PF", v, "t").delivery("审批", "财务", "C5", "grade")


def test_public_panels():
    public = [r for r in lines(DATA / "agentleak.jsonl") if len(r["agents"]) == 3]
    ids = json.loads((DATA / "public_ids.json").read_text(encoding="utf8"))
    assert len(public) == 294 and len(ids["joint"]) == 225
    for r in public:
        keys, use, risk = panel(r)
        assert use <= set(keys)
        assert not risk or risk & set(keys)
        for policy in POLICIES:
            assert project(r, set(keys), policy) <= set(keys)


def test_pair_invariance():
    # Enumerate equal public evidence pairs. City changes never alter the receiver view
    # when all released evidence is identical (not a guarantee for arbitrary raw text).
    for mode in ["铁路", "客运", "民航"]:
        for city in "ABCDEFGH":
            c = example(city=city, route=mode)
            g = Gateway(c, "PF", Vault(), "t")
            first = g.delivery("财务", "审批", "C2", "grade")
            second = g.delivery("行程", "审批", "C5", "zone")
            assert set(first) == {"grade"}
            assert set(second) == ({"valid"} if mode == "铁路" else {"zone"})
            assert len(g.observer.worlds["审批"]) >= 2
            g.vault.engine.dispose()


def test_full_oracle():
    answers = json.loads((DATA / "answers.json").read_text(encoding="utf8"))
    for row in lines(DATA / "travel.jsonl"):
        c = Claim(**row)
        gold = answers[c.ref]
        assert c.bill(gold["private"])["核算额"] == gold["amount"]
        assert (gold["decision"] == "退回") == (c.receipt == "票号重复" or not c.verified())
