"""Regression tests on read-only mode and the on-disk adapter. Never touch operator grants."""

from pathlib import Path
import json
import shutil
import pytest
from fastapi.testclient import TestClient
from backend import app as console
from privacy.vault import Vault
from pf6.service import verify_release, unavailable, HOME


def test_command_mode_has_no_write_side_effect(monkeypatch, tmp_path):
    monkeypatch.setattr(console, "WORK", tmp_path)
    monkeypatch.setattr(console, "vault", Vault())
    monkeypatch.setattr(console, "runtime", {})
    console.configure("read-only", [], {}, unavailable("只读"))
    with TestClient(console.app, headers={"X-PrivFlow": "local"}) as client:
        before = client.get("/api/audit").json()
        for route in ["jobs", "dual", "probe", "revoke", "integrity"]:
            r = client.post("/api/" + route, json={})
            assert r.status_code == 403 and "只读" in r.json()["detail"]
        after = client.get("/api/audit").json()
        assert before["log"] == after["log"] == [] and after["items"] == [] and after["verified"]
        assert client.get("/api/health").json()["profile"] == "read-only"
        assert not any(tmp_path.iterdir())
    with pytest.raises(ValueError):
        console.configure("read-only", [], {"E4": None}, {})


def test_release_files_and_missing_adapter(tmp_path):
    if not (HOME / "logs/dpo/reload.json").exists():
        pytest.skip("主权重独立复核尚未结束")
    folder, prompts, cases, expected, summary = verify_release()
    assert len(prompts) == len(cases) == 4 and expected == summary["best"]["sha256"]
    assert any(x["base"]["choice"] != x["current"]["choice"] for x in cases)
    with pytest.raises(FileNotFoundError, match="未找到"):
        verify_release(tmp_path)
    target = tmp_path / "adapter_model.safetensors"
    target.write_bytes(b"not a safetensors payload")
    with pytest.raises(ValueError, match="不一致"):
        verify_release(tmp_path)
    # Only a temporary test copy is changed. No ad hoc fallback to Base is acceptable.
    shutil.copyfile(folder / target.name, target)
    path = folder / "adapter_config.json"
    cfg = json.loads(path.read_text("utf8"))
    cfg["r"] += 1
    (tmp_path / path.name).write_text(json.dumps(cfg), encoding="utf8")
    with pytest.raises(ValueError, match="参数"):
        verify_release(tmp_path)
