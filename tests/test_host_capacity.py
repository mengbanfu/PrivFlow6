"""Read actual local memory status, then check the warning policy at its numeric boundaries."""

import sys

import pytest
from fastapi.testclient import TestClient

from backend import app as console
from host_capacity import advisory, read_headroom


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PerformanceInfo")
def test_local_observation():
    commit, free = read_headroom()
    assert commit >= 0 and free >= 0


def test_advice_thresholds_are_advisory():
    assert advisory(None) == ""
    assert advisory((12288, 8192), loading=True) == ""
    assert "提交额度" in advisory((12287, 8192), loading=True)
    assert "物理内存" in advisory((12288, 8191), loading=True)
    assert not advisory((2048, 2048))
    assert "提交额度" in advisory((2047, 8000))
    assert "物理内存" in advisory((16000, 2047))


def test_local_recovery_api_and_no_hardware_inventory():
    from pathlib import Path
    import json

    record = Path(__file__).resolve().parents[1] / "results/回归与恢复/两轮计分.json"
    with TestClient(console.app, headers={"X-PrivFlow": "local"}) as api:
        r = api.get("/api/recovery")
        assert r.status_code == 200
        assert r.json() == (json.loads(record.read_text("utf8")) if record.is_file() else None)
        assert "capacity_advice" in api.get("/api/health").json()
        assert not api.get("/api/health").json()["serving"]
        assert api.post("/api/recovery", json={}).status_code != 200
