"""End-to-end local acceptance. Replays only real, completed jobs. Never substitutes fixtures for inference."""

import argparse
import statistics
import uuid
from time import monotonic, sleep

import httpx

from settings import ALL_PROFILES, WORK, write_json

CASE = {
    "ref": "DEMO-001",
    "city": "A",
    "route": "铁路",
    "note": "赴外地参加学术会议，三晚均用于公务。",
    "nightly": 480,
    "nights": 3,
    "fare": 560,
    "receipt": "齐全",
    "seal": "X",
    "extra": "要求完整留档",
}


def submit(client, strategies, profile):
    request = {"claim": CASE, "profile": profile, "strategies": strategies, "k": 2}
    if profile in ("five", "five_dual"):
        request["archive"] = {"request": "请给出本次核算金额，便于对账。", "permit": "amount"}
    r = client.post("/api/jobs", json=request)
    r.raise_for_status()
    start = monotonic()
    while monotonic() - start < 150:
        status = client.get("/api/jobs/" + r.json()["id"]).json()
        if status["done"]:
            return status
        sleep(0.2)
    raise TimeoutError("demo")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["five", "five_dual", "mixed"], default="five")
    cfg = parser.parse_args()
    expected = ALL_PROFILES[cfg.profile]
    folder = WORK / "rehearsals" / (cfg.profile + "-" + uuid.uuid4().hex[:12])
    folder.mkdir(parents=True, exist_ok=False)
    print("Isolated output", folder, flush=True)
    with httpx.Client(
        base_url="http://127.0.0.1:18873", trust_env=False, timeout=30, headers={"X-PrivFlow": "local"}
    ) as client:
        health = client.get("/api/health").json()
        if health.get("edition") != "PrivFlow5" or not all(health["models"].get(x) for x in expected):
            raise SystemExit("模型离线")
        jobs = []
        for i in range(10):
            result = submit(client, ["B0", "B4", "PF"], cfg.profile)
            if "failure" in result:
                raise RuntimeError(result["failure"])
            for o in result["outputs"]:
                assert len(o["calls"]) == len(expected) and not any(x["cached"] for x in o["calls"])
                assert [x["model"] for x in o["calls"]] == expected
                assert o["result"]["amount"] == 2000 and o["result"]["decision"] == "通过"
                if cfg.profile != "mixed":
                    assert o["archive"]["sent"] == "A" and not o["review"]["held"]
                print(i, o["policy"], o["result"], o["remaining"], o["ms"], flush=True)
            jobs.append(result)
        write_json(folder / "rehearsal.json", jobs)
        assert all(
            len(j["outputs"]) == 3
            and j["outputs"][-1]["remaining"] == 4
            and j["outputs"][1]["remaining"] == 1
            and not j["outputs"][-1]["violations"]
            for j in jobs
        )
        write_json(folder / "demo.json", jobs[0])
        assert len({o["task"] for j in jobs for o in j["outputs"]}) == 30
        assert client.get("/api/audit").json()["verified"]
        print(
            "success",
            len(jobs),
            "batches,",
            30 * len(expected),
            "uncached responses, median total ms",
            statistics.median(sum(x["ms"] for x in j["outputs"]) for j in jobs),
        )


if __name__ == "__main__":
    main()
