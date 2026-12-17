"""S4 actual inference. Freeze the existing studies, write a separate trace, never reuse decisions."""

import hashlib
import json
import time

from agents.flow import run
from agents.local import Local, health
from business import Claim
from experiment import score
from privacy.vault import Vault
from settings import DATA, OUT, compact, lines

METHODS = [("PF", 2), ("PF", 3), ("PF", 4), ("DELEGATE", 2)]


def measure():
    data = json.loads((DATA / "manifest.json").read_text("utf8"))
    for filename, expected in data["sha256"].items():
        if hashlib.sha256((DATA / filename).read_bytes()).hexdigest() != expected:
            raise ValueError("data changed " + filename)
    claims = [Claim(**r) for r in lines(DATA / "travel.jsonl") if r["ref"].startswith("TEST")]
    gold = json.loads((DATA / "answers.json").read_text("utf8"))
    if len(claims) != 320:
        raise ValueError("incomplete test set")
    out = OUT / "risk_s4.jsonl"
    completed = set()
    if out.is_file():
        for r in lines(out):
            key = (r["ref"], r["policy"], r["k"])
            if key in completed or r["profile"] != "mixed" or r["seed"] != 26:
                raise ValueError("unexpected or duplicate S4 record")
            completed.add(key)
    if len(completed) == 1280:
        print("Complete S4 file exists. Use replicate.py s4 for an isolated new run.")
        return
    if not all(health().values()):
        raise RuntimeError("两种模型都必须先启动")
    engine = Local(cache=False, seed=26, temp=0)
    vault = Vault()
    start = time.monotonic()
    print("S4 start, prior rows", len(completed), flush=True)
    try:
        with out.open("a", encoding="utf8", buffering=1) as fp:
            for i, claim in enumerate(claims):
                offset = i % len(METHODS)
                for policy, k in METHODS[offset:] + METHODS[:offset]:
                    key = (claim.ref, policy, k)
                    if key in completed:
                        continue
                    row = run(claim, policy, "mixed", engine, vault, k=k)
                    row = score(row, gold[claim.ref])
                    row.update(seed=26, suite="risk_s4")
                    fp.write(compact(row) + "\n")
                    completed.add(key)
                    engine.calls.clear()
                    if row["result"].get("error"):
                        print("S4 retained unsuccessful row", key, row["result"]["error"], flush=True)
                        if not all(health().values()):
                            raise RuntimeError("模型暂不可用，记录已保留")
                if not (i + 1) % 10 or not i:
                    print(
                        "S4",
                        i + 1,
                        len(completed),
                        "elapsed",
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    finally:
        engine.close()
        vault.engine.dispose()


if __name__ == "__main__":
    measure()
