"""Run S3 or create an isolated experiment sandbox. Never append new results to primary runs."""

import argparse
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from settings import DATA, OUT, ROOT, WORK, lines, write_json

SRC = Path(__file__).resolve().parent
FOCAL = ["B4", "PF", "DELEGATE"]


def command(root, script, *args):
    print("Running", script, *args, flush=True)
    subprocess.run([sys.executable, "-u", str(root / SRC.name / script), *args], cwd=root, check=True)


def fresh_stats(folder):
    output = folder / OUT.name
    old = {
        (x["ref"], x["policy"]): x
        for x in lines(output / "test.jsonl")
        if x["profile"] == "mixed" and x["policy"] in FOCAL
    }
    new = list(lines(output / "test_fresh.jsonl"))
    assert len(new) == len(old) == 960
    assert {(x["ref"], x["policy"]) for x in new} == old.keys()
    changed = []
    summary = []
    totals = Counter()
    for r in new:
        assert r["profile"] == "mixed" and r["seed"] == 26
        assert not any(c["cached"] for c in r["calls"])
        x = old[r["ref"], r["policy"]]
        fields = [
            k
            for k in ["result", "remaining", "violations", "safe", "correct", "proof", "events"]
            if r[k] != x[k]
        ]
        for title in ["answer", "model", "key"]:
            if [c[title] for c in r["calls"]] != [c[title] for c in x["calls"]]:
                fields.append(title)
        if fields:
            changed.append({"ref": r["ref"], "policy": r["policy"], "different": fields})
        totals.update(fields)
    for policy in FOCAL:
        rs = [r for r in new if r["policy"] == policy]
        summary.append(
            {
                "policy": policy,
                "n": len(rs),
                "correct": sum(r["correct"] for r in rs),
                "leaks": sum(r["leak"] for r in rs),
                "safe": sum(r["safe"] for r in rs),
                "delegated": sum(r["proof"] for r in rs),
                "runtime_errors": sum(bool(r["result"].get("error")) for r in rs),
            }
        )
    obj = {
        "summary": summary,
        "measured": sum(len(r["calls"]) for r in new),
        "reused": 0,
        "changed": changed,
        "difference_counts": dict(totals),
    }
    print(summary, "differing records", len(changed))
    write_json(output / "fresh_comparison.json", obj)


def run_s3(folder):
    command(
        folder,
        "experiment.py",
        "test",
        "--fresh",
        "--profiles",
        "mixed",
        "--policies",
        *FOCAL,
        "--label",
        "_fresh",
    )
    fresh_stats(folder)


def create():
    name = time.strftime("%Y%m%d-%H%M%S") + "-" + str(time.time_ns() % 100000)
    box = WORK / "replications" / name
    box.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        SRC,
        box / SRC.name,
        ignore=shutil.ignore_patterns(
            "frontend", "tests", "__pycache__", ".pytest_cache", ".ruff_cache", ".hypothesis"
        ),
    )
    shutil.copytree(DATA, box / DATA.name)
    (box / OUT.name).mkdir()
    print("新实验目录", box, flush=True)
    return box


def study_s4():
    # The original S3 trace is used only for post-run comparison.
    box = create()
    shutil.copy2(OUT / "test_fresh.jsonl", box / OUT.name / "test_fresh.jsonl")
    command(box, "risk_study.py")
    command(box, "risk_bounds.py", "--snapshot")
    command(box, "risk_bounds.py")


def isolated(full):
    box = create()
    for script in ("checks.py", "side_info.py"):
        command(box, script)
    if not full:
        command(
            box,
            "experiment.py",
            "test",
            "--n",
            "3",
            "--profiles",
            "mixed",
            "--policies",
            *FOCAL,
            "--fresh",
            "--label",
            "_small",
        )
        rows = list(lines(box / OUT.name / "test_small.jsonl"))
        assert len(rows) == 9
        print("9 records", sum(len(x["calls"]) for x in rows), "actual calls")
        return
    command(box, "experiment.py", "dev", "--policies", "PF", "B4", "B1")
    command(box, "challenge.py", "--run")
    command(box, "system_run.py", "test", "latency", "public", "repeat")
    command(box, "field_study.py", "--run")
    command(box, "analysis_pf.py")
    print("核心实验完成。独立复核 S3 可在模型重启后使用新目录中的 replicate.py s3。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["quick", "full", "s3", "s4", "compare"])
    args = parser.parse_args()
    if args.mode == "s3":
        run_s3(ROOT)
    elif args.mode == "s4":
        study_s4()
    elif args.mode == "compare":
        fresh_stats(ROOT)
    else:
        isolated(args.mode == "full")
