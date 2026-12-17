"""Run the extra three-condition experiment (S5). Old evidence is never modified."""

import argparse
import hashlib
import json
import random
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from agents.extension import ArchiveOrder
from agents.flow import run
from agents.local import Local, health
from business import Claim
from privacy.vault import Vault
from settings import DATA, DEP, TEAM_PROFILES, WORK, compact, lines

SRC = Path(__file__).resolve().parent
CONDITIONS = [("mixed", "PF"), ("five_dual", "PF"), ("five", "PF")]
EXTRA = [("five", "B4"), ("five", "DELEGATE")]


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measurements():
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            check=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return [int(i) for i in proc.stdout.splitlines()[0].split(b",")]
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return None


def utc():
    return datetime.now(UTC).isoformat()


def manifest():
    srcs = [
        "agents/flow.py",
        "agents/extension.py",
        "agents/local.py",
        "business.py",
        "privacy/guard.py",
        "privacy/vault.py",
        "settings.py",
        "team_data.py",
        "team_study.py",
        "models.py",
    ]
    files = (
        [SRC / f for f in srcs]
        + [DATA / n for n in ("five_cases.jsonl", "five_answers.json")]
        + [DEP / "prepare.py", DEP / "runtime-manifest.json"]
    )
    return {
        "sha256": {f.relative_to(SRC.parent).as_posix(): sha(f) for f in files},
        "models": {n: sha(DEP / "models" / (n + ".gguf")) for n in ("mini", "qwen", "lfm")},
        "temperature": 0,
        "seed": 26,
        "k": 2,
        "shuffle": 261216,
        "cache": False,
    }


def schedule():
    rnd = random.Random(261216)
    rows = list(lines(DATA / "five_cases.jsonl"))
    rnd.shuffle(rows)
    for r in rows:
        cfg = CONDITIONS.copy()
        if r["group"] == "main":
            cfg += EXTRA
        rnd.shuffle(cfg)
        for profile, policy in cfg:
            yield r, profile, policy


def study(folder, resume, limit):
    if not all(health().values()):
        raise RuntimeError("请先启动三个本地模型")
    if resume and not (folder / "five_manifest.json").is_file():
        raise ValueError("没有可续跑的实验")
    folder.mkdir(parents=True, exist_ok=resume)
    hashes = manifest()
    hashes["limit"] = limit
    specs = folder / "five_manifest.json"
    if resume:
        if json.loads(specs.read_text("utf8")) != hashes:
            raise ValueError("输入、代码或实验条件发生变化，不能续跑")
    else:
        specs.write_text(compact(hashes) + "\n", "utf8")
    out = folder / "five_traces.jsonl"
    gpu = folder / "five_resource.jsonl"
    completed = list(lines(out)) if resume else []
    jobs = list(schedule())[:limit]
    if len(completed) > len(jobs):
        raise ValueError("实验数量不符")
    llm = Local(cache=False, seed=26, temp=0)
    vault = Vault()
    begin = time.perf_counter()
    last_sample = 0
    try:
        with (
            out.open("a" if resume else "x", encoding="utf8", buffering=1) as trace,
            gpu.open("a" if resume else "x", encoding="utf8", buffering=1) as resources,
        ):
            for i, (r, profile, policy) in enumerate(jobs):
                claim = Claim(**r["claim"])
                if i < len(completed):
                    old = completed[i]
                    if (old["ref"], old["profile"], old["policy"]) != (claim.ref, profile, policy):
                        raise ValueError("续跑顺序不匹配")
                    continue
                if time.perf_counter() - last_sample >= 12:
                    last_sample = time.perf_counter()
                    sample = measurements()
                    resources.write(
                        compact({"row": i, "time": utc(), "total_device_MiB_util_temp": sample}) + "\n"
                    )
                order = ArchiveOrder(**r["archive"]) if profile in TEAM_PROFILES else None
                # No answer file is read for inference. The manifest streams raw bytes for integrity only.
                start = utc()
                result = run(claim, policy, profile, llm, vault, archive=order)
                result.update(group=r["group"], idx=i, started=start)
                trace.write(compact(result) + "\n")
                llm.calls.clear()
                if "error" in result["result"]:
                    print("Runtime failure retained", i, result["result"]["error"], flush=True)
                    if not all(health().values()):
                        raise RuntimeError("模型离线，使用 --resume 继续未运行部分")
                if (i + 1) % 30 == 0 or i < 4:
                    print(i + 1, "/", len(jobs), round(time.perf_counter() - begin, 2), "s", flush=True)
            valid = vault.verify()
            resources.write(
                compact(
                    {
                        "complete": len(jobs),
                        "time": utc(),
                        "resumed_at": len(completed),
                        "audit_verified": valid,
                    }
                )
                + "\n"
            )
            if not valid:
                raise RuntimeError("审计校验不通过")
        print("Complete", len(jobs), round(time.perf_counter() - begin, 3), "s", flush=True)
    finally:
        llm.close()
        vault.engine.dispose()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default=time.strftime("team-%Y%m%d-%H%M%S"))
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--quick", action="store_true", help="Only the first 10 conditions, for deployment checks"
    )
    args = p.parse_args()
    if not re.fullmatch(r"[0-9a-zA-Z][0-9a-zA-Z_-]{0,60}", args.name):
        p.error("实验名请用英文、数字、连字符或下划线")
    results = WORK / "replications" / args.name
    print("Isolated output", results, flush=True)
    study(results, args.resume, 10 if args.quick else None)
