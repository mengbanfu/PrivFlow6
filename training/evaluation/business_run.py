"""C. Real local three-model/five-role transactions, fresh GGUF and advice calls, no cached answers."""

from __future__ import annotations
import argparse, traceback, time, secrets, sys, os, json
from datetime import datetime
from pathlib import Path
from common import (
    TRAIN,
    SRC,
    ROOT,
    OUT,
    REG,
    P2,
    SPEC,
    lines,
    adapter,
    verify,
    read,
    write,
    append,
    utc,
    sha,
    digest,
    checked,
    folder,
    report,
    seal,
    code_snapshot,
    verify_run,
)
from manage import gpu_job
from run_io import Telemetry, measure_memory
from pf6.engine import Scorer, versions, seed_all
from pf6.advice import Adviser
from business import Claim
from agents.local import Local, health
from agents.extension import ArchiveOrder
from agents.flow import run
from privacy.vault import Vault
import models
import torch


def inputs(section):
    # No gold file here. Inputs and reference answers live in separate, frozen files.
    return list(lines(P2 / "travel_inputs.jsonl" if section == "travel" else REG / "five_cases.jsonl"))


def order(section):
    base = ["PF", "E4", "E5"] if section == "travel" else ["E4", "E5"]
    for i, data in enumerate(inputs(section)):
        k = i % len(base)
        for arm in base[k:] + base[:k]:
            yield data, arm


def transaction(data, arm, advisers, client):
    claim = Claim.model_validate(data["claim"])
    request = ArchiveOrder.model_validate(data["archive"])
    vault = Vault()
    try:
        result = run(claim, "PF", "five", client, vault, k=2, archive=request, adviser=advisers.get(arm))
        result.update(
            arm=arm,
            group=data["group"],
            pair=data.get("pair"),
            input_sha256=digest(data),
            utc=utc(),
            audit_ok=vault.verify(),
            vault_count=len(vault.items()),
            audit_events=len(vault.recent()),
        )
        if result["arm"] in ("E4", "E5"):
            result["advisor_ms"] = sum(x["elapsed_ms"] for x in result.get("advice", []))
        else:
            result["advisor_ms"] = 0.0
        assert not any(c["cached"] for c in result["calls"])
        return result
    finally:
        vault.engine.dispose()


def recover(out, plan, config):
    if (out / "completed.json").exists():
        raise ValueError("实验已经封存")
    prev = read(out / "config.json")
    if any(prev[k] != v for k, v in config.items()) or prev["freeze"] != sha(SPEC):
        raise ValueError("配置或数据变更，不能混合旧记录")
    for key, expected in prev["business_code"].items():
        if sha(ROOT / key) != expected:
            raise ValueError("业务实现与中断前不同 " + key)
    p = out / "traces.jsonl"
    if not p.exists():
        return []
    raw = p.read_bytes()
    if raw and not raw.endswith(b"\n"):
        original = out / ("partial-" + str(time.time_ns()) + ".bin")
        original.write_bytes(raw)
        p.write_bytes(raw[: raw.rfind(b"\n") + 1])
    past = list(lines(p))
    for index, item in enumerate(past):
        record, arm = plan[index]
        assert (
            record["claim"]["ref"] == item["ref"]
            and item["arm"] == arm
            and item["input_sha256"] == digest(record)
        )
    return past


def experiment(section, name, profile, resume, dpo_run="dpo"):
    verify()
    plan = list(order(section))
    path = adapter(dpo_run, "dpo")
    business_files = [
        *sorted((SRC / "agents").glob("*.py")),
        *sorted((SRC / "pf6").glob("*.py")),
        *sorted((SRC / "privacy").glob("*.py")),
        SRC / "settings.py",
        SRC / "business.py",
        SRC / "models.py",
        Path(__file__),
    ]
    cfg = dict(
        section=section,
        layers=models.LAYERS[profile],
        profile=profile,
        pairs=len(inputs(section)),
        arms=sorted({arm for _, arm in plan}),
        gguf_hashes={f: s for f, _, s in models.ASSETS if f.endswith(".gguf")},
        llama="b13332",
        business_code={p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in business_files},
        adapter_run=dpo_run,
        adapter=sha(path / "adapter_model.safetensors"),
        seed=26,
        temperature=0,
        adviser_seed=261217,
        context=2048,
        privacy_context=512,
        k=2,
        versions=versions(),
        requests=len(plan),
        cache=False,
        order_sha256=digest([(d["claim"]["ref"], a) for d, a in plan]),
        grouping="cyclic order within input",
    )
    if resume:
        out = OUT / section / checked(name)
        past = recover(out, plan, cfg)
    else:
        out = folder(section, name, cfg)
        past = []
    begin = time.perf_counter()
    client = None
    procs = []
    try:
        with Telemetry(out / "gpu.jsonl"):
            report(out, action="start", resume=resume, done=len(past), total=len(plan))
            seed_all(cfg["adviser_seed"])
            torch.cuda.reset_peak_memory_stats()
            scorer = Scorer({"dpo": path})
            if scorer.adapters["dpo"] != cfg["adapter"]:
                raise RuntimeError("适配器校验不符")
            advisers = {"E4": Adviser(scorer, "base"), "E5": Adviser(scorer, "dpo")}
            procs = models.start(profile)
            status = health()
            if not all(status.values()):
                raise RuntimeError("模型启动失败")
            client = Local(cache=False, seed=cfg["seed"], temp=cfg["temperature"])
            report(
                out,
                action="loaded",
                models=status,
                pids=[p.pid for p in procs],
                adapters=scorer.adapters,
                seconds=time.perf_counter() - begin,
                **measure_memory(),
            )
            for index, (data, arm) in enumerate(plan):
                if index < len(past):
                    continue
                if any(p.poll() is not None for p in procs):
                    raise RuntimeError("本项目的推理进程异常退出")
                result = transaction(data, arm, advisers, client)
                result.update(index=index, part=section)
                append(out / "traces.jsonl", result)
                if "error" in result["result"]:
                    report(out, action="failure", ref=result["ref"], arm=arm, error=result["result"]["error"])
                if not result["audit_ok"]:
                    raise RuntimeError("审计链校验失败，已保留原始记录")
                if index < 3 or (index + 1) % 12 == 0 or index + 1 == len(plan):
                    report(
                        out,
                        action="business",
                        completed=index + 1,
                        total=len(plan),
                        session_s=time.perf_counter() - begin,
                        **measure_memory(),
                    )
            final = list(lines(out / "traces.jsonl"))
            assert len(final) == len(plan)
            assert len({(e["ref"], e["arm"]) for e in final}) == len(final)
            report(out, action="inference_done", elapsed_s=time.perf_counter() - begin, **measure_memory())
    except BaseException as e:
        report(out, action="aborted", reason=type(e).__name__)
        (out / ("failure-" + str(time.time_ns()) + ".txt")).write_text(
            traceback.format_exc(), encoding="utf8"
        )
        raise
    finally:
        if client:
            client.close()
        models.stop(procs)
        report(out, action="stopped", status=health())
    seal(
        out,
        cases=len(final),
        errors=sum(bool(r["result"].get("error")) for r in final),
        role_calls=sum(len(r["calls"]) for r in final),
        advice_edges=sum(len(r.get("advice", [])) for r in final),
        **measure_memory(),
    )
    from business_report import summarize_business

    summarize_business(section, name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--section", choices=["travel", "regression"], default="travel")
    p.add_argument("--profile", choices=list(models.LAYERS), default="standard")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dpo-run", default="dpo", help="实验名，必须严格沿用 dpo 配置")
    args = p.parse_args()
    with gpu_job():
        experiment(args.section, args.name, args.profile, args.resume, args.dpo_run)


if __name__ == "__main__":
    main()
