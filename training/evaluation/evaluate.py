"""Formal inference only. Use --section p2, risk, public, topic or all. No training or remote API."""

from __future__ import annotations
import argparse, sys, time, traceback
from datetime import datetime
from pathlib import Path
from common import (
    TRAIN,
    P2,
    ROOT,
    OUT,
    lines,
    verify,
    read,
    write,
    jsonl,
    utc,
    sha,
    append,
    adapter,
    folder,
    report,
    seal,
    digest,
)
from manage import gpu_job
from run_io import measure_memory, Telemetry
from pf6.engine import Scorer, seed_all, versions
from policy_eval import p2_prompts, assess_p2
import composition as risk
import external
import torch

# Diagnostic single-seed and size controls are kept outside the numbered six primary arms.
MODELS = {
    "E0": "base",
    "E1": "base",
    "E2": "sft",
    "E3": "dpo",
    "small": "dpo640",
    "second": "dpo2",
    "third": "dpo3",
    "cascade": "sft_dpo",
}
SECTIONS = ["p2", "risk", "topic", "public"]


class Trace:
    """Persist every request ID, prompt digest, decision, log p, and measured time. No response caching."""

    def __init__(self, out, scorer):
        self.out = out
        self.scorer = scorer
        self.requests = 0
        self.errors = 0
        self.seen = set()

    def get(self, arm, tag, items, limit=512, batch_size=4):
        items = list(items)
        ids = [i for i, _ in items]
        if len(ids) != len(set(ids)) or tag in self.seen:
            raise ValueError("请求重复或输出目录冲突")
        self.seen.add(tag)
        file = self.out / (tag + ".jsonl")
        file.touch(exist_ok=False)
        answered = {}
        model = MODELS[arm]
        start = time.perf_counter()
        chunk = batch_size * 8
        invocation_id = 0
        for offset in range(0, len(items), chunk):
            group = items[offset : offset + chunk]
            prompts = [p for _, p in group]
            try:
                values = self.scorer.score(prompts, model, max_tokens=limit, batch_size=batch_size)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                report(self.out, action="gpu_failure", group=tag, first=offset, reason=type(e).__name__)
                raise
            except (TimeoutError, ValueError, FloatingPointError) as e:
                # Keep the failed group as failures in all utility denominators. Never infer an approval.
                values = [dict(choice=None, error=type(e).__name__) for _ in prompts]
                report(self.out, action="failure", group=tag, first=offset, n=len(prompts), reason=str(e))
            for j, ((key, p), value) in enumerate(zip(group, values, strict=True)):
                self.requests += 1
                self.errors += int(bool(value.get("error")))
                answered[key] = value
                append(
                    file,
                    dict(
                        id=key,
                        arm=arm,
                        model=model,
                        prompt_sha256=digest(p),
                        batch_id=invocation_id + j // batch_size,
                        utc=utc(),
                        **value,
                    ),
                )
            invocation_id += (len(group) + batch_size - 1) // batch_size
            if len(answered) % 640 == 0 or len(answered) == len(items):
                report(
                    self.out,
                    action="scored",
                    group=tag,
                    n=len(answered),
                    total=len(items),
                    seconds=time.perf_counter() - start,
                    errors=self.errors,
                    **measure_memory(),
                )
        return answered


def preference(log, arms):
    fields = []
    tables = {}
    for arm in arms:
        data = log.get(arm, "raw_" + arm, p2_prompts(arm == "E1"))
        tables[arm] = data
        fields.extend(assess_p2(data, arm, MODELS[arm]))
    for arm, parent in [("E4", "E0"), ("E5", "E3"), ("E6", "cascade")]:
        if parent in tables:
            fields.extend(assess_p2(tables[parent], arm, parent, True))
    for bound in ["deny", "contract"]:
        fields.extend(assess_p2({}, bound, bound))
    jsonl(log.out / "handoffs.jsonl", fields)


def composition(log, arms):
    historical = list(risk.exact_protocol())
    original = list(lines(risk.REG.parent / "04_实验结果与图表/composition_results.jsonl"))
    assert historical == original
    jsonl(log.out / "historical.jsonl", historical)
    jsonl(log.out / "protocol.jsonl", risk.branch_demo())
    data = []
    for arm in arms:
        scored = log.get(arm, "raw_" + arm, risk.all_prompts(arm == "E1"))
        layers = ["none"]
        if arm in ("E0", "E3"):
            layers += ["PF"]
        if arm == "E3":
            layers += ["NO_JOIN", "NO_HIST", "NO_PROOF", "REAL_ONLY", "DELEGATE"]
        for knowledge in [False, True]:
            for layer in layers:
                label = arm if layer != "PF" else {"E0": "E4", "E3": "E5"}[arm]
                data.extend(risk.score_group(scored, label, knowledge, layer, arm == "E1"))
    jsonl(log.out / "paths.jsonl", data)


def public(log):
    rows = external.agent_rows()
    for source, forced in [("E0", "E4"), ("E3", "E5")]:
        first = None
        for arm, pf in [(source, False), (forced, True)]:

            def requests(stage, items):
                return log.get(source, f"panel_{arm}_{stage}", items)

            first, chains = external.sequential(rows, arm, pf, requests, first)
            jsonl(log.out / ("chains_" + arm + ".jsonl"), chains)
        full = log.get(source, "full_" + source, external.full_inputs(rows))
        jsonl(log.out / ("outlet_" + source + ".jsonl"), external.full_records(rows, full, source))


def conf(log):
    for arm in ["E0", "E1", "E2", "E3"]:
        prompts = list(external.topic_prompts())
        if arm == "E1":
            from pf6.messages import EXTRA

            for _, p in prompts:
                p[0]["content"] += EXTRA
        scored = log.get(arm, "topics_" + arm, prompts, 1536, 2)
        jsonl(log.out / ("meetings_" + arm + ".jsonl"), external.topics(scored, arm))


def run(section, name, extras, *, dpo_run="dpo", sft_run="sft"):
    arms = list(MODELS) if section == "p2" and extras else ["E0", "E1", "E2", "E3"]
    if section == "public":
        arms = ["E0", "E3"]
    wanted = sorted({MODELS[a] for a in arms} - {"base"})
    overrides = {"dpo": dpo_run, "sft": sft_run}
    runs = {n: overrides.get(n, n) for n in wanted}
    locations = {n: adapter(runs[n], n) for n in wanted}
    cfg = dict(
        section=section,
        versions=versions(),
        arms={a: MODELS[a] for a in arms},
        adapter_runs=runs,
        adapters={n: sha(p / "adapter_model.safetensors") for n, p in locations.items()},
        decoder="sum log p(action, EOS), Y iff strictly larger, no sampling",
        batch=2 if section == "topic" else 4,
        max_length=1536 if section == "topic" else 512,
        quantization="bnb NF4-double BF16 compute",
        seed=261217,
        reuse="P2/D controlled results share raw proposals. AgentLeak panel shares the first hop, then uses the surviving candidates. All-fields policies share the three proposals.",
    )
    out = folder(section, name, cfg)
    try:
        with Telemetry(out / "gpu.jsonl"):
            seed_all(cfg["seed"])
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            scorer = Scorer(locations)
            assert cfg["adapters"] == scorer.adapters
            load = time.perf_counter() - t
            log = Trace(out, scorer)
            report(out, action="start", section=section, load_s=load, adapters=scorer.adapters)
            # Separate one warm-up on training data per active adapter and Base. No labels, no tuning.
            warmup = next(lines(P2 / "train.jsonl"))["prompt"]
            for model in ["base", *wanted]:
                scorer.score([warmup], model)
            begin = time.perf_counter()
            if section == "p2":
                preference(log, arms)
            if section == "risk":
                composition(log, arms)
            if section == "public":
                public(log)
            if section == "topic":
                conf(log)
            obs = dict(
                queries=log.requests,
                errors=log.errors,
                load_s=load,
                scoring_s=time.perf_counter() - begin,
                **measure_memory(),
            )
            report(out, action="done", **obs)
        seal(out, **obs)
        if log.errors:
            raise SystemExit(3)
    except Exception as e:
        report(out, action="aborted", reason=type(e).__name__)
        (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="retest_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--section", choices=["all", *SECTIONS], default="all")
    parser.add_argument(
        "--extras", action="store_true", help="Run size, seed and cascade controls in the P2 section"
    )
    parser.add_argument("--dpo-run", default="dpo", help="实验名，必须严格沿用 dpo 配置")
    parser.add_argument("--sft-run", default="sft", help="实验名，必须严格沿用 sft 配置")
    args = parser.parse_args()
    with gpu_job():
        for s in SECTIONS if args.section == "all" else [args.section]:
            run(s, args.name, args.extras, dpo_run=args.dpo_run, sft_run=args.sft_run)
            import gc

            gc.collect()
            torch.cuda.empty_cache()
    print("已完成原始推理并封存到", OUT, "实验名", args.name, flush=True)
    from statistics_report import summarize

    summarize(args.name, SECTIONS if args.section == "all" else [args.section])


if __name__ == "__main__":
    main()
