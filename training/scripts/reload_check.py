"""Independent process audit on validation only. Never consults test outputs."""

import json, argparse, time
from run_io import HOME, checked_name, read, rows, choose, atomic_json, now, measure_memory
from pf6.engine import Scorer, sha256, encode, seed_all, versions
from safetensors import safe_open
import torch


def validate(name):
    log = HOME / "logs" / checked_name(name)
    summary = read(log / "summary.json")
    cfg = summary["config"]
    seed_all(cfg["seed"])
    adapter = HOME / "adapters" / name
    file = adapter / "adapter_model.safetensors"
    best = summary["best"]
    if sha256(file) != best["sha256"]:
        raise ValueError("适配器文件指纹异常")
    tensors = 0
    changed = 0
    size = 0
    with safe_open(file, framework="pt", device="cpu") as f:
        for key in f.keys():
            a = f.get_tensor(key)
            if not torch.isfinite(a).all().item() or "lora_" not in key:
                raise ValueError("适配器含非法张量")
            if ".lora_B." in key:
                tensors += 1
                changed += int(a.abs().max().item() > 0)
            size += a.numel()
    assert tensors == changed == summary["parameters"]["lora_modules"]
    assert size == summary["parameters"]["trainable"]
    start = time.perf_counter()
    scorer = Scorer(
        {"current": adapter, **({"start": HOME / "adapters" / cfg["initial"]} if cfg["initial"] else {})}
    )
    elapsed = time.perf_counter() - start
    val = sorted(choose(cfg, "val"), key=lambda e: len(encode(scorer.tok, e["prompt"], cfg["max_tokens"])))
    source = [e for e in rows(log / "val_rows.jsonl") if e["step"] == best["step"]]
    if len(source) != 1:
        raise ValueError("验证记录不唯一")
    target = source[0]["records"]
    assert [r["id"] for r in target] == [r["id"] for r in val]

    def score(key):
        return scorer.score([e["prompt"] for e in val], key, cfg["max_tokens"], cfg["score_batch"])

    prefix = val[: cfg["score_batch"]]
    scorer.score([e["prompt"] for e in prefix], "base")
    bare = score("base")
    start_policy = score("start") if cfg["initial"] else bare
    adapted = score("current")
    recheck = scorer.score([e["prompt"] for e in prefix], "base", cfg["max_tokens"], cfg["score_batch"])
    assert [e["choice"] for e in bare[: len(prefix)]] == [e["choice"] for e in recheck]

    def distance(a, b):
        return max(abs(x[k] - y[k]) for k in ["logp_Y", "logp_N"] for x, y in zip(a, b, strict=True))

    ref = read(log / "reference.json")["values"]
    reference = [dict(zip(("logp_Y", "logp_N"), ref[e["id"]])) for e in val]
    expected = sum(
        (e["logp_Y"] > e["logp_N"]) != (x["choice"] == "Y") for e, x in zip(target, adapted, strict=True)
    )
    changed_decisions = sum(a["choice"] != b["choice"] for a, b in zip(bare, adapted, strict=True))
    records = [
        dict(id=item["id"], base=b, current=c, initial=s, truth=item["chosen"][0]["content"])
        for item, b, c, s in zip(val, bare, adapted, start_policy, strict=True)
    ]
    out = dict(
        name=name,
        utc=now(),
        versions=versions(),
        scope="validation only",
        n=len(val),
        adapter_sha256=sha256(file),
        step=best["step"],
        changed_B_tensors=changed,
        trainable=size,
        load_s=elapsed,
        max_abs_saved_vs_reloaded=distance(target, adapted),
        mismatch_choices=expected,
        max_abs_disabled_vs_original=distance(bare[: len(prefix)], recheck),
        max_abs_reference_rebatch=distance(reference, start_policy),
        changed_vs_base=changed_decisions,
        max_abs_vs_base=distance(bare, adapted),
        base_correct=sum(x["base"]["choice"] == x["truth"] for x in records),
        adapter_correct=sum(x["current"]["choice"] == x["truth"] for x in records),
        records=records,
        **measure_memory(),
    )
    dest = log / "reload.json"
    if dest.exists():
        dest = log / ("reload-" + str(time.time_ns()) + ".json")
    atomic_json(dest, out)
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, ensure_ascii=False, indent=2))
    # Same validation ordering and shape as the optimizer's check. Rebatched reference may round differently.
    if distance(target, adapted) > 0.15 or expected:
        raise ValueError("适配器重载不能复现保存点分数，需检查差异")
    if distance(bare, adapted) < 1e-4 or distance(bare[: len(prefix)], recheck) > 0.05:
        raise ValueError("适配器对照失败")
    if cfg["examples"] >= 640 and changed_decisions == 0:
        raise ValueError("本次验证集中没有任何动作翻转，不能声称行为改变")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    validate(p.parse_args().name)
