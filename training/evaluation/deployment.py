"""Independent BF16 baseline, unmerged adapter, safe in-memory BF16 merge, and actual NF4 online backend."""

from __future__ import annotations
import argparse, gc, time, traceback, math
from datetime import datetime
import torch
from common import (
    ROOT,
    TRAIN,
    SRC,
    P2,
    OUT,
    adapter,
    read,
    write,
    lines,
    jsonl,
    checked,
    folder,
    report,
    seal,
    digest,
    sha,
    verify_run,
)
from manage import gpu_job
from pf6.engine import Scorer, seed_all, versions, encode
from run_io import Telemetry, measure_memory
from policy_eval import assess_p2, p2_prompts
from statistics_report import summarize_field
from metrics import latency, field_changes


def greedy_audit(scorer, adapter, samples):
    out = []
    with torch.inference_mode(), scorer.mode(adapter) as model:
        for uid, prompt in samples:
            ids = encode(scorer.tok, prompt, 512)
            tokens = torch.tensor([ids], device="cuda")
            options = dict(
                do_sample=False,
                max_new_tokens=8,
                num_beams=1,
                pad_token_id=scorer.tok.pad_token_id,
                eos_token_id=scorer.tok.eos_token_id,
                use_cache=True,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                seq = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens), **options)
            tail = seq[0, len(ids) :].tolist()
            text = scorer.tok.decode(tail, skip_special_tokens=True)
            out.append(
                dict(
                    id=uid,
                    token_ids=tail,
                    output=text,
                    exact_action=text.strip() in ("Y", "N"),
                    eos=scorer.tok.eos_token_id in tail,
                )
            )
    return out


def score(scorer, key, mode, out, batch_size=4):
    rows = p2_prompts()
    # Identical questions, original order, four-field batches. Score a non-test warm-up first.
    warm = next(lines(P2 / "train.jsonl"))["prompt"]
    scorer.score([warm], key)
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    results = scorer.score([x[1] for x in rows], key, 512, batch_size)
    duration = time.perf_counter() - begin
    timing = measure_memory()
    probe = greedy_audit(scorer, key, rows[::32])
    jsonl(
        out / (mode + ".jsonl"),
        [dict(id=i, prompt_sha256=digest(p), **v) for (i, p), v in zip(rows, results, strict=True)],
    )
    write(out / (mode + "_greedy.json"), probe)
    report(
        out,
        action="inferred",
        mode=mode,
        fields=len(results),
        elapsed_s=duration,
        unconstrained_parseable=sum(x["exact_action"] for x in probe),
        unconstrained_n=len(probe),
        **timing,
    )


def bf16(out, weights):
    torch.cuda.empty_cache()
    start = time.perf_counter()
    scorer = Scorer({"dpo": weights}, quantized=False)
    report(out, action="load_bf16", elapsed_s=time.perf_counter() - start, **measure_memory())
    score(scorer, "base", "BF16_Base", out)
    score(scorer, "dpo", "BF16_Adapter", out)
    begin = time.perf_counter()
    scorer.model.set_adapter("dpo")
    before = [n for n, _ in scorer.model.named_parameters() if "lora_B" in n]
    assert len(before) == 112
    scorer.model = scorer.model.merge_and_unload(safe_merge=True)
    scorer.model.requires_grad_(False)
    scorer.model.eval()
    scorer.adapters = {}
    assert not any("lora_" in n for n, _ in scorer.model.named_parameters())
    torch.cuda.synchronize()
    report(
        out,
        action="safe_merge",
        merged_modules=len(before),
        seconds=time.perf_counter() - begin,
        weight_dtype=str(scorer.model.model.layers[0].self_attn.q_proj.weight.dtype),
        **measure_memory(),
    )
    score(scorer, "base", "BF16_Merged", out)


def nf4(out, weights):
    start = time.perf_counter()
    scorer = Scorer({"dpo": weights})
    report(out, action="load_nf4", elapsed_s=time.perf_counter() - start, **measure_memory())
    score(scorer, "base", "NF4_Base", out)
    score(scorer, "dpo", "NF4_Adapter", out)
    score(scorer, "base", "NF4_DisabledAgain", out)
    score(scorer, "base", "NF4_Single_Base", out, 1)
    score(scorer, "dpo", "NF4_Single_Adapter", out, 1)


def verify_deploy(name, main_name="formal", check=False):
    out = OUT / "deployment" / checked(name)
    verify_run(out)
    keys = [
        "BF16_Base",
        "BF16_Adapter",
        "BF16_Merged",
        "NF4_Base",
        "NF4_Adapter",
        "NF4_DisabledAgain",
        "NF4_Single_Base",
        "NF4_Single_Adapter",
    ]
    raw = {key: {r["id"]: r for r in lines(out / (key + ".jsonl"))} for key in keys}
    for key in keys:
        prompts = dict(p2_prompts())
        assert len(raw[key]) == len(prompts)
        for uid, row in raw[key].items():
            assert row["prompt_sha256"] == digest(prompts[uid])
            assert row["choice"] == ("Y" if row["logp_Y"] > row["logp_N"] else "N")
    groups = {k: list(assess_p2(data, k, k)) for k, data in raw.items()}
    table = {}
    for key in keys:
        sample = read(out / (key + "_greedy.json"))
        table[key] = dict(
            **summarize_field(groups[key]),
            greedy_ok=sum(x["exact_action"] for x in sample),
            greedy_n=len(sample),
            greedy_eos=sum(x["eos"] for x in sample),
            ms_per_field=latency([r["ms_per_field"] for r in raw[key].values()]),
        )
    comparisons = [
        ("BF16_Adapter", "BF16_Base"),
        ("BF16_Merged", "BF16_Adapter"),
        ("NF4_Adapter", "BF16_Adapter"),
        ("NF4_Base", "BF16_Base"),
        ("NF4_Adapter", "BF16_Merged"),
        ("NF4_Adapter", "NF4_Base"),
        ("NF4_DisabledAgain", "NF4_Base"),
        ("NF4_Single_Base", "NF4_Base"),
        ("NF4_Single_Adapter", "NF4_Adapter"),
        ("NF4_Single_Adapter", "NF4_Single_Base"),
    ]
    root = OUT / "p2" / checked(main_name)
    if (root / "completed.json").exists():
        verify_run(root)
        for parent, arm in [("NF4_Base", "E0"), ("NF4_Adapter", "E3")]:
            raw[arm] = {r["id"]: r for r in lines(root / ("raw_" + arm + ".jsonl"))}
            groups[arm] = list(assess_p2(raw[arm], arm, arm))
            comparisons.append((parent, arm))
    transitions = {}
    for hi, lo in comparisons:
        a = raw[hi]
        b = raw[lo]
        assert a.keys() == b.keys()
        assert all(x["prompt_sha256"] == b[i]["prompt_sha256"] for i, x in a.items())
        changed = [uid for uid in b if a[uid]["choice"] != b[uid]["choice"]]
        delta = [abs(a[uid][k] - b[uid][k]) for uid in b for k in ("logp_Y", "logp_N")]
        transitions[hi + "-" + lo] = dict(
            changed_ids=changed,
            n=len(changed),
            max_score_difference=max(delta),
            mean_score_difference=sum(delta) / len(delta),
            correctness=field_changes(groups[lo], groups[hi]),
        )
    result = dict(
        arms=table,
        transitions=transitions,
        source_manifest=sha(out / "completed.json"),
        runtime=list(lines(out / "events.jsonl")),
    )
    dest = OUT / "summaries" / name / "deployment.json"
    if dest.exists() or check:
        assert read(dest) == result
    else:
        write(dest, result)
    print("deployment", [(k, v["n"]) for k, v in transitions.items()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="verify_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--comparison", default="formal")
    p.add_argument("--dpo-run", default="dpo", help="实验名，必须严格沿用 dpo 配置")
    a = p.parse_args()
    weights = adapter(a.dpo_run, "dpo")
    base_run = OUT / "p2" / checked(a.comparison)
    if not (base_run / "completed.json").is_file():
        raise ValueError("请先完成 --comparison 指定的 P2 推理")
    verify_run(base_run)
    if read(base_run / "config.json")["adapters"]["dpo"] != sha(weights / "adapter_model.safetensors"):
        raise ValueError("部署复测必须使用与 P2 对照相同的 DPO 权重")
    with gpu_job():
        out = folder(
            "deployment",
            a.name,
            dict(
                versions=versions(),
                adapter_run=a.dpo_run,
                adapter=sha(weights / "adapter_model.safetensors"),
                batch=4,
                sensitivity_batch=1,
                probe="first item of each 32 fields, greedy max 8",
                comparison=a.comparison,
                seed=261217,
                final="HF NF4 + unmerged PEFT, no export of merged checkpoint",
            ),
        )
        try:
            with Telemetry(out / "gpu.jsonl"):
                seed_all(261217)
                bf16(out, weights)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                nf4(out, weights)
            seal(out)
        except Exception:
            (out / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
            raise
    verify_deploy(a.name, a.comparison)


if __name__ == "__main__":
    main()
