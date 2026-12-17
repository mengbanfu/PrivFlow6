"""PrivFlow 6 training CLI. Standard sigmoid DPO, or chosen-completion SFT. No remote calls."""

from __future__ import annotations
import argparse, json, os, shutil, statistics, time, traceback
from collections import defaultdict
from run_io import (
    HOME,
    now,
    read,
    append,
    atomic_json,
    digest_obj,
    open_run,
    choose,
    prepared,
    schedule,
    measure_memory,
    Telemetry,
    learning_rate,
)
import torch
from pf6.engine import (
    seed_all,
    tokenizer,
    load_base,
    add_trainable,
    parameters,
    save_adapter,
    peft_digest,
    batch,
    completion_logps,
    dpo_loss,
    sort_pair,
    verify_masking,
    sha256,
)
from peft.utils.save_and_load import get_peft_model_state_dict, set_peft_model_state_dict

AMP = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def at(step, epoch, metrics):
    return dict(step=step, epoch=epoch, utc=now(), **metrics)


def lps(model, tok, items):
    return completion_logps(model, batch(tok, [x["tokens"] for x in items])).reshape(-1, 2)


def report(log, kind, **kv):
    obj = dict(kind=kind, utc=now(), **kv)
    append(log / "events.jsonl", obj)
    print(json.dumps(obj, ensure_ascii=False, allow_nan=False), flush=True)


def calc(yn, refs, which, cfg):
    yes, no = sort_pair(yn, which)
    ryes, rno = sort_pair(refs, which)
    obj, margin = dpo_loss(yes, no, ryes, rno, cfg["beta"])
    loss = obj if cfg["objective"] == "dpo" else -yes
    # ties choose N. Reward direction is a separate statistic and a zero margin is not a win.
    correct = (yn[:, 0] <= yn[:, 1]) == torch.tensor(which, dtype=torch.bool, device=yn.device)
    return dict(
        loss=loss,
        dpo_loss=obj,
        margin=margin,
        reward_accuracy=(margin > 0).float(),
        chosen_logp=yes,
        rejected_logp=no,
        reference_chosen=ryes,
        reference_rejected=rno,
        pref_accuracy=correct.float(),
    )


def batch_key(items):
    return "|".join(e["id"] for e in items)


def ref_tensor(ref, b):
    return torch.tensor(ref["batches"][batch_key(b)], device="cuda", dtype=torch.float32)


@torch.no_grad()
def reference(model, tok, train, val, plan, cfg, log, sig):
    """Use identical policy/reference batch membership, order, padding and BF16 kernels.

    A prompt may appear in a different length bucket next epoch. Cache by the ordered
    microbatch, not only by prompt ID, to avoid artificial initial reward margins.
    """
    model.eval()
    order = sorted(val, key=lambda e: len(e["tokens"]))
    bs = cfg["score_batch"]
    batches = [order[i : i + bs] for i in range(0, len(order), bs)]
    batches.extend([train[j] for j in ids] for _, groups in plan for ids in groups)
    keys = [batch_key(b) for b in batches]
    fingerprint = digest_obj(
        dict(
            selection=keys,
            freeze=sig["freeze_sha"],
            initial=sig["initial"],
            code=sig["code"],
            versions=sig["versions"],
        )
    )
    path = log / "reference.json"
    if path.exists():
        cache = read(path)
        if (
            cache["tag"] != fingerprint
            or digest_obj([cache["values"], cache["batches"]]) != cache["checksum"]
        ):
            raise ValueError("参考缓存校验失败")
        return cache
    cached = {}
    records = {}
    begin = time.perf_counter()
    evaluated = 0
    for i, current in enumerate(batches, 1):
        key = keys[i - 1]
        if key not in cached:
            with AMP():
                scores = lps(model, tok, current)
            if not torch.isfinite(scores).all().item():
                raise FloatingPointError("参考 logp 非有限")
            cached[key] = scores.tolist()
            evaluated += len(current)
            for e, v in zip(current, cached[key], strict=True):
                records.setdefault(e["id"], v)
        if i % 100 == 0 or i == len(batches):
            report(
                log,
                "reference_progress",
                evaluated=evaluated,
                batches=i,
                total_batches=len(batches),
                unique_pairs=len(records),
                elapsed_s=time.perf_counter() - begin,
            )
    assert len(records) == len(train) + len(val)
    result = dict(
        tag=fingerprint,
        checksum=digest_obj([records, cached]),
        order=["Y+EOS", "N+EOS"],
        values=records,
        batches=cached,
        description="values is the first occurrence for each ID. Training uses exact ordered batches.",
    )
    atomic_json(path, result)
    return result


@torch.no_grad()
def valid(model, tok, data, cfg, ref, log, step, epoch):
    model.eval()
    previous = time.perf_counter()
    stats = defaultdict(list)
    sample = []
    ordered = sorted(data, key=lambda e: len(e["tokens"]))
    for i in range(0, len(ordered), cfg["score_batch"]):
        b = ordered[i : i + cfg["score_batch"]]
        with AMP():
            scores = lps(model, tok, b)
        metrics = calc(scores, ref_tensor(ref, b), [x["which"] for x in b], cfg)
        if not torch.isfinite(scores).all().item():
            raise FloatingPointError("验证 logp 非有限")
        for key, values in metrics.items():
            stats[key] += values.tolist()
        sample.extend(
            dict(id=x["id"], logp_Y=y, logp_N=n) for x, (y, n) in zip(b, scores.tolist(), strict=True)
        )
    result = dict(
        n=len(data),
        elapsed_s=time.perf_counter() - previous,
        **{k: statistics.mean(v) for k, v in stats.items()},
    )
    append(log / "val_rows.jsonl", dict(step=step, utc=now(), records=sample))
    append(log / "validation.jsonl", at(step, epoch, result))
    report(log, "validation", step=step, epoch=epoch, **result)
    return result


def snapshot(model, opt, state, ck, sig):
    """Only a checkpoint of our own process is read. Atomic replacement protects the previous durable step."""
    weights = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()}
    payload = dict(
        model=weights,
        optimizer=opt.state_dict(),
        cpu_rng=torch.get_rng_state(),
        gpu_rng=torch.cuda.get_rng_state(),
        state=state,
        signature=digest_obj(sig),
    )
    temp = ck / "last.pt.tmp"
    torch.save(payload, temp)
    os.replace(temp, ck / "last.pt")


def restore(model, opt, ck, sig):
    snap = torch.load(ck / "last.pt", map_location="cpu", weights_only=True)
    if snap["signature"] != digest_obj(sig):
        raise ValueError("checkpoint 版本不符")
    keys = set(get_peft_model_state_dict(model))
    if keys != set(snap["model"]):
        raise ValueError("LoRA 参数集不符")
    set_peft_model_state_dict(model, snap["model"])
    opt.load_state_dict(snap["optimizer"])
    torch.set_rng_state(snap["cpu_rng"])
    torch.cuda.set_rng_state(snap["gpu_rng"])
    return snap["state"]


def recover_logs(log, step):
    for name in ["steps", "val_rows", "validation", "training_pairs", "epochs"]:
        p = log / (name + ".jsonl")
        if not p.exists():
            continue
        original = p.read_bytes().splitlines(keepends=True)
        good = []
        for line in original:
            try:
                if json.loads(line)["step"] <= step:
                    good.append(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
        if good != original:
            shutil.copyfile(p, log / (name + f"-pre-recovery-{time.time_ns()}.jsonl"))
            p.write_bytes(b"".join(good))


def run(cfg, log, ck, adapter, sig, resume, stop_after):
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    seed_all(cfg["seed"])
    tok = tokenizer()
    train = prepared(tok, cfg, choose(cfg, "train"))
    val = prepared(tok, cfg, choose(cfg, "val"))
    plan = schedule(train, cfg)
    atomic_json(
        log / "ids.json",
        {
            "train": [x["id"] for x in train],
            "val": [x["id"] for x in val],
            "step_order_sha256": digest_obj(plan),
        },
    )
    initial = HOME / "adapters" / cfg["initial"] if cfg["initial"] else None
    model = add_trainable(load_base(), cfg, initial).eval()
    parameter_counts = parameters(model)
    start_digest = peft_digest(model)
    atomic_json(log / "parameters.json", dict(**parameter_counts, initial_adapter_tensor_digest=start_digest))
    report(
        log,
        "loaded",
        **parameter_counts,
        pairs=len(train),
        validation=len(val),
        steps=len(plan),
        **measure_memory(),
    )
    # Full-loss sanity check deliberately uses 2 short, different lengths.
    sample = [min(train, key=lambda t: len(t["tokens"])), max(train, key=lambda t: len(t["tokens"]))]
    with AMP():
        mask_check = verify_masking(model, tok, [x["tokens"] for x in sample])
    if not mask_check["padding"]:
        raise RuntimeError("smoke check requires padding")
    atomic_json(log / "mask_check.json", mask_check)
    sanity_peak = measure_memory()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_ref = time.perf_counter()
    ref = reference(model, tok, train, val, plan, cfg, log, sig)
    ref_elapsed = time.perf_counter() - start_ref
    reference_sha = sha256(log / "reference.json")
    # With freshly initialized LoRA B=0, the policy must match the frozen model on the identical batch.
    with torch.no_grad(), AMP():
        zero = lps(model, tok, sample)
        if initial is None:
            with model.disable_adapter():
                bare = lps(model, tok, sample)
            if not torch.equal(zero, bare) and (zero - bare).abs().max().item() > 0.05:
                raise ValueError("非零 LoRA 初值")
        identical_batch = [train[j] for j in plan[0][1][0]]
        stored = ref_tensor(ref, identical_batch)
        if initial is None:
            with model.disable_adapter():
                actual_ref = lps(model, tok, identical_batch)
        else:
            actual_ref = lps(model, tok, identical_batch)
        delta = (stored - actual_ref).abs().max().item()
        if delta > 0.05:
            raise ValueError("参考策略记录与冻结策略不匹配")
        atomic_json(
            log / "reference_check.json",
            {
                "ids": [x["id"] for x in identical_batch],
                "stored": stored.tolist(),
                "recomputed": actual_ref.tolist(),
                "max_abs": delta,
                "sha256": reference_sha,
                "source": cfg["initial"] or "disabled_adapter",
                "sanity_check_memory": sanity_peak,
            },
        )
    before = zero.detach().cpu()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    state = dict(
        step=0,
        best=None,
        elapsed_s=0.0,
        train_s=0.0,
        epoch_s=0.0,
        ref_s=ref_elapsed,
        load_and_prepare_s=start_ref - t0,
        peak_allocated_MiB=0.0,
        peak_reserved_MiB=0.0,
    )
    if resume and (ck / "last.pt").is_file():
        state = restore(model, opt, ck, sig)
        if state["ref_sha"] != reference_sha:
            raise ValueError("续跑的参考概率文件不同")
        recover_logs(log, state["step"])
        report(log, "resumed", step=state["step"])
    else:
        if resume:
            recover_logs(log, -1)
        valid(model, tok, val, cfg, ref, log, 0, 0)
    state["ref_sha"] = reference_sha
    base_elapsed = state["elapsed_s"]
    for index in range(state["step"], len(plan)):
        epoch, groups = plan[index]
        step = index + 1
        begin = time.perf_counter()
        lr = learning_rate(cfg, step, len(plan))
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        records = []
        stat_batches = []
        for ids in groups:
            b = [train[j] for j in ids]
            selected = [x["which"] for x in b]
            r = ref_tensor(ref, b)
            with AMP():
                scores = lps(model, tok, b)
                metrics = calc(scores, r, selected, cfg)
                loss = metrics["loss"].mean() / len(groups)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("训练 loss 非有限")
            loss.backward()
            stat_batches.append({k: v.detach() for k, v in metrics.items()})
            records.extend(
                dict(id=t["id"], logp_Y=y, logp_N=n, ref_Y=ry, ref_N=rn)
                for t, (y, n), (ry, rn) in zip(b, scores.detach().tolist(), r.tolist(), strict=True)
            )
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], cfg["max_grad_norm"], error_if_nonfinite=True
        )
        if step == 1 and not grad_norm.item() > 0:
            raise ValueError("首步未获得非零梯度")
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise ValueError("冻结参数存在梯度")
        opt.step()
        torch.cuda.synchronize()
        duration = time.perf_counter() - begin
        state["epoch_s"] += duration
        state["train_s"] += duration
        means = {k: torch.cat([m[k] for m in stat_batches]).mean().item() for k in stat_batches[0]}
        step_result = at(
            step,
            epoch,
            dict(
                total=len(plan),
                learning_rate=lr,
                grad_norm=grad_norm.item(),
                step_s=duration,
                n=len(records),
                **means,
                **measure_memory(),
            ),
        )
        append(log / "steps.jsonl", step_result)
        append(log / "training_pairs.jsonl", at(step, epoch, dict(records=records)))
        if step == 1 or step % 20 == 0:
            report(log, "optimizer", **{k: v for k, v in step_result.items() if k != "utc"})
        state["step"] = step
        epoch_end = step == len(plan) or plan[step][0] != epoch
        if epoch_end:
            append(
                log / "epochs.jsonl",
                at(step, epoch, dict(training_seconds=state["epoch_s"], examples=len(train))),
            )
            state["epoch_s"] = 0.0
        if step % cfg["eval_every"] == 0 or epoch_end:
            v = valid(model, tok, val, cfg, ref, log, step, epoch)
            if state["best"] is None or v["loss"] < state["best"]["loss"]:
                target = ck / f"best-{step:05d}"
                checksum = save_adapter(model, target)
                state["best"] = dict(
                    step=step, epoch=epoch, loss=v["loss"], sha256=checksum, directory=target.name
                )
                report(log, "checkpoint", **state["best"])
        if step % cfg["save_every"] == 0 or epoch_end or step == stop_after:
            state["elapsed_s"] = base_elapsed + time.perf_counter() - t0
            for k, v in measure_memory().items():
                state[k] = max(state[k], v)
            snapshot(model, opt, state, ck, sig)
            atomic_json(log / "progress.json", state)
        if step == stop_after and step < len(plan):
            report(log, "paused_for_recovery_test", step=step)
            return
    model.eval()
    if peft_digest(model) == start_digest:
        raise ValueError("LoRA 权重没有改变")
    with torch.no_grad(), AMP():
        current = lps(model, tok, sample).cpu()
        with model.disable_adapter():
            reloaded_bare = lps(model, tok, sample).cpu()
    if initial is None and not torch.allclose(before, reloaded_bare, atol=0.05, rtol=0):
        raise ValueError("冻结底座前后不一致")
    if sha256(log / "reference.json") != reference_sha:
        raise ValueError("参考概率意外改动")
    best = state["best"]
    chosen = ck / best["directory"]
    if sha256(chosen / "adapter_model.safetensors") != best["sha256"]:
        raise ValueError("最佳权重校验失败")
    if not adapter.exists():
        shutil.copytree(chosen, adapter)
    if sha256(adapter / "adapter_model.safetensors") != best["sha256"]:
        raise ValueError("已存在另一份发布权重，拒绝覆盖")
    state["elapsed_s"] = base_elapsed + time.perf_counter() - t0
    result = dict(
        **state,
        full_peak_allocated_MiB=max(sanity_peak["peak_allocated_MiB"], state["peak_allocated_MiB"]),
        full_peak_reserved_MiB=max(sanity_peak["peak_reserved_MiB"], state["peak_reserved_MiB"]),
        config=cfg,
        parameters=parameter_counts,
        freeze_sha=sig["freeze_sha"],
        reference_strategy=cfg["initial"] or "base",
        steps=len(plan),
        measurements_per_epoch=len(train),
        final_probe=dict(
            ids=[x["id"] for x in sample],
            initial=before.tolist(),
            last=current.tolist(),
            frozen_base_after_training=reloaded_bare.tolist(),
            max_change=(before - current).abs().max().item(),
        ),
        final_tensor_digest=peft_digest(model),
        initial_tensor_digest=start_digest,
        finished_utc=now(),
    )
    atomic_json(log / "summary.json", result)
    report(
        log, "finished", step=len(plan), best=state["best"], duration=state["elapsed_s"], **measure_memory()
    )


def main():
    if not __debug__:
        raise SystemExit("不要以 -O 运行")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", default="dpo")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, default=-1)
    args = parser.parse_args()
    cfg, log, ck, ad, sig = open_run(args.name, args.config, args.resume)
    report(log, "begin", resume=args.resume, config=args.config)
    try:
        with Telemetry(log / "gpu.jsonl"):
            run(cfg, log, ck, ad, sig, args.resume, args.stop_after)
    except BaseException as e:
        report(log, "aborted", error=type(e).__name__, details=str(e))
        with (log / "failures.txt").open("a", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        raise


if __name__ == "__main__":
    main()
