"""独立核对已完成训练的日志、参考缓存、LoRA 文件及重载记录。默认只读。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
from checkpoint_reader import architecture, read_adapter, read_last, require, sha256
from preference_replay import (corpus, digest, fields, key_of, learning_rate, lines, read,
                               replay, same, schedule, stats_for, valid_pair, verify_reference)


HERE = Path(__file__).resolve().parent
HOME = HERE.parents[1] / "04_模型训练"
WEIGHTS = "adapter_model.safetensors"
CODE = ("04_模型训练/scripts/train.py", "04_模型训练/scripts/run_io.py",
        "04_模型训练/scripts/freeze.py", "01_项目源码/pf6/engine.py", "01_项目源码/pf6/messages.py")
NUMBER_ERRORS = {"training": (2e-6, 3e-7), "validation": (2e-7, 1e-7)}
SCOPE = "P2 train/val 日志与磁盘文件复算。无 GPU 前向、反向或新重载，不读取测试标签。"


def name_of(name):
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,51}", name), "实验或配置名无效")
    return name


def score(row):
    return [row["logp_Y"], row["logp_N"]]


def distance(left, right):
    return max(abs(x - y) for a, b in zip(left, right, strict=True) for x, y in zip(a, b, strict=True))


def check_source(home, log, events, summary):
    spec = read(log / "spec.json")
    cfg = read(log / "config.json")
    fields(cfg, dict(dataset="P2", base="Qwen/Qwen3-1.7B", quantization="NF4-double",
                     compute="bfloat16", optimizer="AdamW", dropout=0), "配置")
    require(cfg["objective"] in {"sft", "dpo"} and cfg["beta"] > 0, "目标或 beta 无效")
    same(cfg, spec["config"], "spec 配置")
    same(cfg, summary["config"], "summary 配置")
    same(spec["freeze_sha"], summary["freeze_sha"], "冻结清单指纹")
    same(spec["code"], {k: sha256(home.parent / k) for k in CODE}, "训练代码指纹")
    begins = [e for e in events if e["kind"] == "begin"]
    require(begins and not begins[0]["resume"], "缺少初始启动事件")
    config = name_of(begins[0]["config"])
    require(all(e["config"] == config for e in begins), "续跑配置名变化")
    same(cfg, read(home / "configs" / (config + ".json")), "配置文件")
    manifest = read(home / "configs/qwen3_files.json")
    fields(manifest, dict(repo=cfg["base"], revision=cfg["revision"]), "底座清单")
    info, = [i for i in manifest["files"] if i["rfilename"] == "config.json"]
    base = home / "base/Qwen3-1.7B/config.json"
    payload = base.read_bytes()
    same(len(payload), info["size"], "底座配置大小")
    same(hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest(),
         info["blobId"], "底座 config.json Git 指纹")
    shapes, counts = architecture(read(base), cfg)
    same(summary["parameters"], counts, "summary 参数量")
    params = read(log / "parameters.json")
    fields(params, counts, "parameters")
    same(params["initial_adapter_tensor_digest"], summary["initial_tensor_digest"], "初始化张量摘要")
    same(summary["reference_strategy"], cfg["initial"] or "base", "参考策略")
    if cfg["initial"]:
        source = name_of(cfg["initial"])
        prev = home / "adapters" / source
        parent = read(home / "logs" / source / "summary.json")
        same(parent["config"]["objective"], "sft", "初始化来源的目标")
        same(parent["freeze_sha"], spec["freeze_sha"], "上游冻结清单")
        adapter_config(prev, cfg)
        initial = read_adapter(prev / WEIGHTS, shapes)
        same(initial["sha256"], spec["initial"], "初始化适配器指纹")
        same(initial["sha256"], parent["best"]["sha256"], "上游最佳权重指纹")
        same(initial["tensor_digest"], summary["initial_tensor_digest"], "上游发布张量摘要")
    else:
        same(spec["initial"], None, "初始化配置")
    return spec, shapes, counts, config


def adapter_config(folder, cfg):
    data = read(folder / "adapter_config.json")
    fields(data, dict(base_model_name_or_path=cfg["base"], revision=cfg["revision"],
                      r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
                      task_type="CAUSAL_LM", peft_type="LORA", inference_mode=True, bias="none",
                      use_dora=False, use_rslora=False, alpha_pattern={}, rank_pattern={}),
           f"{folder.name} 适配器")
    same(sorted(data["target_modules"]), sorted(cfg["targets"]), f"{folder.name} 投影集合")
    return data


def check_probes(log, train, first, cfg, cache, summary):
    gate = read(log / "reference_check.json")
    ref_sha = sha256(log / "reference.json")
    fields(gate, dict(ids=[e.id for e in first], stored=cache["batches"][key_of(first)],
                      source=cfg["initial"] or "disabled_adapter", sha256=ref_sha), "参考抽检")
    same(summary["ref_sha"], ref_sha, "summary 参考指纹")
    delta = distance(gate["stored"], gate["recomputed"])
    same(gate["max_abs"], delta, "参考抽检最大差")
    require(delta <= 0.05, "参考抽检差异过大")
    for k in ("allocated", "reserved"):
        field = f"peak_{k}_MiB"
        same(summary["full_" + field], max(summary[field], gate["sanity_check_memory"][field]), field)
    probe = summary["final_probe"]
    shortest, longest = (fn(train, key=lambda x: x.tokens) for fn in (min, max))
    same(probe["ids"], [shortest.id, longest.id], "最终探针 ID")
    for key in ("initial", "last", "frozen_base_after_training"):
        same(len(probe[key]), 2, f"探针 {key} 条数")
        for pair in probe[key]:
            valid_pair(pair, f"探针 {key}")
    change = distance(probe["initial"], probe["last"])
    near(probe["max_change"], change, "探针最大变化", 2e-6, 2e-7)
    if not cfg["initial"]:
        require(distance(probe["initial"], probe["frozen_base_after_training"]) <= 0.05, "底座探针漂移")
    mask = read(log / "mask_check.json")
    padded = (longest.tokens + 7) // 8 * 8
    padding = 2 * (2 * padded - shortest.tokens - longest.tokens)
    fields(mask, dict(padding=padding, loss_tokens_per_sequence=2,
                      sliced=[p for pair in probe["initial"] for p in pair]), "掩码抽检")
    error = max(abs(x - y) for x, y in zip(mask["full"], mask["sliced"], strict=True))
    near(mask["max_abs"], error, "掩码最大差", 1e-8)
    require(padding > 0 and error <= 0.08, "完整 LM 与切片差异异常或未覆盖填充")
    return dict(reference_sha256=ref_sha, reference_max_abs=delta, masking_max_abs=error,
                padding_tokens=padding, last_probe_max_change=change)


def near(value, target, where, absolute, relative=0):
    err = abs(value - target)
    bound = absolute + relative * abs(target)
    require(err <= bound, f"{where} 记录 {value}，复算 {target}，绝对误差 {err} 超过 {bound}")
    return err


def compare(measured, expected, stage, step, maximum):
    for key, target in expected.items():
        abs_tol, rel_tol = NUMBER_ERRORS[stage]
        if key.endswith("_accuracy"):
            abs_tol, rel_tol = 1e-12, 0
        err = near(measured[key], target, f"{stage} 步 {step} {key}", abs_tol, rel_tol)
        maximum[key] = max(maximum.get(key, 0), err)


def active_events(events):
    """重启可能回滚到最后一个持久化步骤，保留事件原件但仅比对生效阶段。"""
    active = defaultdict(list)
    for row in events:
        kind = row["kind"]
        if kind == "resumed":
            for key in ("validation", "optimizer", "checkpoint"):
                active[key] = [x for x in active[key] if x["step"] <= row["step"]]
        elif kind == "validation" and row["step"] == 0:
            for key in ("validation", "optimizer", "checkpoint"):
                active[key] = []
        active[kind].append(row)
    return active


def audit_steps(log, plan, val, cache, cfg, summary, events, errors):
    n = len(plan)
    per_epoch = n // cfg["epochs"]
    fields(summary, dict(steps=n, step=n, measurements_per_epoch=cfg["examples"]), "summary")
    require(events["loaded"], "无模型加载记录")
    for rec in events["loaded"]:
        fields(rec, dict(**summary["parameters"], pairs=cfg["examples"], validation=cfg["validation"],
                         steps=n), "加载事件")
    steps = lines(log / "steps.jsonl")
    training = lines(log / "training_pairs.jsonl")
    same((len(steps), len(training)), (n, n), "训练步数与逐对日志条数")
    duration, norms, expected_val, optimizers = defaultdict(list), [], {0: 0}, []
    first_delta = 0
    for step, ((epoch, groups), raw, logged) in enumerate(zip(plan, training, steps, strict=True), 1):
        where = f"训练步 {step}"
        fields(raw, dict(step=step, epoch=epoch), where + " 逐对")
        fields(logged, dict(step=step, epoch=epoch, total=n, n=len(raw["records"])), where)
        means = replay(raw["records"], groups, cache, cfg, True, where)
        compare(logged, means, "training", step, errors["training"])
        lr = learning_rate(cfg, step, n)
        err = near(logged["learning_rate"], lr, where + " 学习率", 1e-15)
        errors["learning_rate"] = max(errors["learning_rate"], err)
        norms.append(logged["grad_norm"])
        require(norms[-1] >= 0 and logged["step_s"] > 0, where + " 梯度或用时异常")
        duration[epoch].append(logged["step_s"])
        if step % cfg["eval_every"] == 0 or step % per_epoch == 0:
            expected_val[step] = epoch
        if step == 1 or step % 20 == 0:
            optimizers.append({k: v for k, v in logged.items() if k != "utc"})
        if step == 1:
            first_delta = distance([score(r) for r in raw["records"]],
                                   [[r["ref_Y"], r["ref_N"]] for r in raw["records"]])
            require(norms[0] > 0 and first_delta <= 0.05, "首步梯度非正或策略与冻结参考偏差大")
    same(len(events["optimizer"]), len(optimizers), "优化器事件数")
    for actual, expected in zip(events["optimizer"], optimizers):
        fields(actual, expected, f"优化器事件 {expected['step']}")
    epochs = lines(log / "epochs.jsonl")
    same(len(epochs), cfg["epochs"], "完整 epoch 数")
    for epoch, row in enumerate(epochs, 1):
        fields(row, dict(epoch=epoch, step=epoch * per_epoch, examples=cfg["examples"]), "分轮用时")
        near(row["training_seconds"], math.fsum(duration[epoch]), f"epoch {epoch} 用时", 1e-6)
    near(summary["train_s"], math.fsum(r["step_s"] for r in steps), "训练用时", 1e-6)
    require(summary["elapsed_s"] >= summary["train_s"] > 0, "总用时异常")
    validation = lines(log / "validation.jsonl")
    rows = lines(log / "val_rows.jsonl")
    expected = list(expected_val)
    for key, table in [("验证汇总", validation), ("验证逐对", rows), ("验证事件", events["validation"])]:
        same([r["step"] for r in table], expected, key + " 步序")
    history, details = [], {}
    for entry, raw, evt in zip(validation, rows, events["validation"], strict=True):
        step = entry["step"]
        where = f"验证步 {step}"
        fields(entry, dict(epoch=expected_val[step], n=cfg["validation"]), where)
        fields(evt, {k: v for k, v in entry.items() if k != "utc"}, where + " 事件")
        means = replay(raw["records"], val, cache, cfg, False, where)
        compare(entry, means, "validation", step, errors["validation"])
        if step == 0:
            for r in raw["records"]:
                same(score(r), cache["values"][r["id"]], f"零步验证 {r['id']}")
        history.append(dict(step=step, recorded_loss=entry["loss"], **means))
        details[step] = raw["records"]
    return (dict(steps=n, pairs=n * cfg["batch_size"] * cfg["grad_accum"], epochs=cfg["epochs"],
                 max_grad_norm_before_clipping=max(norms), first_grad_norm=norms[0],
                 zero_grad_steps=norms.count(0), first_policy_reference_delta=first_delta,
                 train_s=summary["train_s"], elapsed_s=summary["elapsed_s"],
                 final_lr=steps[-1]["learning_rate"]), history, details)


def improvements(history):
    """只对实际更新后的验证点按目标损失选优。同值沿用较早者。"""
    running = []
    for point in history:
        if point["step"] and (not running or point["loss"] < running[-1]["loss"]):
            running.append(point)
    return running


def snapshots(home, name, spec, summary, history, events, shapes, final_lr):
    cfg = spec["config"]
    ck = home / "checkpoints" / name
    log = home / "logs" / name
    progress = read(log / "progress.json")
    fields(summary, {k: v for k, v in progress.items() if k != "elapsed_s"}, "最后进度")
    require(summary["elapsed_s"] >= progress["elapsed_s"] > 0, "最终耗时早于最后进度")
    picked = improvements(history)
    require(picked, "缺少训练更新后的验证点")
    same([v["step"] for v in improvements([dict(v, loss=v["recorded_loss"]) for v in history])],
         [v["step"] for v in picked], "日志与复算的选优步骤")
    same([p["step"] for p in events["checkpoint"]], [p["step"] for p in picked], "历次最佳验证步")
    saved = []
    for event, point in zip(events["checkpoint"], picked, strict=True):
        step = point["step"]
        folder = ck / f"best-{step:05d}"
        adapter_config(folder, cfg)
        state = read_adapter(folder / WEIGHTS, shapes)
        best = dict(directory=folder.name, step=step, loss=point["recorded_loss"],
                    epoch=math.ceil(step * cfg["epochs"] / summary["steps"]), sha256=state["sha256"])
        fields(event, best, "最佳点事件 " + str(step))
        saved.append(dict(step=step, **state))
    same(summary["best"], best, "发布检查点")
    finished, = events["finished"]
    fields(finished, dict(best=best, step=summary["steps"], duration=summary["elapsed_s"]), "完成事件")
    published = home / "adapters" / name
    same(adapter_config(published, cfg), adapter_config(folder, cfg), "发布配置")
    same(sha256(published / WEIGHTS), best["sha256"], "发布权重 SHA-256")
    last = read_last(ck / "last.pt", shapes, progress, digest(spec), cfg, final_lr)
    same(last["tensor_digest"], summary["final_tensor_digest"], "末步张量摘要")
    if best["step"] == summary["steps"]:
        same(state["tensor_digest"], last["tensor_digest"], "末步与最佳张量摘要")
    require(summary["initial_tensor_digest"] != last["tensor_digest"], "末步张量未改变")
    require(summary["initial_tensor_digest"] != state["tensor_digest"], "发布张量未改变")
    return dict(best=best, checkpoints=saved, last=last, initial_adapter_sha256=spec["initial"])


def audit_reload(path, name, val, chosen, cache, summary, spec):
    cfg = spec["config"]
    data = read(path)
    records = data["records"]
    fields(data, dict(name=name, scope="validation only", n=cfg["validation"],
                      step=summary["best"]["step"], adapter_sha256=summary["best"]["sha256"],
                      changed_B_tensors=summary["parameters"]["lora_modules"],
                      trainable=summary["parameters"]["trainable"]), path.name)
    same(len(records), cfg["validation"], "重载验证记录数")
    same([r["id"] for r in records], [e.id for batch in val for e in batch], "重载验证顺序")
    positions = ((e, len(group)) for group in val for e in group)
    correct = {"base": 0, "initial": 0, "current": 0}
    flips, mismatch, flips_initial = 0, 0, 0
    for row, target, (item, n) in zip(records, chosen, positions, strict=True):
        same(row["truth"], item.truth, f"{item.id} 重载标签")
        for mode in ("base", "current", "initial"):
            node = row[mode]
            p = score(node)
            valid_pair(p, f"{item.id} {mode}")
            action = "Y" if p[0] > p[1] else "N"
            fields(node, dict(choice=action, prefix_tokens=item.tokens - 2, batch_n=n), f"{item.id} {mode}")
            require(p[0] <= node["action_Y"] <= 0 and p[1] <= node["action_N"] <= 0,
                    f"{item.id} EOS 后的联合对数概率异常")
            correct[mode] += int(action == item.truth)
        if not cfg["initial"]:
            same(row["base"], row["initial"], f"{item.id} 初始策略")
        flips += int(row["base"]["choice"] != row["current"]["choice"])
        flips_initial += int(row["initial"]["choice"] != row["current"]["choice"])
        mismatch += int((target["logp_Y"] > target["logp_N"]) != (row["current"]["choice"] == "Y"))
    current = [score(r["current"]) for r in records]
    saved = distance(current, [score(r) for r in chosen])
    base = distance(current, [score(r["base"]) for r in records])
    initial = distance([score(r["initial"]) for r in records], [cache["values"][r["id"]] for r in records])
    measures = dict(changed_vs_base=flips, mismatch_choices=mismatch, base_correct=correct["base"],
                    adapter_correct=correct["current"], max_abs_saved_vs_reloaded=saved,
                    max_abs_vs_base=base, max_abs_reference_rebatch=initial)
    fields(data, measures, path.name)
    require(saved <= 0.15 and mismatch == 0, f"{path.name} 重载未复现保存点，差 {saved}，翻转 {mismatch}")
    require(initial <= 0.15 and base >= 1e-4, f"{path.name} 初始或底座对照异常")
    # reload_check.py 只保留禁用后复测的汇总值，不能据此声称独立重算了该项。
    require(0 <= data["max_abs_disabled_vs_original"] <= 0.05, "禁用适配器对照异常")
    require(cfg["examples"] < 640 or flips > 0, "正式运行在验证集相对底座未改变动作")
    return dict(file=path.name, sha256=sha256(path), n=len(records), **measures,
                changed_vs_initial=flips_initial, initial_correct=correct["initial"],
                same_logged_versions=data["versions"] == spec["versions"],
                disabled_delta_reported_only=data["max_abs_disabled_vs_original"])


def audit(name, home=HOME):
    out = dict(run=name, status="FAIL", max_abs_errors=dict(training={}, validation={}, learning_rate=0))
    try:
        log = home / "logs" / name_of(name)
        require(log.is_dir(), f"找不到日志目录 {name}")
        events_file = log / "events.jsonl"
        if not (log / "summary.json").is_file():
            if events_file.is_file():
                tail = events_file.read_bytes().splitlines()
                try:
                    final_kind = json.loads(tail[-1]).get("kind") if tail else ""
                except (ValueError, UnicodeDecodeError):
                    final_kind = ""  # 写入中的末行还不完整
                if final_kind == "aborted":
                    raise ValueError("训练记录以 aborted 结束，缺少完成摘要")
            out.update(status="INCOMPLETE", reason="尚无 summary.json，不能判定训练或重载完成")
            return out
        raw = lines(events_file)
        if not raw or raw[-1]["kind"] != "finished":
            if raw and raw[-1]["kind"] == "aborted":
                raise ValueError("最后事件为 aborted")
            out.update(status="INCOMPLETE", reason="缺少末尾 finished 事件")
            return out
        reloads = [log / "reload.json", *sorted(log.glob("reload-*.json"))]
        if not reloads[0].is_file():
            out.update(status="INCOMPLETE", reason="训练已写入摘要，缺少独立重载记录 reload.json")
            return out
        events = active_events(raw)
        summary = read(log / "summary.json")
        spec, shapes, counts, config = check_source(home, log, raw, summary)
        cfg = spec["config"]
        samples = corpus(home, cfg, spec["freeze_sha"])
        ids, train, plan, val = schedule(samples, cfg)
        same(read(log / "ids.json"), ids, "抽样及训练顺序")
        out.update(config=config, objective=cfg["objective"], seed=cfg["seed"], parameters=counts,
                   settings={k: cfg[k] for k in ("beta", "batch_size", "grad_accum", "score_batch",
                                                 "rank", "alpha", "targets", "initial", "lr", "warmup_ratio")},
                   freeze_sha256=spec["freeze_sha"], schedule_sha256=ids["step_order_sha256"],
                   train=stats_for(train), val=stats_for([x for group in val for x in group]),
                   resumed_at=[e["step"] for e in events["resumed"]], earlier_aborts=len(events["aborted"]))
        cache = read(log / "reference.json")
        out["reference"] = verify_reference(cache, spec, plan, val)
        out["probes"] = check_probes(log, train, plan[0][1][0], cfg, cache, summary)
        training, history, scores = audit_steps(log, plan, val, cache, cfg, summary, events, out["max_abs_errors"])
        out.update(training=training, validation=history)
        out["artifacts"] = snapshots(home, name, spec, summary, history, events, shapes, training["final_lr"])
        out["reloads"] = [audit_reload(f, name, val, scores[summary["best"]["step"]], cache, summary, spec)
                          for f in reloads]
        out["log_sha256"] = {f.name: sha256(f) for f in sorted(log.iterdir())
                             if f.suffix in (".json", ".jsonl") and f.name != "gpu.jsonl"}
        out["status"] = "PASS"
    except Exception as ex:
        out["reason"] = f"{type(ex).__name__} {ex}"
    return out


def report_path(filename):
    require(re.fullmatch(r"[\w-]{1,80}\.json", filename, re.UNICODE), "报告需为本目录内的简单 .json 文件名")
    path = HERE / filename
    require(not path.is_symlink() and not path.is_reserved(), "报告路径无效")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", default=["smoke02"], metavar="RUN", help="logs 下的实验名，可传多个")
    parser.add_argument("--json", action="store_true", help="向标准输出打印完整 JSON")
    parser.add_argument("--report", metavar="NAME.json", help="仅在脚本目录写 JSON 报告")
    args = parser.parse_args()
    if len(set(args.runs)) != len(args.runs):
        parser.error("同一次复核不能重复实验名")
    if args.report:
        try:
            dest = report_path(args.report)
        except ValueError as ex:
            parser.error(str(ex))
    results = [audit(name) for name in args.runs]
    passed = all(item["status"] == "PASS" for item in results)
    report = dict(scope=SCOPE, created_utc=datetime.now(timezone.utc).isoformat(), python=sys.version.split()[0],
                  all_passed=passed, tolerances_abs_rel=NUMBER_ERRORS,
                  script_sha256={f.name: sha256(f) for f in sorted(HERE.glob("*.py"))}, runs=results)
    contents = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.report:
        # 原子替换仅限本目录具名 JSON。不会跟随目标文件的硬链接写入其他位置。
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile("w", encoding="utf8", dir=HERE, delete=False) as tmp:
            tmp.write(contents)
        Path(tmp.name).replace(dest)
    if args.json:
        print(contents, end="")
    else:
        print(SCOPE)
        for item in results:
            print(f"{item['run']}  {item['status']}", end="  ")
            if item["status"] != "PASS":
                print(item["reason"])
                continue
            best = item["artifacts"]["best"]
            reload = item["reloads"][0]
            errors = item["max_abs_errors"]
            print(f"{item['training']['steps']} 步，最佳第 {best['step']} 步，验证 loss {best['loss']:.9g}，"
                  f"训练/验证 loss 最大误差 {errors['training']['loss']:.3g}/{errors['validation']['loss']:.3g}，"
                  f"重载动作不符 {reload['mismatch_choices']}/{reload['n']}，"
                  f"相对底座翻转 {reload['changed_vs_base']}/{reload['n']}")
        if args.report:
            print(f"已写入 {dest}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
