"""Read-only source logs, stable derived tables for the six planned non-smoke runs."""

from __future__ import annotations
import argparse
import hashlib
import json
import csv
import io
import math
import statistics
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "04_模型训练"
OUT = ROOT / "05_实验结果与图表" / "训练对照"
LOG = TRAIN / "logs"
RUNS = {
    "dpo": "主 DPO",
    "sft": "SFT",
    "dpo640": "DPO 640 对",
    "dpo2": "DPO 种子二",
    "dpo3": "DPO 种子三",
    "sft_dpo": "SFT → DPO",
}


def read(p):
    return json.loads(p.read_text("utf8"))


def rows(p):
    return [json.loads(x) for x in p.read_text("utf8").splitlines() if x.strip()]


def sha(path):
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def pct(v, n=2):
    return f"{v:.{n}%}" if v is not None else "无分母"


def fmt(sec):
    n = round(sec)
    return (f"{n // 3600} 时 " if n >= 3600 else "") + f"{n // 60 % 60} 分 {n % 60:02d} 秒"


def mean(seq):
    return statistics.mean(list(seq))


def counts(records, truth):
    out = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    for x in records:
        send = x["logp_Y"] > x["logp_N"]
        y = truth[x["id"]] == "Y"
        out[("T" if send == y else "F") + ("P" if send else "N")] += 1
    return out


def get_run(name):
    p = LOG / name
    summary = read(p / "summary.json")
    manifest = read(p / "spec.json")
    cfg = read(p / "config.json")
    assert cfg == summary["config"] == manifest["config"] == read(TRAIN / "configs" / (name + ".json"))
    assert all(sha(ROOT / key) == v for key, v in manifest["code"].items())
    assert summary["freeze_sha"] == sha(TRAIN / "datasets/P2/freeze.json")
    steps = rows(p / "steps.jsonl")
    epochs = rows(p / "epochs.jsonl")
    valid = rows(p / "validation.jsonl")
    raw = rows(p / "val_rows.jsonl")
    telemetry = rows(p / "gpu.jsonl")
    reload = read(p / "reload.json")
    events = rows(p / "events.jsonl")
    checks = read(p / "reference_check.json")
    masks = read(p / "mask_check.json")
    truth = {r["id"]: r["chosen"][0]["content"] for r in rows(TRAIN / "datasets/P2/val.jsonl")}
    assert len(truth) == 240 == cfg["validation"]
    assert len(raw) == len(valid)
    assert (
        len(steps)
        == summary["step"]
        == cfg["epochs"] * cfg["examples"] // (cfg["batch_size"] * cfg["grad_accum"])
    )
    assert [s["step"] for s in steps] == list(range(1, len(steps) + 1))
    assert all(
        s["grad_norm"] >= 0 and all(math.isfinite(x) for x in s.values() if isinstance(x, float))
        for s in steps
    )
    assert sum(s["grad_norm"] > 0 for s in steps) > 0
    assert abs(sum(e["training_seconds"] for e in epochs) - summary["train_s"]) < 1e-3
    assert (
        min(valid[1:], key=lambda x: (x["loss"], x["step"]))["step"]
        == summary["best"]["step"]
        == reload["step"]
    )
    assert (
        sha(TRAIN / "adapters" / name / "adapter_model.safetensors")
        == reload["adapter_sha256"]
        == summary["best"]["sha256"]
    )
    assert not reload["mismatch_choices"] and reload["changed_vs_base"] and reload["n"] == cfg["validation"]
    assert checks["sha256"] == summary["ref_sha"] == sha(p / "reference.json")
    assert checks["max_abs"] < 0.15 and masks["loss_tokens_per_sequence"] == 2
    assert events[-1]["kind"] == "finished"
    for v, r in zip(valid, raw, strict=True):
        assert v["step"] == r["step"]
        assert len(r["records"]) == len(truth) and set(x["id"] for x in r["records"]) == set(truth)
        c = counts(r["records"], truth)
        assert abs((c["TP"] + c["TN"]) / len(truth) - v["pref_accuracy"]) < 1e-6
        v.update(c)
        v["released"] = int(v["step"] == summary["best"]["step"])
    selected = next(x for x in valid if x["released"])
    assert selected["TP"] + selected["TN"] == reload["adapter_correct"]

    def reduce(rows):
        return {
            k: mean(x[k] for x in rows)
            for k in (
                "loss",
                "dpo_loss",
                "margin",
                "reward_accuracy",
                "pref_accuracy",
                "chosen_logp",
                "rejected_logp",
                "step_s",
                "grad_norm",
            )
        }

    for e in epochs:
        sub = [r for r in steps if r["epoch"] == e["epoch"]]
        assert e["examples"] == sum(r["n"] for r in sub)
        e.update(reduce(sub))
    peak = max(x["device_used_MiB"] for x in telemetry if x.get("device_used_MiB") is not None)
    return dict(
        run=name,
        label=RUNS[name],
        start=events[0]["utc"],
        finished=summary["finished_utc"],
        config=cfg,
        parameters=read(p / "parameters.json"),
        steps=len(steps),
        training=reduce(steps),
        elapsed_s=summary["elapsed_s"],
        train_s=summary["train_s"],
        ref_s=summary["ref_s"],
        full_peak_allocated_MiB=summary["full_peak_allocated_MiB"],
        full_peak_reserved_MiB=summary["full_peak_reserved_MiB"],
        peak_allocated_MiB=summary["peak_allocated_MiB"],
        peak_reserved_MiB=summary["peak_reserved_MiB"],
        peak_device_sample_MiB=peak,
        samples=len(telemetry),
        gradient_min=min(x["grad_norm"] for x in steps),
        gradient_max=max(x["grad_norm"] for x in steps),
        nonzero_gradient=sum(x["grad_norm"] > 0 for x in steps),
        epochs=epochs,
        validation=valid,
        best=selected,
        steps_sha256=sha(p / "steps.jsonl"),
        mask_check=masks["max_abs"],
        reference_check=checks["max_abs"],
        reload={k: v for k, v in reload.items() if k not in ("versions", "records")},
    )


def digest(names=RUNS):
    by_name = {k: get_run(k) for k in names}
    return dict(
        runs=by_name,
        totals={
            "runs": len(by_name),
            **{k: sum(j[k] for j in by_name.values()) for k in ["elapsed_s", "train_s", "ref_s", "steps"]},
            "pair_exposures": sum(j["config"]["examples"] * j["config"]["epochs"] for j in by_name.values()),
            "peak_allocated_MiB": max(j["full_peak_allocated_MiB"] for j in by_name.values()),
            "device_sample_peak_MiB": max(j["peak_device_sample_MiB"] for j in by_name.values()),
        },
    )


def persist(path, content, check):
    data = content.encode("utf8")
    if check or path.exists():
        if not path.is_file() or path.read_bytes() != data:
            raise RuntimeError("文件缺失或不同于原始训练日志 " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def csv_text(records):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return "\ufeff" + f.getvalue()


def report(data):
    main = data["runs"]["dpo"]
    tot = data["totals"]
    release = main["best"]
    r = main["reload"]
    s = [
        "# 训练与独立重载实测",
        "",
        "本页由逐步日志、训练进程计时、验证记录和独立重载记录计算。所有判对数字都来自 240 道验证题，正式测试另表报告。",
        "",
        f"主实验在 Qwen3-1.7B 上训练 {main['parameters']['trainable']:,} 个参数，共 {main['steps']} 步。进程用时 {fmt(main['elapsed_s'])}。其中参考概率预计算 {fmt(main['ref_s'])}，实际优化 {fmt(main['train_s'])}。进程分配峰值 {main['full_peak_allocated_MiB']:,.2f} MiB，单看优化循环为 {main['peak_allocated_MiB']:,.2f} MiB。整卡在 {main['samples']} 次采样中最高为 {main['peak_device_sample_MiB']:,.0f} MiB。",
        "",
        f"主 DPO 第 {release['step']} 步的验证损失最低，为 {release['loss']:.6f}。独立加载发布的 Adapter 后，正确动作由 {r['base_correct']} 增至 {r['adapter_correct']}，与底座相比改变 {r['changed_vs_base']} 个动作。与保存点对照，动作差异 {r['mismatch_choices']} 个，最大绝对分数差 {r['max_abs_saved_vs_reloaded']:.3g}。",
        "",
        "## 不同路线",
        "",
        "|路线|训练对 × 轮|步数|进程用时|预计算秒|优化秒|进程峰值 MiB|整卡采样 MiB|",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for name, x in data["runs"].items():
        c = x["config"]
        s.append(
            f"|{x['label']}|{c['examples']} × {c['epochs']}|{x['steps']}|{fmt(x['elapsed_s'])}|{x['ref_s']:.1f}|{x['train_s']:.1f}|{x['full_peak_allocated_MiB']:.1f}|{x['peak_device_sample_MiB']:.0f}|"
        )
    s.extend(
        [
            "",
            f"以上 {tot['runs']} 个进程分别计时，合计 {fmt(tot['elapsed_s'])}，累计 {tot['steps']} 个优化步，训练样例重复进入优化器 {tot['pair_exposures']:,} 次。样例暴露次数包括跨路线复用，独立训练池仍只有 2,400 对。串联路线所列耗时只包括从已保存 SFT 继续训练的新增成本。",
            "",
            "进程计时包括训练器记录的加载准备、预计算、训练、阶段验证与保存，不包括环境搭建、独立重载、评测和网页启动。单轮列是优化循环累计时间。显存按二进制 MiB 报告。进程分配取 PyTorch 峰值，进程保留含缓存，整卡是 nvidia-smi 的离散采样且含其他进程，可能漏掉两次采样之间的峰值。没有把设备功率采样换算成电费。",
            "",
            "## 验证与选择",
            "",
            "|路线|种子|发布步|验证目标|动作正确|必要项命中 / 106|误发 / 134|相对底座翻转|重载不符|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, x in data["runs"].items():
        v = x["best"]
        y = x["reload"]
        s.append(
            f"|{x['label']}|{x['config']['seed']}|{v['step']}|{v['loss']:.5f}|{y['adapter_correct']}/240|{v['TP']}|{v['FP']}|{y['changed_vs_base']}|{y['mismatch_choices']}|"
        )
    s.extend(
        [
            "",
            "原始底座答对 104/240，命中必要项 104/106，误发 134/134。各路线只在更新后验证点按自身目标损失选最低者。DPO 优化相对于参考策略的偏好差，SFT 优化正确动作及结束符的负对数概率。两条路线的损失数值不可直接排名。SFT 记录的奖励差仅作诊断，SFT → DPO 以冻结 SFT 为参考。",
            "",
            "## 主实验每次验证",
            "",
            "|步数|验证损失|奖励差|方向胜率|动作正确率|漏项|误发|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for x in main["validation"]:
        s.append(
            f"|{x['step']}|{x['loss']:.5f}|{x['margin']:.4f}|{pct(x['reward_accuracy'])}|{pct(x['pref_accuracy'])}|{x['FN']}|{x['FP']}|"
        )
    s.extend(
        [
            "",
            "在第 0 步，策略和参考一致，每对奖励差为零，方向胜率按严格大于零计为 0。方向变好不等于绝对动作已经正确。主实验第 600 步的准确率高于第 300 步，验证损失也更高。不能看完结果改换选模准则。",
            "",
            "## 复核入口",
            "",
            "- [分轮优化](分轮优化.csv) 与 [验证明细](验证明细.csv) 记录损失、奖励差、动作准确率及偏好和非偏好序列的条件 log p。训练是每批 8 对的等权平均，验证按全部 240 题计算。",
            "- [机器可读摘要](训练汇总.json) 同时包含逐步文件指纹、梯度上下限、参考和掩码核查、适配器哈希及独立重载差异。原始文件位于 04_模型训练/logs 的同名目录。smoke01 与 smoke02 均未计入以上训练路线。",
            "- [生成脚本](../../11_复现实验与质量核验/training_digest.py) 支持 --check。另一份 [独立验证程序](../../11_复现实验与质量核验/训练独立复核/audit_training.py) 直接从成对概率、批次顺序和冻结参考重算。",
            "",
        ]
    )
    return "\n".join(s)


def export(out, data, check):
    persist(
        out / "训练汇总.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", check
    )
    for field, f in [("epochs", "分轮优化"), ("validation", "验证明细")]:
        records = [dict(run=name, **z) for name, x in data["runs"].items() for z in x[field]]
        persist(out / (f + ".csv"), csv_text(records), check)
    persist(out / "训练实测.md", report(data), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--preview", action="store_true", help="Only dpo, write solely under work/preview.")
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("不能关闭断言")
    stats = digest(["dpo"] if args.preview else RUNS)
    export(ROOT / "work/preview/train" if args.preview else OUT, stats, args.check)
    print(stats["totals"])
