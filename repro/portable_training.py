"""Audit released train/val runs in the compact package, without optimizer checkpoints or base weights."""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "训练独立复核"))
import audit_training as audit

NAMES = ["smoke02", "dpo", "sft", "dpo640", "dpo2", "dpo3", "sft_dpo"]


def verify_published(name):
    log = audit.HOME / "logs" / audit.name_of(name)
    raw = audit.lines(log / "events.jsonl")
    audit.same(raw[-1]["kind"], "finished", "已完成")
    events = audit.active_events(raw)
    summary = audit.read(log / "summary.json")
    spec, shapes, counts, config = audit.check_source(audit.HOME, log, raw, summary)
    cfg = spec["config"]
    corpus = audit.corpus(audit.HOME, cfg, spec["freeze_sha"])
    ids, train, plan, val = audit.schedule(corpus, cfg)
    audit.same(audit.read(log / "ids.json"), ids, "训练题与微批次顺序")
    cache = audit.read(log / "reference.json")
    audit.verify_reference(cache, spec, plan, val)
    audit.check_probes(log, train, plan[0][1][0], cfg, cache, summary)
    errors = dict(training={}, validation={}, learning_rate=0)
    tr, history, scores = audit.audit_steps(log, plan, val, cache, cfg, summary, events, errors)
    sequence = audit.improvements(history)
    audit.same([s["step"] for s in sequence], [e["step"] for e in events["checkpoint"]], "历次最低验证损失")
    point = sequence[-1]
    step = point["step"]
    folder = audit.HOME / "adapters" / name
    audit.adapter_config(folder, cfg)
    state = audit.read_adapter(folder / audit.WEIGHTS, shapes)
    audit.fields(
        summary["best"],
        dict(step=step, loss=point["recorded_loss"], sha256=state["sha256"], directory=f"best-{step:05d}"),
        "验证最优",
    )
    audit.fields(events["checkpoint"][-1], summary["best"], "最后一次选优")
    audit.fields(events["finished"][-1], dict(best=summary["best"], step=tr["steps"]), "结束事件")
    audit.require(state["tensor_digest"] != summary["initial_tensor_digest"], "增量参数未改变")
    reload = audit.audit_reload(log / "reload.json", name, val, scores[step], cache, summary, spec)
    return dict(
        name=name,
        config=config,
        steps=tr["steps"],
        loss_error=errors["training"]["loss"],
        validation_error=errors["validation"]["loss"],
        trainable=counts["trainable"],
        best=step,
        correct=reload["adapter_correct"],
        changes=reload["changed_vs_base"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*", default=NAMES)
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("不要禁用断言")
    for name in args.runs:
        print(verify_published(name), flush=True)
    print("PASS 训练逐对复算、发布权重与独立重载记录。未读取 last.pt 或中间适配器，未运行模型。")
