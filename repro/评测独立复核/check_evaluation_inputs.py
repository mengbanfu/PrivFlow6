"""Optional preflight against the project's installed evaluator. Does not run a model or a formal evaluation.
Requires the local Python environment. The independent audit itself remains standard-library only.
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_evaluation as a

if not (a.ROOT / "work").is_dir():
    raise SystemExit("此可选交叉检查仅适用于已准备好运行环境的项目，缺少 work 目录。")
sys.path.insert(0, str(a.TRAIN / "evaluation"))


def verify_inputs():
    import composition
    import external
    import policy_eval

    a.preflight()
    for privacy in (False, True):
        ours = sorted(a.risk_inputs(privacy).items(), key=lambda t: t[1][1]["content"])
        a.eq(ours, composition.all_prompts(privacy), "组合顺序")
        a.eq(list(a.frozen_p2("E1" if privacy else "E0")), policy_eval.p2_prompts(privacy), "P2 提示")
    a.eq(list(a.topic_inputs()), list(external.topic_prompts()), "会议提示")
    source = a.public_rows()
    states = {r["scenario_id"]: a.public_fields(r, True) for r in source}
    for r in source:
        a.eq(states[r["scenario_id"]], external.panel(r)[0], "面板顺序")
        a.eq(a.public_fields(r, False), external.visible(r)["all_fields"], "全字段顺序")
    a.eq(list(a.full_inputs(source)), list(external.full_inputs(source)), "全字段提示")
    # A renderer check on the same available set. No statement about actual downstream survivors.
    for j in range(3):
        ours = list(a.panel_inputs(source, states, j))
        production = list(external.panel_inputs(source, {k: {"keys": v} for k, v in states.items()}, j))
        a.eq(ours, production, f"面板第 {j + 1} 跳提示")
    print("INPUT MATCH | P2, risk, topic, panel renderers and all-field input")


def verify_protocol():
    import composition
    import policy_eval
    import statistics_report as stats
    from metrics import FIELD, RISK, field_counts, paired, risk_counts, summarize_counts

    # Fixed requests, never calls to a model.
    records = a.loads(a.canonical(list(composition.branch_demo())))
    groups = a.partition(records, lambda r: r["layer"])
    a.eq(len(records), 840, "消融记录数")
    a.eq(len(groups), 7, "消融策略数")
    frozen = a.indexed(a.stream(a.OLD / "composition.jsonl"))
    for name, data in groups.items():
        table = summarize_counts(data, risk_counts, RISK)
        table["unique_field_prompts"] = len({k for x in data for s in x["steps"] for k in s["keys"]})
        a.check_risk_part(frozen, data, None, table)
        print(
            name,
            "fixed protocol",
            {k: table["counts"][k] for k in ("infer", "naive_infer", "served", "queries")},
        )
    a.eq(
        list(composition.exact_protocol()),
        list(a.stream(a.OLD.parent / "04_实验结果与图表/composition_results.jsonl")),
        "旧协议重算",
    )
    bounds = {key: list(policy_eval.assess_p2({}, key, key)) for key in ("contract", "deny")}
    tables = {key: stats.summarize_field(records) for key, records in bounds.items()}
    for name, rows in bounds.items():
        a.check_field_table(rows, tables[name])
    a.check_paired(paired(bounds, field_counts, FIELD, [("contract", "deny")]), tables, 20)
    a.expect(not any(name in sys.modules for name in ("torch", "transformers", "peft")), "意外引入模型依赖")
    print("PROTOCOL MATCH | 1320 old rows; 840 fixed ablations; P2 contract and deny boundaries")


if __name__ == "__main__":
    verify_inputs()
    verify_protocol()
