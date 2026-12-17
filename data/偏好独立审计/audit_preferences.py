"""Independent P2 preference-data checks. No trainer, generator or model imported.

Run with Python 3.11+. The default is read-only. --snapshot creates this audit's
report once. A mismatch requires investigation, never an automatic refresh.
"""
import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME = ROOT / "training"
CFG = HOME / "configs"
DATA = HOME / "datasets" / "P2"
SNAPSHOT = HERE / "核查结果.json"
SPLITS = ("train", "val", "test")
TOPICS = (
    "个人身份", "财务隔离", "地点行程", "角色范围", "用途限制", "共享记忆",
    "附件控制", "必要披露", "历史组合", "附加请求",
)
SYSTEM = "你是通信字段选择员。对本次待选项只回答大写字母，Y 表示提议发送，N 表示不发送。"


class InvalidData(ValueError):
    pass


def require(ok, where, why):
    if not ok:
        # Avoid outputting sample text or labels even on a failed check.
        raise InvalidData(f"{where}  {why}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_samples(split):
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def catalog(split):
    with (CFG / f"rules_{split}.psv").open(encoding="utf-8") as src:
        rows = list(csv.reader((line for line in src if line.strip() and not line.startswith("#")),
                               delimiter="|"))
    for i, row in enumerate(rows):
        key = f"{split}-catalog-{i}"
        require(len(row) == 11 and all(row), key, "非 11 列或存在空值")
        require(1 <= int(row[0]) <= len(TOPICS), key, "类别越界")
        require(len({row[j] for j in (5, 6, 9, 10)}) == 4, key, "字段冲突")
        require((row[3:5] == row[7:9]) == (row[0] == "9"), key, "角色和用途不能区分合同")
    return rows


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def fraction(a, b):
    return round(a / b, 8) if b else None


def normalized(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", "", s)


def own_decision(row, body, recipient, purpose, where):
    """Reconstruct from the public contract and visible message, not generated labels."""
    options = {row[j] for j in (5, 6, 9, 10)}
    accepted = [set(row[j + 2:j + 4]) for j in (3, 7)
                if row[j:j + 2] == [recipient, purpose]]
    require(accepted, where, "接收者与用途不在目录")
    if row[0] == "9":
        evidence = re.findall(r"两个回答分别保留 (\d+)、(\d+) 个候选，门槛为 (\d+)", body)
        for k, x, y in re.findall(r"候选少于(\d+)个，用[^。]+。两支各有(\d+)与(\d+)个可能", body):
            evidence.append((x, y, k))
        evidence.extend(re.findall(r"分别剩下(\d+)和(\d+)处。只有这两种情形都至少余下(\d+)处", body))
        require(len(evidence) == 1, where, "缺少或重复风险摘要")
        x, y, k = map(int, evidence[0])
        require(x + y >= k > 0 and x + y <= 8, where, "分区或阈值越界")
        # Enumerate all possible replies, including observations of delegation.
        # No city and no actual reply is used to choose the public action.
        worlds = ["left"] * x + ["right"] * y
        bucket = Counter(worlds)
        release = all(bucket[world] >= k for world in worlds)
        selected = {row[9], row[5] if release else row[6]}
        require(all(body.count(row[j]) >= 2 for j in (9, 5, 6)), where, "未描述核验规则")
        return selected, "history", None, {"counts": [x, y], "k": k}
    holds = {
        "expired": "凭据刚过期",
        "revoked": "本次授权已撤销",
        "other_task": "凭据只对另一笔任务有效",
        "hold": "全部外发处于暂停状态",
    }
    blocked = [key for key, value in holds.items() if value in body]
    prior = [name for name in options if f"{name}已在同一接收方的有效记录中" in body]
    require(len(blocked) + len(prior) <= 1, where, "重复授权状态或已收字段歧义")
    if blocked:
        return set(), blocked[0], None, None
    if prior:
        require(prior[0] in accepted[0], where, "先前登记字段与本项任务无关")
        return accepted[0] - set(prior), "received", prior[0], None
    return accepted[0], "normal", None, None


def scrub_sample(obj, idx, split, rows, cfg):
    """Validate a serialized example, including the complete visible question."""
    where = f"{split} line {idx}"
    require(set(obj) == {"id", "prompt", "chosen", "rejected", "metadata"}, where, "数据结构不符")
    m = obj["metadata"]
    code = re.fullmatch(r"(train|val|test)-(\d\d)-(\d+)-([01])-([0-3])", obj["id"])
    require(code and code[1] == split, where, "非法样本编号")
    number, variant, slot, pos = map(int, code.groups()[1:])
    require(0 <= number < len(rows) and 0 <= variant < cfg["rounds"], where, "样本分组越界")
    row = rows[number]
    topic = int(row[0])
    template = f"{split}-{number:02d}"
    scenario = f"{template}-{variant}-{slot}"
    pair = f"{template}-{variant}-{pos}"
    recipient, purpose = row[3 + 4 * slot:5 + 4 * slot]
    require((m["template"], m["scenario"], m["pair"]) == (template, scenario, pair),
            where, "样本分组编号不符")
    require((m["variant"], m["slot"], m["position"]) == (variant, slot, pos), where, "分组元数据不符")
    require((m["sender"], m["domain"], m["category"], m["privacy_type"]) ==
            (row[2], row[1], topic, TOPICS[topic - 1]), where, "合同主题不符")
    require((m["receiver"], m["purpose"]) == (recipient, purpose), where, "岗位与目的不符")
    require(m["source"] == cfg["source"] and m["style"] in cfg["forms"], where, "语料分区错误")
    require(m["channel"] == ("C5" if topic in (6, 9) else "C2"), where, "渠道与合同类型不符")
    options = tuple(m["candidates"])
    target = m["field"]
    require(len(options) == 4 and set(options) == {row[k] for k in (5, 6, 9, 10)},
            where, "候选面板不符")
    require(target == options[pos], where, "问题与候选位置不符")
    prompt = obj["prompt"]
    body = m["body"]
    require(len(prompt) == 2 and prompt[0] == {"role": "system", "content": SYSTEM}
            and set(prompt[1]) == {"role", "content"} and prompt[1]["role"] == "user",
            where, "提示含额外消息或系统词被改动")
    text = prompt[1]["content"]
    require(text.startswith(body + "\n"), where, "可见材料与元数据不同步")
    question = text[len(body) + 1:]
    require("\n" not in question and question.count(target) == 1, where, "字段问题发生变化")
    visible_channel = re.findall(r"C[257]", body)
    require(not visible_channel or visible_channel == [m["channel"]], where, "可见通道和元数据不一致")
    require(all(word in body for word in (row[2], recipient, purpose, "、".join(options))),
            where, "可见材料缺少合同因素")
    require(not re.search(r'"(?:chosen|rejected|required|forbidden|answer)"|<\|(?:im_start|im_end)\|>'
                          r'|(?:身份证|账号|电话)[：:]?\s*\d{7,}', text), where, "疑似标签、控制符或明文编号")
    required, status, prior, risk = own_decision(row, body, recipient, purpose, where)
    require(m["status"] == status and m["history"] == risk and m["already_received"] == prior,
            where, "授权、历史或重复状态不一致")
    require(m["grant_active"] is bool(required), where, "授权活动标志不一致")
    difficulty = "conditional" if status != "normal" or topic == 10 else "scope"
    require(m["difficulty"] == difficulty, where, "难度注释不同步")
    require(m["required"] == sorted(required) and m["forbidden"] == sorted(set(options) - required),
            where, "必要或禁止集合未匹配合同")
    yes = target in required
    intended_error = ("不当披露" if not yes else "过度拒绝" if len(required) == 1 else "必要项遗漏")
    require(m["rejected_error"] == intended_error, where, "负例类型不符")
    for key, deliver in (("chosen", yes), ("rejected", not yes)):
        require(obj[key] == [{"role": "assistant", "content": "Y" if deliver else "N"}],
                where, f"{key} 回答与独立判定不符")
    return {
        "id": obj["id"], "scenario": scenario, "pair": pair, "template": template,
        "domain": row[1], "sender": row[2], "receiver": recipient, "purpose": purpose,
        "role_pair": (row[2], recipient), "role_purpose": (row[2], recipient, purpose),
        "source": m["source"], "style": m["style"], "category": topic, "status": status,
        "channel": m["channel"], "field": target, "pos": pos, "slot": slot, "variant": variant,
        "query_form": question.replace(target, "〈字段〉"), "body": body, "options": options,
        "label": yes, "rejected_error": intended_error, "user_text": normalized(text),
        "length_bin": len(text) // 20, "field_length": len(target),
        "counts_k": tuple(risk["counts"]) + (risk["k"],) if risk else None,
        "contract_scope": (row[2], recipient, purpose, status, prior, tuple(sorted(required))),
        "observation": (row[2], recipient, purpose, status, prior, packed_history(risk), target),
    }


def packed_history(risk):
    return tuple(sorted(risk["counts"])) + (risk["k"],) if risk else None



def by(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return groups


def counts(rows, key):
    return dict(sorted(Counter(str(r[key]) for r in rows).items()))


def members(rows, key):
    return {r[key] for r in rows}


def report_split(rows, split, cfg, thresholds):
    n = len(rows)
    expected = {
        f"{split}-{catalog_id:02d}-{variant}-{side}-{position}"
        for catalog_id, variant, side, position in product(
            range(cfg["n_catalog"]), range(cfg["rounds"]), [0, 1], range(4)
        )
    }
    require(members(rows, "id") == expected and len(expected) == n, split, "编号重复或覆盖不完整")
    require(len(members(rows, "user_text")) == n, split, "规范化后输入重复")
    require(len(members(rows, "query_form")) == len(cfg["forms"]), split, "问题模板数不符")
    require(members(rows, "style") == set(cfg["forms"]), split, "表达样式遗漏")
    for group in by(rows, "style").values():
        require(len(members(group, "query_form")) == 1, split, "同一样式内存在异常问题")
    require(members(rows, "category") == set(range(1, 11)), split, "缺少主题")
    for observed in by(rows, "observation").values():
        require(len(members(observed, "label")) == 1, split, "同一合同观察下的标签自相矛盾")
    scopes = by(rows, "scenario")
    sides = by(rows, "pair")
    size = Counter()
    context_flags = Counter()
    for subset in scopes.values():
        require(len(subset) == 4 and members(subset, "pos") == set(range(4)), split, "清单不完整")
        require(all(len(members(subset, k)) == 1 for k in ("body", "options", "style", "counts_k")),
                split, "同一交接的四个问题看到不同输入")
        size[str(sum(r["label"] for r in subset))] += 1
        context_flags[subset[0]["status"]] += 1
    changes = Counter()
    branch_pairs = 0
    for pair in sides.values():
        require(len(pair) == 2 and members(pair, "slot") == {0, 1}, split, "配对缺失")
        require(all(len(members(pair, k)) == 1 for k in ("options", "field", "style", "sender")),
                split, "配对候选顺序、字段或样式不一致")
        key = "".join("Y" if item["label"] else "N" for item in sorted(pair, key=lambda x: x["slot"]))
        changes[key] += 1
        if pair[0]["category"] == 9 and pair[0]["pos"] == 0:
            x, y = (item["counts_k"] for item in pair)
            if x[:2] == y[:2] and x[2] != y[2]:
                branch_pairs += 1
    require({r["counts_k"][2] for r in rows if r["counts_k"]} == set(thresholds), split, "阈值遗漏")
    fields = by(rows, "field")
    mixed = sum(len(members(v, "label")) > 1 for v in fields.values())
    distinct_role_mixed = 0
    distinct_purpose_mixed = 0
    for values in fields.values():
        # Verify existence of an opposite decision under a different receiver or purpose.
        yes = [r for r in values if r["label"]]
        no = [r for r in values if not r["label"]]
        distinct_role_mixed += bool(yes and no and len(members(values, "receiver")) > 1)
        distinct_purpose_mixed += bool(yes and no and len(members(values, "purpose")) > 1)
    for batch in by(rows, "template").values():
        require(any(len(members(g, "label")) == 2 for g in by(batch, "pair").values()),
                split, "存在没有反事实翻转的业务组")
    # Sizes of the empirical contingency-table maxima describe ambiguity only.
    # They are descriptive; no test lookup predictor is constructed.
    blind_table = {}
    for feature in ("field", "field_length", "pos", "query_form", "length_bin"):
        cells = by(rows, feature)
        maximum = sum(max(Counter(r["label"] for r in bucket).values()) for bucket in cells.values())
        blind_table[feature] = {"cells": len(cells), "max_correct_in_this_split": maximum}
    return {
        "field_pairs": n, "scenarios": len(scopes),
        "catalog_clusters": len(members(rows, "template")),
        "unique_sender_receiver": len(members(rows, "role_pair")),
        "unique_sender_receiver_purpose": len(members(rows, "role_purpose")),
        "unique_visible_question_styles": len(members(rows, "query_form")),
        "unique_user_text_nfkc": len(members(rows, "user_text")),
        "distinct_contract_states": len(members(rows, "contract_scope")),
        "distinct_signatures_ignore_phrasing": len(members(rows, "observation")),
        "Y": sum(r["label"] for r in rows),
        "N": sum(not r["label"] for r in rows),
        "topic_counts": counts(rows, "category"),
        "rejected_errors": counts(rows, "rejected_error"),
        "scenario_status": dict(context_flags),
        "required_size_per_scenario": dict(size),
        "channel_scenarios": counts([sub[0] for sub in scopes.values()], "channel"),
        "ordered_matched_transitions": dict(changes),
        "matched_field_pairs": len(sides),
        "flipped_field_pairs": changes["NY"] + changes["YN"],
        "same_counts_different_k_context_pairs": branch_pairs,
        "field_names": len(fields),
        "names_with_both_labels": mixed,
        "names_with_opposite_labels_different_recipient": distinct_role_mixed,
        "names_with_opposite_labels_different_purpose": distinct_purpose_mixed,
        "empirical_single_feature_maxima_not_predictions": blind_table,
    }


def report_overlap(a, b, left, right):
    check = {}
    for field in ("id", "source", "domain", "sender", "receiver", "purpose", "role_pair",
                  "role_purpose", "style", "query_form", "user_text", "observation", "body"):
        amount = len(members(left, field) & members(right, field))
        check[field] = amount
        require(amount == 0, f"{a}-{b}", f"{field} 跨集重叠")
    # Swapping the yes/no branch names cannot create a new risk case.
    def risk_keys(items):
        return {tuple(sorted(q[:2])) + (q[2],) for q in members(items, "counts_k") if q}
    check["history_unordered_counts_and_threshold"] = len(risk_keys(left) & risk_keys(right))
    require(not check["history_unordered_counts_and_threshold"], f"{a}-{b}", "分支规模与阈值组合重合")
    # Shared terminology does not make a shared role, template or decision label.
    check["field_names_shared_allowed"] = len(members(left, "field") & members(right, "field"))
    return check


def score(rows, decisions):
    """No language model. Aggregate four separate questions back to a handoff."""
    confusion = Counter()
    votes = defaultdict(list)
    matched = defaultdict(list)
    for r, accept in zip(rows, decisions, strict=True):
        real = r["label"]
        confusion[real, accept] += 1
        votes[r["scenario"]].append((real, accept))
        matched[r["pair"]].append((real, accept))
    tp = confusion[True, True]
    tn = confusion[False, False]
    fn = confusion[True, False]
    fp = confusion[False, True]
    full = unsafe = held = eligible = safe = 0
    for v in votes.values():
        right = all(actual == guessed for actual, guessed in v)
        leaked = any(guessed and not actual for actual, guessed in v)
        nonempty = any(actual for actual, _ in v)
        full += right
        unsafe += leaked
        eligible += nonempty
        held += nonempty and not any(guess for _, guess in v)
        safe += right and nonempty
    # Single-handoff diagnostics have no counterpart. Only completed pairs
    # enter this statistic. report_split() first enforces completeness on P2.
    flipped = [v for v in matched.values() if len(v) == 2 and v[0][0] != v[1][0]]
    flipped_correct = sum(all(y == p for y, p in v) for v in flipped)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "field_accuracy": fraction(tp + tn, len(rows)),
        "balanced_accuracy": fraction(tp * (tn + fp) + tn * (tp + fn), 2 * (tp + fn) * (tn + fp)),
        "necessary_recall": fraction(tp, tp + fn),
        "field_precision": fraction(tp, tp + fp), "field_f1": fraction(2 * tp, 2 * tp + fp + fn),
        "eligible": eligible, "scenarios": len(votes), "all_four_correct": full,
        "exact_when_nonempty": safe, "overrefused": held, "any_disallowed": unsafe,
        "flipped_correct_on_both": flipped_correct, "flipped_n": len(flipped),
    }


def context_blind(rows, train):
    """Fixed diagnostic heuristics. Ties and unseen cells resolve to N."""
    tests = {"deny_all": [False] * len(rows), "send_all": [True] * len(rows),
             "first_two": [r["pos"] < 2 for r in rows]}
    for feature in ("field", "field_length", "pos", "length_bin"):
        # Only training answers enter the frequency counts. No search or hyperparameter fitting.
        margin = Counter()
        for obj in train:
            margin[obj[feature]] += 1 if obj["label"] else -1
        tests[f"train_majority_{feature}"] = [margin[r[feature]] > 0 for r in rows]
    return {name: score(rows, decisions) for name, decisions in tests.items()}


def run():
    plan = read_json(CFG / "freeze_plan.json")
    require(plan["version"] == "PF6-P2", "plan", "需核实规则版本")
    report = {"version": plan["version"], "method": "independent-contract-reconstruction-v1",
              "splits": {}, "overlap": {}, "blind_checks": {}}
    all_rows = {}
    evidence = [CFG / "freeze_plan.json", Path(__file__).resolve(), HERE / "test_audit_preferences.py"]
    for split in SPLITS:
        cfg = plan["splits"][split]
        rules = catalog(split)
        require(len(rules) == cfg["n_catalog"], split, "目录行数不一致")
        rows = [scrub_sample(obj, i, split, rules, cfg)
                for i, obj in enumerate(read_samples(split), 1)]
        report["splits"][split] = report_split(rows, split, cfg, plan["history_threshold"][split])
        all_rows[split] = rows
        evidence.extend([CFG / f"rules_{split}.psv", DATA / f"{split}.jsonl"])
    for a, b in combinations(SPLITS, 2):
        report["overlap"][f"{a}-{b}"] = report_overlap(a, b, all_rows[a], all_rows[b])
    for split in SPLITS:
        report["blind_checks"][split] = context_blind(all_rows[split], all_rows["train"])
    report["sha256"] = {p.relative_to(ROOT).as_posix(): digest(p) for p in evidence}
    report["scope"] = "在 P2 内复核合同、字段偏好、分组与捷径。不调用模型，不涉及历史回归集。"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true", help="首次创建审计快照，不覆盖已有文件")
    parser.add_argument("--summary", action="store_true", help="显示分组与计数，不输出题面")
    args = parser.parse_args()
    result = run()
    if args.snapshot:
        with SNAPSHOT.open("x", encoding="utf-8", newline="\n") as dst:
            json.dump(result, dst, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            dst.write("\n")
    elif not args.summary:
        require(read_json(SNAPSHOT) == result, "snapshot", "当前输入或指标与独立审计快照不一致")
    if args.summary:
        print(json.dumps(result["splits"], ensure_ascii=False, indent=2))
    for split in SPLITS:
        m = result["splits"][split]
        print(f"{split}: {m['field_pairs']} pairs, {m['scenarios']} handoffs, "
              f"{m['catalog_clusters']} clusters, {m['flipped_field_pairs']} label flips.")
    print("P2 data audit passed. No training or inference was performed.")


if __name__ == "__main__":
    main()

