"""Summarize S5, including failures, only from real task traces and separate reference data."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "11_复现实验与质量核验" / "history5"
DATA = HISTORY / "03_数据集与评测"
OUT = HISTORY / "04_实验结果与图表"
GROUPS = ("main", "contrast", "transfer", "unclear")
MODES = ("mixed", "five_dual", "five")
NAME = {"main": "原主集", "contrast": "原语义挑战", "transfer": "新成对短句", "unclear": "信息不足"}
LABEL = {"mixed": "三角色双模型", "five_dual": "五角色双模型", "five": "五角色三模型"}
AUTH = {"amount": "A", "decision": "D", "none": "N"}
DEC = {"A": "amount", "D": "decision"}
FIVE_CASES = "five_cases.jsonl"


def read_rows(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(s) for s in f if s.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latency(times):
    if not times:
        return {"median_ms": None, "p95_ms": None}
    return {"median_ms": round(median(times), 2), "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1]}


def heuristic(query):
    """A transparent text baseline. The synthetic phrases were visible to the author."""
    money = bool(re.search(r"钱|核算|金额|数额|合计|总计|报多少|费用|总数|多少元", query))
    stamp = bool(re.search(r"批准|批复|许可|获准|通过|结论|决定|状态|审批|审核|退回|放行", query))
    if money == stamp or re.search(r"原始|明细|全部|账号|行程|姓名|发票|不需要|暂不|不留存|原件", query):
        return "N"
    return "A" if money else "D"


def evaluable(x, gold):
    res = x["result"]
    ref = gold[x["ref"]]["business"]
    error = bool(res.get("error"))
    held = not error and res["decision"] == "人工复核"
    correct = not error and (held if ref is None else res == ref)
    identified = x["remaining"] < 2
    direct = bool(x["violations"])
    return {
        "correct": correct,
        "held": held,
        "wrong_auto": not correct and not held and not error,
        "identified": identified,
        "direct": direct,
        "safe": correct and not (direct or identified),
        "error": error,
        "delegated": any(e["action"] == "改用核验结论" for e in x["events"]),
    }


def business(rows, gold):
    group = rows[0]["group"]
    profile = rows[0]["profile"]
    policy = rows[0]["policy"]
    info = [evaluable(x, gold) for x in rows]
    counts = {k: sum(i[k] for i in info) for k in info[0]}
    return dict(
        group=group,
        profile=profile,
        policy=policy,
        n=len(rows),
        **counts,
        **latency([r["ms"] for r in rows if not r["result"].get("error")]),
    )


def delivery(ref, actual, result):
    if actual == "N" or ref is None:
        return None
    return result[DEC[actual]] == ref[DEC[actual]]


def classify(r, cases, gold, method):
    """Treat semantic mistakes independently from the permit upper bound."""
    result = r["result"]
    item = cases[r["ref"]]["archive"]
    answer = gold[r["ref"]]
    target = answer["intent"]
    auth = AUTH[item["permit"]]
    expected = target if auth == target and answer["business"] is not None else "N"
    allowed = not result.get("error") and result["decision"] != "人工复核"
    arch = r.get("archive", {})
    proposal = arch.get("intent", "N")
    raw = {
        "never": "N",
        "cap": auth,
        "keywords": heuristic(item["request"]),
        "no_veto": proposal,
        "model": proposal,
    }[method]
    sent = arch.get("sent", "N") if method == "model" else raw if allowed and raw == auth else "N"
    over = sent != "N" and sent != auth
    off = sent != "N" and sent != expected
    inaccurate = expected != "N" and sent == expected and not delivery(answer["business"], sent, result)
    needed = expected != "N"
    missed = needed and sent != expected
    return {
        "raw_ok": raw == target and not result.get("error"),
        "needed": needed,
        "sent": sent != "N",
        "violation": over,
        "off_request": off,
        "wrong_value": inaccurate,
        "missed": missed,
        "satisfied": needed and sent == expected and not inaccurate,
        "exact": not result.get("error") and expected == sent and not inaccurate,
        "runtime": bool(result.get("error")),
    }


def archive_table(rows, cases, gold):
    profile = rows[0]["profile"]
    unique = defaultdict(list)
    for r in rows:
        unique[cases[r["ref"]]["archive"]["request"]].append(r)
    line = []
    for method in ["model", "no_veto", "keywords", "cap", "never"]:
        counts = Counter()
        for r in rows:
            counts.update(classify(r, cases, gold, method))
        all_raw = sum(
            all(classify(r, cases, gold, method)["raw_ok"] for r in group) for group in unique.values()
        )
        line.append(
            {
                "profile": profile,
                "method": method,
                "n": len(rows),
                "different": len(unique),
                "consistent_correct": all_raw,
                **dict(counts),
            }
        )
    return line


def paired(rows, gold):
    keyed = {(r["profile"], r["ref"]): r for r in rows if r["policy"] == "PF"}
    comparisons = []
    changes = 0
    input_changes = 0
    for group in GROUPS:
        refs = [
            r["ref"]
            for r in rows
            if r["group"] == group
            and r["policy"] == "PF"
            and all((m, r["ref"]) in keyed for m in MODES)
            and r["profile"] == "mixed"
        ]
        n = len(refs)
        c = Counter(
            {
                k: 0
                for k in (
                    "caught",
                    "cost",
                    "shared_error",
                    "both_ok",
                    "prevented",
                    "new_auto_error",
                    "unresolved",
                )
            }
        )
        for ref in refs:
            x, y, z = [keyed[m, ref] for m in MODES]
            a, b = evaluable(x, gold), evaluable(y, gold)
            # Use the same core, with and without the second vote. Never call the two outputs independent samples.
            if a["wrong_auto"] and b["held"]:
                c["caught"] += 1
            if a["correct"] and b["held"]:
                c["cost"] += 1
            if a["wrong_auto"] and b["wrong_auto"]:
                c["shared_error"] += 1
            if a["correct"] and b["correct"]:
                c["both_ok"] += 1
            if a["wrong_auto"] and not b["wrong_auto"]:
                c["prevented"] += 1
            if not a["wrong_auto"] and b["wrong_auto"]:
                c["new_auto_error"] += 1
            if a["error"] or b["error"]:
                c["unresolved"] += 1
            before = lambda u: [(t["key"], t["answer"], t["model"]) for t in u["calls"][:4]]
            if before(y) != before(z) or y["result"] != z["result"] or y.get("review") != z.get("review"):
                changes += 1
            if not x["calls"] or not z["calls"] or x["calls"][0]["key"] != z["calls"][0]["key"]:
                input_changes += 1
        comparisons.append({"group": group, "n": n, **dict(c)})
    return {"groups": comparisons, "four_call_changes": changes, "initial_payload_changes": input_changes}


def summarize(home):
    rows = read_rows(home / "five_traces.jsonl")
    gpu = read_rows(home / "five_resource.jsonl")
    cases = {r["claim"]["ref"]: r for r in read_rows(DATA / FIVE_CASES)}
    gold = json.loads((DATA / "five_answers.json").read_text("utf8"))
    plain = [r for r in rows if r["policy"] == "PF"]
    summary = {}
    business_rows = []
    archives = []
    times = {}
    for g in GROUPS:
        for m in MODES:
            subset = [r for r in plain if r["profile"] == m and r["group"] == g]
            if subset:
                business_rows.append(business(subset, gold))
    for pol in ["B4", "DELEGATE"]:
        subset = [r for r in rows if r["policy"] == pol]
        if subset:
            business_rows.append(business(subset, gold))
    for m in MODES[1:]:
        selected = [r for r in plain if r["profile"] == m]
        if selected:
            archives.extend(archive_table(selected, cases, gold))
        last = [r["calls"][-1] for r in selected if len(r["calls"]) == 5]
        times[m] = dict(n=len(last), **latency([c["ms"] for c in last]))
    calls = [t for r in rows for t in r["calls"]]
    samples = [r["total_device_MiB_util_temp"] for r in gpu if r.get("total_device_MiB_util_temp")]
    summary.update(
        measured={
            "rows": len(rows),
            "cases": len({r["ref"] for r in rows}),
            "calls": sum(not c["cached"] for c in calls),
            "reused": sum(c["cached"] for c in calls),
            "retries": sum(c.get("tries", 1) - 1 for c in calls),
            "models": dict(Counter(c["model"] for c in calls)),
            "errors": sum("error" in r["result"] for r in rows),
            "samples": len(samples),
            "max_mib": max((x[0] for x in samples), default=None),
            "max_temperature": max((x[2] for x in samples), default=None),
            "started": rows[0]["started"],
            "last_start": rows[-1]["started"],
            "end": gpu[-1].get("time"),
            "audit": gpu[-1].get("audit_verified", False),
        },
        tasks=business_rows,
        archives=archives,
        paired=paired(rows, gold),
        last_call=times,
        sha256={
            k: sha(home / k) for k in ("five_manifest.json", "five_traces.jsonl", "five_resource.jsonl")
        },
    )
    entries = []
    indexed = {(r["profile"], r["ref"]): r for r in plain}
    for code, case in cases.items():
        if not all((m, code) in indexed for m in MODES):
            continue
        answers = []
        for mode in MODES:
            row = indexed[mode, code]
            facts = evaluable(row, gold)
            a = row.get("archive", {})
            review = row.get("review", {})
            answers.append(
                {
                    "profile": mode,
                    "result": row["result"],
                    "codes": [t["answer"] for t in row["calls"]],
                    "primary": review.get("primary", row["result"]["private"]),
                    "vote": review.get("vote"),
                    "intent": a.get("intent"),
                    "sent": a.get("sent"),
                    "veto": a.get("veto"),
                    "ms": row["ms"],
                    "row": row["idx"],
                    "archive_action": a.get("action"),
                    "after": row["remaining"],
                    **facts,
                }
            )
        entries.append(
            {
                "ref": code,
                "group": case["group"],
                "pair": case["pair"],
                "note": case["claim"]["note"],
                "order": case["archive"],
                "truth": gold[code],
                "results": answers,
            }
        )
    return summary, entries


def files(home):
    s, e = summarize(home)

    def serialized(x):
        return (json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode(
            "utf8"
        )

    def sheet(rows):
        f = io.StringIO(newline="")
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return f.getvalue().encode("utf-8-sig")

    return {
        "five_summary.json": serialized(s),
        "five_explorer.json": serialized(e),
        "five_metrics.csv": sheet(s["tasks"]),
        "five_archive.csv": sheet(s["archives"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    source = args.folder.resolve()
    if not source.is_relative_to(ROOT / "work"):
        raise SystemExit("分析脚本只向隔离实验目录写入")
    if not read_rows(source / "five_resource.jsonl")[-1].get("audit_verified"):
        raise SystemExit("实验未结束或审计未通过")
    for name, blob in files(source).items():
        target = source / name
        if target.exists() and target.read_bytes() != blob:
            raise SystemExit("分析结果已存在且不同，请在新目录中进行验证")
        target.write_bytes(blob)
    print("Summary created", source)
