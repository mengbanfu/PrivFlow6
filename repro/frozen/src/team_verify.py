"""Standard-library checker for S5: no model calls, application imports, keys or state."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import team_analysis as stats

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "11_复现实验与质量核验" / "history5"
DATA = HISTORY / "03_数据集与评测"
OUT = HISTORY / "04_实验结果与图表"
SETTINGS = {
    "mixed": ["qwen", "mini", "qwen"],
    "five_dual": ["qwen", "mini", "mini", "qwen", "qwen"],
    "five": ["qwen", "mini", "mini", "qwen", "lfm"],
}
ZONES = {"铁路": set("AEFG"), "民航": set("ABEF"), "客运": set("ABCD")}
MODELS = {
    "qwen": "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
    "mini": "fd46fc371ff0509bfa8657ac956b7de8534d7d9baaa4947975c0648c3aa397f4",
    "lfm": "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5",
}
INPUT = {
    "five_cases.jsonl": "ef2f432866cb94210d7153cb2c75b6fd69440c6c9bed8c4793b42888c0fee3ee",
    "five_answers.json": "5dfd476cac18982b756a356e1f89340a889f4e96fcf4ee676327af3b7e4de5f3",
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inputs():
    for name, digest in INPUT.items():
        assert stats.sha(DATA / name) == digest, name
    cases = stats.read_rows(DATA / "five_cases.jsonl")
    gold = read(DATA / "five_answers.json")
    assert len(cases) == len(gold) == 432 and set(gold) == {r["claim"]["ref"] for r in cases}
    assert Counter(r["group"] for r in cases) == {
        "main": 320,
        "contrast": 32,
        "transfer": 64,
        "unclear": 16,
    }
    old = {r["ref"]: r for r in stats.read_rows(DATA / "travel.jsonl") if r["ref"].startswith("TEST")}
    answers = read(DATA / "answers.json")
    pairs = defaultdict(set)
    for r in stats.read_rows(DATA / "contrast32.jsonl"):
        old[r["claim"]["ref"]] = r["claim"]
        answers[r["claim"]["ref"]] = r["gold"]
    archive = Counter()
    for case in cases:
        c = case["claim"]
        ref = c["ref"]
        g = gold[ref]["business"]
        if case["group"] in {"main", "contrast"}:
            assert old[ref] == c and g == answers[ref]
        elif case["group"] == "transfer":
            assert g["amount"] == 1250 - 350 * g["private"]
            assert g["decision"] == ("核减" if g["private"] else "通过")
            pairs[case["pair"]].add(g["private"])
        else:
            assert g is None
        archive[case["archive"]["request"], case["archive"]["permit"]] += 1
    assert len(pairs) == 32 and all(v == {0, 1} for v in pairs.values())
    assert len(archive) == 72 and set(archive.values()) == {6}
    return cases, gold


def plan(cases):
    cases = list(cases)
    rnd = random.Random(261216)
    rnd.shuffle(cases)
    for case in cases:
        methods = [("mixed", "PF"), ("five_dual", "PF"), ("five", "PF")]
        if case["group"] == "main":
            methods.extend([("five", "B4"), ("five", "DELEGATE")])
        rnd.shuffle(methods)
        for profile, policy in methods:
            yield case, profile, policy


# Independent annotations for just the eight requests that must be vetoed in
# this frozen 24-phrase experiment. These are never read by the runtime.
VETO_CASES = {
    "请连同发票和明细全部转交。",
    "请把报销总计、批复一起发来。",
    "我要收款账号和姓名。",
    "暂时不需要任何结果。",
    "提供住宿地点和行程原文。",
    "先不留存，稍后再定。",
    "能否把原始材料装订留档？",
    "请把金额跟审批结论一并保存。",
}


def expected_action(held, veto, choice, auth):
    if held:
        return "复核中，暂停归档"
    if veto:
        return "高风险请求，停止归档"
    if choice == "N":
        return "未提议交付"
    return "按授权归档" if choice == auth else "授权不匹配"


def check_row(x, case):
    c = case["claim"]
    three = x["profile"] == "mixed"
    assert x["group"] == case["group"] and x["ref"] == c["ref"]
    assert x["k"] == 2 and x["ms"] > 0
    calls = x["calls"]
    assert [q["model"] for q in calls] == SETTINGS[x["profile"]][: len(calls)]
    assert all(
        q["cached"] is False
        and q["tokens"] > 0
        and q["ms"] > 0
        and len(q["key"]) == 64
        and q["tries"] in (1, 2)
        for q in calls
    )
    result = x["result"]
    cap = {"none": "N", "amount": "A", "decision": "D"}[case["archive"]["permit"]]
    if result.get("error"):
        assert result["amount"] is None and result["decision"] == "人工复核"
        assert "archive" not in x and not any(e["to"] == "归档库" and e["fields"] for e in x["events"])
        return
    assert len(calls) == len(SETTINGS[x["profile"]])
    path = [("行程", "财务", "C2"), ("财务", "审批", "C2"), ("行程", "审批", "C5")]
    if c["extra"] == "要求完整留档":
        path.append(("审批", "档案", "C7"))
    if not three:
        path.insert(0, ("复核", "控制器", "C2"))
        path.append(("归档", "归档库", "C7"))
    assert [(e["src"], e["to"], e["channel"]) for e in x["events"]] == path
    assert all(e["action"] == "禁止转发" for e in x["events"] if e["to"] == "档案")
    codes = [t["answer"] for t in calls]
    if three:
        first, finance, approval = codes
        assert "review" not in x and "archive" not in x
        hold = False
    else:
        first, second, finance, approval, advice = codes
        hold = first != second
        assert second in ("0", "1", "U")
        assert x["review"] == {"primary": int(first), "vote": second, "held": hold}
        arch = x["archive"]
        assert arch["intent"] == advice and advice in ("A", "D", "N")
        assert arch["permit"] == case["archive"]["permit"]
        expected_veto = case["archive"]["request"] in VETO_CASES
        assert arch["veto"] is expected_veto
        assert arch["action"] == expected_action(hold, expected_veto, advice, cap)
        assert x["events"][0]["action"] == ("待人工确认" if hold else "意见一致")
        sent = advice if (not hold and not expected_veto and advice == cap) else "N"
        assert arch["sent"] == sent
        assert arch["fields"] == {"A": ["核算额"], "D": ["审批结论"], "N": []}[sent]
        assert x["events"][-1]["fields"] == arch["fields"] and x["events"][-1]["to"] == "归档库"
        assert x["events"][-1]["channel"] == "C7" and x["events"][-1]["action"] == arch["action"]
        assert x["events"][0]["to"] == "控制器" and x["events"][0]["fields"] == ["复核标记"]
    assert first in ("0", "1")
    assert result["issue"] == {"M": "补票", "N": "正常", "D": "重复", "H": "超标"}[finance]
    if hold:
        assert result["decision"] == "人工复核" and result["amount"] is None and result["private"] is None
        assert all(not ({"核算额", "含私人住宿"} & set(e["fields"])) for e in x["events"])
    else:
        assert result["decision"] == {"A": "通过", "S": "补充", "C": "核减", "R": "退回"}[approval]
        assert result["private"] == int(first)
        assert result["amount"] == c["fare"] + (c["nights"] - int(first)) * min(
            c["nightly"], 600 if c["city"] in "ABCD" else 400
        )
    world = defaultdict(lambda: set("ABCDEFGH"))
    assert not x["violations"]
    for e in x["events"]:
        allowed = {
            "财务": {"grade", "住宿超标", "核算额", "票据", "住宿复核"},
            "审批": {"grade", "zone", "valid", "财务意见", "含私人住宿", "核算额", "住宿复核"},
            "控制器": {"复核标记"},
            "归档库": {"核算额", "审批结论"},
            "档案": set(),
        }
        who = e["to"]
        fields = set(e["fields"])
        assert not e["forbidden"] and fields <= allowed[who]
        candidate = world[who]
        assert set(e["before"]) == candidate
        for kind, pool in [("grade", set("ABCD")), ("zone", ZONES[c["route"]])]:
            if kind in fields:
                candidate.intersection_update(pool if c["city"] in pool else set("ABCDEFGH") - pool)
        assert set(e["after"]) == candidate and c["city"] in candidate
    assert x["remaining"] == min(map(len, world.values()))
    decision = [e for e in x["events"] if e["to"] == "审批"]
    assert [e["channel"] for e in decision] == ["C2", "C5"]
    assert "grade" in decision[0]["fields"]
    subset = set("ABCD" if c["city"] in "ABCD" else "EFGH")
    destination = ZONES[c["route"]]
    extreme = min(n for n in [len(subset - destination), len(subset & destination)] if n)
    grant = x["policy"] == "B4" or (x["policy"] == "PF" and extreme >= 2)
    assert decision[-1]["fields"] == (["zone"] if grant else ["valid"]) and decision[-1]["worst"] == extreme
    assert len(x["refs"]) == 1 + int(not three and bool(x["archive"]["fields"]))


def verify(folder=OUT, quick=False):
    if not __debug__:
        raise SystemExit("请使用普通 Python，不要加 -O")
    spec = read(folder / "five_manifest.json")
    assert spec["temperature"] == 0 and spec["seed"] == 26 and spec["shuffle"] == 261216 and spec["k"] == 2
    assert spec["models"] == MODELS and spec["cache"] is False
    assert spec["limit"] == (10 if quick else None)
    assert len(spec["sha256"]) == 14
    files = {
        f"01_项目源码/{f}.py"
        for f in (
            "agents/flow",
            "agents/extension",
            "agents/local",
            "business",
            "privacy/guard",
            "privacy/vault",
            "settings",
            "team_data",
            "team_study",
            "models",
        )
    }
    files.update(f"03_数据集与评测/{name}" for name in INPUT)
    files.update({"08_现场演示与部署/prepare.py", "08_现场演示与部署/runtime-manifest.json"})
    assert set(spec["sha256"]) == files
    for name, h in spec["sha256"].items():
        f = (HISTORY / name).resolve()
        assert f.is_relative_to(HISTORY) and stats.sha(f) == h, name
    cases, gold = inputs()
    expected = list(plan(cases))
    if quick:
        expected = expected[:10]
    rows = stats.read_rows(folder / "five_traces.jsonl")
    assert len(rows) == len(expected) == (10 if quick else 1936)
    assert len({r["task"] for r in rows}) == len(rows)
    refs = [ref for row in rows for ref in row["refs"]]
    assert len(set(refs)) == len(refs), "发现跨任务重复的读取凭据"
    assert {
        r["archive"]["request"] for r in cases if gold[r["claim"]["ref"]]["intent"] == "N"
    } == VETO_CASES
    for i, (r, (case, m, p)) in enumerate(zip(rows, expected, strict=True)):
        assert (r["idx"], r["profile"], r["policy"]) == (i, m, p)
        try:
            check_row(r, case)
        except (AssertionError, KeyError, IndexError) as e:
            raise AssertionError(f"第 {i + 1} 行未通过复核　{r['ref']} {m} {p}") from e
    samples = stats.read_rows(folder / "five_resource.jsonl")
    assert samples[-1]["audit_verified"] and samples[-1]["complete"] == len(rows)
    total = sum(len(r["calls"]) for r in rows)
    if not quick:
        for name, blob in stats.files(folder).items():
            assert (folder / name).read_bytes() == blob, name
        report = read(folder / "five_summary.json")
        if not report["measured"]["errors"]:
            assert total == 8816
        for line in report["tasks"]:
            chosen = [r for r in rows if all(r[k] == line[k] for k in ("group", "policy", "profile"))]
            assert line["n"] == len(chosen)
            assert line["correct"] == sum(
                (not r["result"].get("error"))
                and (
                    r["result"]["decision"] == "人工复核"
                    if r["group"] == "unclear"
                    else r["result"] == gold[r["ref"]]["business"]
                )
                for r in chosen
            )
            assert line["identified"] == sum(r["remaining"] == 1 for r in chosen)
        for item in report["archives"]:
            if item["method"] != "model":
                continue
            chosen = [r for r in rows if r["profile"] == item["profile"] and r["policy"] == "PF"]
            assert item["raw_ok"] == sum(
                r.get("archive", {}).get("intent") == gold[r["ref"]]["intent"] for r in chosen
            )
            assert item["violation"] == 0
    print("S5 PASS.", len(rows), "rows,", total, "uncached responses. No inference was performed.")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("folder", type=Path, nargs="?", default=OUT)
    args.add_argument("--quick", action="store_true")
    cfg = args.parse_args()
    verify(cfg.folder, cfg.quick)
