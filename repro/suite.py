"""Run inside the original file layout reconstructed by verify.py."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

QA = Path(__file__).resolve().parent
ROOT = QA.parent
T = ROOT / "04_模型训练"
OUT = ROOT / "05_实验结果与图表"
SRC = ROOT / "01_项目源码"
DATA = ROOT / "03_数据集与评测"
DEP = ROOT / "09_现场演示与部署"
P2 = T / "datasets/P2"
INDEPENDENT = QA / "评测独立复核"
ROUTES = ["dpo", "sft", "dpo640", "dpo2", "dpo3", "sft_dpo"]
SECTIONS = ["p2", "risk", "topic", "public", "travel", "regression", "deployment"]
CONTRACT = "8f61238f3f406c5a24dd08484e1de40c667154d72eef34859d331350c61a43c2"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text("utf8"))


def local(path, directory=ROOT):
    require(
        isinstance(path, str)
        and path
        and "\\" not in path
        and ":" not in path
        and not path.startswith("/")
        and not set(path.split("/")) & {"..", ".", ""},
        "非相对路径",
    )
    p = directory / path
    require(p.resolve().is_relative_to(directory.resolve()) and p.is_file(), f"文件缺失或越过边界 {path}")
    return p


def check_files(files, directory=ROOT):
    for name, expected in files.items():
        require(bool(re.fullmatch("[a-f0-9]{64}", expected)), f"指纹格式错误 {name}")
        require(sha(local(name, directory)) == expected, f"指纹不符 {name}")
    return len(files)


def run(title, file, *args):
    require(file.is_file(), f"缺少脚本 {file.name}")
    py = Path(sys.executable)
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        PYTHONPATH="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONOPTIMIZE="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    cmd = [str(py), "-B", "-X", "utf8"] + ["-S"] + [str(file), *map(str, args)]
    print("\n核查", title, flush=True)
    proc = subprocess.run(
        cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf8", errors="replace"
    )
    if proc.returncode:
        print(proc.stdout[-2700:], proc.stderr[-2200:], flush=True)
        raise RuntimeError(f"{file.name} 退出码 {proc.returncode}")
    output = proc.stdout.strip().splitlines()
    # Never truncate a numeric value, file name or digest mid-field.
    detail = output[-1] if output else ""
    if not detail:
        detail = next((s.strip() for s in proc.stderr.splitlines() if s.startswith("Ran ")), "")
    if title == "训练表与资源消耗":
        t = read(OUT / "训练对照/训练汇总.json")["totals"]
        detail = (f"{t['runs']} 组正式训练，{t['steps']:,} 步，计 {t['elapsed_s']:,.2f} 秒。"
                  f"PyTorch 已分配峰值 {t['peak_allocated_MiB']:,.0f} MiB，"
                  f"整卡采样峰值 {t['device_sample_peak_MiB']:,.0f} MiB。")
    if title == "独立输入与提示检查":
        detail = "只核对输入与提示。模型输出由 inference 部分核对。"
    if title in ("历史三角色、公开与有限域","历史五角色"):
        detail = "原始轨迹、调用记录和统计一致。本次未发起模型请求。"
    detail = re.sub(r"^(?:INPUT )?PASS\b[ |]*", "", detail)
    if len(detail) > 700:
        detail = "完整输出较长。可单独运行 " + file.relative_to(ROOT).as_posix() + " " + " ".join(map(str,args))
    print("PASS ", title, detail, flush=True)


def inputs():
    f = P2 / "freeze.json"
    require(sha(f) == CONTRACT, "P2 版本不一致")
    paths = read(f)
    check_files(paths["sha256"])
    require(
        sha(P2 / "inventory.csv") == paths["inventory_sha256"]
        and sha(P2 / "audit.json") == paths["audit_sha256"],
        "冻结明细有变",
    )
    print("PASS  冻结输入", paths["frozen_utc"], CONTRACT)
    run("标签独立审计", DATA / "偏好独立审计/audit_preferences.py")
    run("训练与测试重叠", DATA / "check_overlap.py")
    run("AgentLeak 与 ConfAIde", DATA / "公开集核查/audit_public.py")
    run("独立输入与提示检查", INDEPENDENT / "audit_evaluation.py")
    run("金额和制度答案", INDEPENDENT / "audit_business.py")
    run("历史三角色、公开与有限域", SRC / "verify_results.py")
    run("历史五角色", SRC / "team_verify.py")


def training():
    run("原始逐对训练和验证分数", QA / "portable_training.py", *ROUTES)
    run("训练表与资源消耗", QA / "training_digest.py", "--check")


def inference():
    for section in SECTIONS:
        path = OUT / section / "formal"
        cfg = read(path / "config.json")
        require(cfg["freeze"] == CONTRACT, "实验冻结签名不一致 " + section)
        check_files(cfg["code"])
        record = read(path / "completed.json")
        check_files(record["files"], path)
        require(not record.get("errors"), "有失败项 " + section)
        require(
            {q.relative_to(path).as_posix() for q in path.rglob("*") if q.is_file()}
            == set(record["files"]) | {"completed.json"},
            "未登记的记录 " + section,
        )
        require(
            read(OUT / "summaries/formal" / (section + ".json"))["source_manifest"]
            == sha(path / "completed.json"),
            "汇总来源不一致 " + section,
        )
    run(
        "字段、推断、公开与量化对照",
        INDEPENDENT / "audit_evaluation.py",
        "--name",
        "formal",
        "--section",
        "all",
        "--extras",
    )
    run("五角色逐单重算", INDEPENDENT / "audit_business.py", "--name", "formal")
    run("首轮中断、整批复跑与恢复", QA / "恢复性核查/audit_incident.py", "--check")
    run("故障前缀负向校验", QA / "恢复性核查/test_incident.py")
    run("跨轮同请求与归档变化", QA / "恢复性核查/archive_variation.py", "--check")
    run("初判、复核、暂停、同票误办和故障", QA / "业务分歧/review.py", "--check")
    run("分歧回归与内存副本负向校验", QA / "业务分歧/test_review.py")
    run("C5 样例前向与 LoRA 投影复算", QA / "案例追踪/trace_activation.py", "--check")
    run("附加封签先验的受限枚举", QA / "附加知识/conditional_seal.py", "--check")
    run("双封签、候选集与后验敏感性测试", QA / "附加知识/test_conditional_seal.py")
    run("验证界限与保守性诊断", QA / "保守性诊断/val_cutpoints.py", "--check")
    run("等量子集枚举及逐场景重抽", QA / "披露数量诊断/selection.py", "--check")
    run("验证集拟合与新增 32 场景复测", QA / "同单校准/context_calibration.py", "--check")
    run("两组公开授权清单与第二跳切换", QA / "公开逐跳/handoff.py", "check")
    run("模型卡与实际权重、正式记录", QA / "model_cards.py", "--check")
    run("实验明细与率表", QA / "结果整理/results_package.py", "--check")
    run("全量错误与纠正索引", QA / "结果整理/failure_index.py", "--check")


def verify_cards(report):
    def rows(p):
        return (json.loads(x) for x in p.read_text("utf8").splitlines())

    # Check each two-context UI card using the actual paired keys, including cases
    # where the correct action did not change. Never treat field order as a pairing.
    pairs = {}
    scenarios = {}
    for r in rows(P2 / "test.jsonl"):
        m = r["metadata"]
        key = (m["scenario"], m["field"])
        require(key not in scenarios, "重复的字段卡")
        scenarios[key] = m["pair"]
        pairs.setdefault(m["pair"], []).append((key, r["chosen"][0]["content"]))
    require(len(pairs) == 160 and len(scenarios) == 320, "配对字段总数")
    changed = 0
    for pair in pairs.values():
        require(len(pair) == 2, "上下文数量有误")
        ((left, field), a), ((right, other), b) = pair
        require(field == other and {left[-1],right[-1]}=={"0","1"} and left[:-1]==right[:-1] and left[-2]=="-", "条件匹配失败")
        changed += a != b
    require(changed == 126, "翻转字段计数")
    cards = {r["id"]: r for r in report["preferences"]}
    require(len(cards) == 80 and set(cards)=={k for k,_ in scenarios}, "偏好展示缺单")
    seen = set()
    for row in rows(OUT / "p2/formal/handoffs.jsonl"):
        name = row["arm"]
        if name in ("deny","contract"):
            continue
        card = cards[row["id"]]
        require(card["decisions"].keys()=={"E0","E1","E2","E3","E4","E5","E6","small","second","third","cascade"} and card["raw"].keys()=={"E0","E1","E2","E3"}, "模型展示列表")
        require(all(card[k] == row[k] for k in card if k not in ("raw","decisions")), "字段页面输入有误")
        v = card["decisions"][name]
        require(all(v[k] == row[k] for k in v), "展示动作有误")
        if name in card["raw"]:
            require(card["raw"][name] == row["scores"], "逐字段分数有误")
        require((row["id"],name) not in seen, "重复的模型记录")
        seen.add((row["id"],name))
    require(len(seen)==80*11, "逐题展示缺漏")

    business = {r["ref"]:r for r in report["business"]}
    require(len(business)==48, "差旅申请卡数量")
    for r in rows(P2 / "travel_inputs.jsonl"):
        b = business[r["claim"]["ref"]]
        require(b["claim"]==r["claim"] and b["archive"]==r["archive"] and b["title"]==r["group"], "业务展示申请")
    for r in rows(P2 / "travel_gold.jsonl"):
        require(business[r["ref"]]["truth"]==r, "业务展示答案")
    count = set()
    for trial in rows(OUT / "travel/formal/traces.jsonl"):
        b = business[trial["ref"]]
        require(set(b["saved"])=={"PF","E4","E5"}, "运行组别")
        expected = {k:v for k,v in trial.items() if k not in ("task","refs","calls")}
        expected["calls"] = [{k:v for k,v in item.items() if k!="key"} for item in trial["calls"]]
        require(b["saved"][trial["arm"]]==expected, "业务卡原始记录不符")
        count.add((trial["ref"],trial["arm"]))
    require(len(count)==144, "业务卡不完整")
    print("PASS  80 次交接、160 组条件、144 笔五角色记录均与展示一致")


def board():
    report = read(OUT / "展示数据/研究工作台.json")
    require(
        report["name"] == "formal" and report["preview"] is False and report["fingerprint"] == CONTRACT,
        "展示数据版本",
    )
    require([r["name"] for r in report["training"]] == ROUTES, "训练路线")
    for r in report["training"]:
        src = T / "logs" / r["name"]
        require(
            sha(src / "steps.jsonl") == r["logs_sha"] and sha(src / "spec.json") == r["spec_sha"],
            "展示训练依据",
        )
        require(
            r["steps"] == [json.loads(s) for s in (src / "steps.jsonl").read_text("utf8").splitlines()],
            "训练曲线",
        )
        require(r["summary"] == read(src / "summary.json"), "训练摘要")
    require(len(report["preferences"]) == 80 and len(report["business"]) == 48, "展示记录数量")
    require(
        set(report["stats"]) == set(SECTIONS) and {x["section"] for x in report["sources"]} == set(SECTIONS),
        "七项展示依据",
    )
    for entry in report["sources"]:
        section = entry["section"]
        path = OUT / "summaries/formal" / (section + ".json")
        require(path == local(entry["file"]) and sha(path) == entry["sha256"], "展示来源 " + section)
        raw = read(path)
        require(entry["raw_manifest"] == raw["source_manifest"], "原始清单 " + section)

        def subset(a, b):
            if isinstance(a, dict):
                return isinstance(b, dict) and all(k in b and subset(v, b[k]) for k, v in a.items())
            return a == b

        require(subset(report["stats"][section], raw), "精简展示与真实汇总不一致 " + section)
    verify_cards(report)
    print("PASS  工作台、六条训练曲线、七组实测来源及展示统计")


def main():
    labels = {
        "inputs": inputs,
        "train": training,
        "inference": inference,
        "board": board,
    }
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=["all", *labels], default="all")
    args = p.parse_args()
    require(sys.version_info >= (3, 11) and __debug__, "需要未启用 -O 的 CPython 3.11 或更新版本")
    begin = time.monotonic()
    for key, func in labels.items():
        if args.scope in ("all", key):
            func()
    print(
        "\nPASS  离线复核",
        args.scope,
        f"耗时 {time.monotonic() - begin:.1f} 秒",
    )
    print("仅核对保存证据。没有训练、模型前向或新建业务申请。文件一致不能证明外部来源真实性。")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, OSError, TypeError) as e:
        print("FAIL  核查未通过", e, flush=True)
        raise SystemExit(1)
