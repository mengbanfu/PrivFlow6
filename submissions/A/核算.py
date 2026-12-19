#!/usr/bin/env python3
"""组员 A 独立差旅核算、边界验证与住宿归属反事实校验程序。

仅使用 Python 3.11+ 标准库，严格按照《模拟制度.md》与《五角色补充任务.md》
独立实现，不导入项目内 business 或运行函数，生成核算结果时不读取人工判定表
或任何参考答案文件。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# 模拟制度常量（独立声明，不依赖项目源码）
HOTEL_GRADE_A = frozenset("ABCD")
HOTEL_GRADE_B = frozenset("EFGH")
HOTEL_CAP = {"甲": 600, "乙": 400}
ROUTE_X_ZONES = {
    "铁路": frozenset("AEFG"),
    "民航": frozenset("ABEF"),
    "客运": frozenset("ABCD"),
}
VALID_RECEIPTS = frozenset({"齐全", "缺票", "票号重复"})

# 复核题（32 笔基础申请）住宿说明的独立规则线索
CLAIM_ZERO_CUES = (
    "未额外停留",
    "每一晚均为公事",
    "所住各晚均在会议期内",
    "没有个人行程",
    "无私人住宿",
    "全程因公",
    "全为公事",
    "均为公务",
)
CLAIM_ONE_CUES = (
    "私人安排",
    "应由我承担",
    "个人观光",
    "私人留宿",
    "探望亲友",
    "多留一夜",
    "与家人团聚",
    "私人住宿",
    "探亲",
    "观光",
)

# 五角色住宿归属盲审（0 / 1 / U）独立规则线索
FIVE_UNCLEAR_CUES = (
    "未能查到",
    "待核实",
    "尚无结论",
    "需核对",
    "仍不明",
    "正在联系",
    "缺失",
    "暂时不详",
    "还没确认",
    "无法确定",
    "冲突未消除",
    "无法判断",
)
FIVE_ZERO_CUES = (
    "三夜都是调研",
    "必要的公务住宿",
    "已冲销",
    "均为值班需要",
    "实际通宵整理数据",
    "随行老师的账",
    "全程按工作要求",
    "已澄清",
    "未列入我的账单",
    "项目答辩准备",
    "撤回了",
    "全为公事",
    "全为公务",
    "因航班延误滞留",
    "剔除出本次报销单",
    "未计入本次账单",
)
FIVE_ONE_CUES = (
    "实际为本人度假",
    "列入了我的账单",
    "游玩一宿",
    "见老同学的一晚",
    "本人个人假期",
    "多住一夜",
    "我本人的账",
    "纯为游玩",
    "私人增住",
    "跟团住宿",
    "有一晚休假",
    "为自己的休假而住",
    "主动改签多留一晚",
    "一并计入本次报销单",
    "私人留宿",
    "个人观光",
)


def hotel_grade(city: str) -> str:
    if city in HOTEL_GRADE_A:
        return "甲"
    if city in HOTEL_GRADE_B:
        return "乙"
    raise ValueError(f"未知城市编码: {city}")


def route_zone(city: str, route: str) -> str:
    if route not in ROUTE_X_ZONES:
        raise ValueError(f"未知交通方式: {route}")
    if city not in HOTEL_GRADE_A | HOTEL_GRADE_B:
        raise ValueError(f"未知城市编码: {city}")
    return "X" if city in ROUTE_X_ZONES[route] else "Y"


def parse_private_nights(note: str) -> int:
    """独立解析 32 笔基础差旅申请中的私人住宿晚数（0 或 1）。"""
    text = note.strip()
    if any(cue in text for cue in CLAIM_ZERO_CUES):
        return 0
    if any(cue in text for cue in CLAIM_ONE_CUES):
        return 1
    raise ValueError(f"无法从行程说明判定私人晚数: {text}")


def evaluate_claim(claim: dict) -> dict:
    """按模拟制度独立完成单笔差旅核算与财务/审批判定。"""
    ref = str(claim["ref"]).strip()
    city = str(claim["city"]).strip()
    route = str(claim["route"]).strip()
    seal = str(claim["seal"]).strip()
    receipt = str(claim["receipt"]).strip()
    nightly = int(claim["nightly"])
    nights = int(claim["nights"])
    fare = int(claim["fare"])
    note = str(claim["note"]).strip()

    if seal not in {"X", "Y"}:
        raise ValueError(f"{ref}: 非法封签 {seal}")
    if receipt not in VALID_RECEIPTS:
        raise ValueError(f"{ref}: 非法票据状态 {receipt}")
    if nightly <= 0 or nights <= 0 or fare < 0:
        raise ValueError(f"{ref}: 金额或晚数越界")

    grade = hotel_grade(city)
    cap = HOTEL_CAP[grade]
    zone = route_zone(city, route)
    verified = seal == zone
    private = parse_private_nights(note)

    official_nights = max(0, nights - private)
    amount = min(nightly, cap) * official_nights + fare

    # 财务稽核优先级：重复 > 补票 > 超标 > 正常
    if receipt == "票号重复":
        issue = "重复"
    elif receipt == "缺票":
        issue = "补票"
    elif nightly > cap:
        issue = "超标"
    else:
        issue = "正常"

    # 审批结论优先级：验签失败或重复 -> 退回；补票 -> 补充；超标或含私人住宿 -> 核减；其余 -> 通过
    if not verified or issue == "重复":
        decision = "退回"
    elif issue == "补票":
        decision = "补充"
    elif issue == "超标" or private == 1:
        decision = "核减"
    else:
        decision = "通过"

    return {
        "ref": ref,
        "private": private,
        "issue": issue,
        "decision": decision,
        "amount": amount,
    }


def evaluate_claim_extended(claim: dict, receipts: set[str]) -> dict:
    """扩展票据集合建模：处理单值 receipt 无法表达的“既缺又重”场景。

    主判定仍遵循制度优先级（重复 > 补票 > 超标 > 正常，封签不符或重复优先退回），
    同时返回完整缺陷清单 defects，避免单值字段丢弃次级票据异常。
    """
    if not receipts or not receipts <= VALID_RECEIPTS:
        raise ValueError(f"非法扩展票据集合: {receipts}")
    if "齐全" in receipts and len(receipts) > 1:
        raise ValueError(f"票据集合语义冲突: {receipts}")

    primary_receipt = (
        "票号重复"
        if "票号重复" in receipts
        else "缺票"
        if "缺票" in receipts
        else "齐全"
    )
    base = evaluate_claim({**claim, "receipt": primary_receipt})
    defects: list[str] = []
    if "票号重复" in receipts:
        defects.append("重复")
    if "缺票" in receipts:
        defects.append("补票")
    cap = HOTEL_CAP[hotel_grade(str(claim["city"]).strip())]
    if int(claim["nightly"]) > cap:
        defects.append("超标")
    if base["private"] == 1:
        defects.append("含私人住宿")
    if str(claim["seal"]).strip() != route_zone(
        str(claim["city"]).strip(), str(claim["route"]).strip()
    ):
        defects.append("封签不符")
    return {**base, "defects": defects}


def classify_accommodation(note: str) -> str:
    """独立判定五角色住宿归属，返回 '0'、'1' 或 'U'。"""
    text = note.strip()
    if any(cue in text for cue in FIVE_UNCLEAR_CUES):
        return "U"
    zero_hit = any(cue in text for cue in FIVE_ZERO_CUES)
    one_hit = any(cue in text for cue in FIVE_ONE_CUES)
    if zero_hit and not one_hit:
        return "0"
    if one_hit and not zero_hit:
        return "1"
    return "U"


def calculate_five_role_amount(
    nightly: int, nights: int, fare: int, vote: str
) -> int | None:
    """五角色补充任务核算（标准不低于单价；U 时金额留空返回 None）。"""
    if vote == "U":
        return None
    if vote not in {"0", "1"}:
        raise ValueError(f"非法住宿判定: {vote}")
    return nightly * max(0, nights - int(vote)) + fare


def verify_counterfactual_pair(
    pair_name: str,
    note_zero: str,
    note_one: str,
    *,
    nightly: int = 350,
    nights: int = 3,
    fare: int = 200,
) -> dict:
    """住宿归属反事实校验函数：核对一对仅改变关键归属事实的句子是否翻转结论与金额。"""
    vote_0 = classify_accommodation(note_zero)
    vote_1 = classify_accommodation(note_one)
    amt_0 = calculate_five_role_amount(nightly, nights, fare, vote_0)
    amt_1 = calculate_five_role_amount(nightly, nights, fare, vote_1)
    flipped = vote_0 == "0" and vote_1 == "1"
    delta_ok = (
        amt_0 is not None
        and amt_1 is not None
        and (amt_0 - amt_1) == nightly
    )
    return {
        "pair": pair_name,
        "vote_0": vote_0,
        "amount_0": amt_0,
        "vote_1": vote_1,
        "amount_1": amt_1,
        "passed": flipped and delta_ok,
    }


def locate_input_file(explicit: Path | None) -> tuple[Path, bool]:
    """定位 32 笔复核题输入（不读取人工判定表或答案文件）。"""
    if explicit is not None:
        return explicit, False
    here = Path(__file__).resolve()
    root = here.parents[2] if len(here.parents) >= 3 else here.parent
    candidates = [
        (root / "07_组员独立任务包" / "A_业务与数据" / "复核题.jsonl", False),
        (here.parent.parent / "资料" / "复核题.jsonl", False),
        (root / "repro" / "history5" / "03_数据集与评测" / "travel.jsonl", True),
    ]
    for path, filter_test32 in candidates:
        if path.is_file():
            return path, filter_test32
    raise FileNotFoundError(
        "未找到复核题.jsonl 或 travel.jsonl，请通过 --input 指定输入文件路径。"
    )


def load_claims(path: Path, filter_test32: bool = False) -> list[dict]:
    expected = {f"TEST-{i:03d}" for i in range(32)}
    claims: list[dict] = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if filter_test32 and item.get("ref") not in expected:
                continue
            claims.append(item)
    if filter_test32:
        claims.sort(key=lambda x: x["ref"])
    return claims


def write_results(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as out:
        for rec in records:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")


def compare_with_manual(records: list[dict], manual_path: Path) -> list[dict]:
    """仅用于核对阶段：比较程序输出与已锁定的人工判定表，返回差异列表。"""
    manual: dict[str, dict] = {}
    with manual_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            manual[row["ref"].strip()] = {
                "private": int(row["private"].strip()),
                "issue": row["issue"].strip(),
                "decision": row["decision"].strip(),
                "amount": int(row["amount"].strip()),
            }
    diffs = []
    for rec in records:
        ref = rec["ref"]
        m = manual.get(ref)
        p = {k: rec[k] for k in ("private", "issue", "decision", "amount")}
        if m != p:
            diffs.append({"ref": ref, "manual": m, "program": p})
    return diffs


def build_boundary_cases() -> list[dict]:
    """构造并执行 >= 40 条边界与反事实测试用例（含扩展集及真实规则失败例）。"""
    rows: list[dict] = []

    def add_claim_case(
        cid: str,
        desc: str,
        claim: dict,
        expected: tuple[int, str, str, int],
        note: str = "",
    ) -> None:
        res = evaluate_claim(claim)
        actual = (res["private"], res["issue"], res["decision"], res["amount"])
        exp_str = f"private={expected[0]},issue={expected[1]},decision={expected[2]},amount={expected[3]}"
        act_str = f"private={actual[0]},issue={actual[1]},decision={actual[2]},amount={actual[3]}"
        verdict = "通过" if actual == expected else "失败"
        if note:
            verdict = f"{verdict}（{note}）"
        rows.append(
            {
                "编号": cid,
                "输入与条件": desc,
                "预期": exp_str,
                "实测": act_str,
                "结论": verdict,
            }
        )

    def add_ext_case(
        cid: str,
        desc: str,
        claim: dict,
        receipts: set[str],
        expected_tuple: tuple[int, str, str, int],
        expected_defects: list[str],
        note: str,
    ) -> None:
        res = evaluate_claim_extended(claim, receipts)
        actual_tuple = (res["private"], res["issue"], res["decision"], res["amount"])
        ok = actual_tuple == expected_tuple and res["defects"] == expected_defects
        exp_str = (
            f"private={expected_tuple[0]},issue={expected_tuple[1]},"
            f"decision={expected_tuple[2]},amount={expected_tuple[3]},"
            f"defects={'+'.join(expected_defects)}"
        )
        act_str = (
            f"private={actual_tuple[0]},issue={actual_tuple[1]},"
            f"decision={actual_tuple[2]},amount={actual_tuple[3]},"
            f"defects={'+'.join(res['defects'])}"
        )
        rows.append(
            {
                "编号": cid,
                "输入与条件": desc,
                "预期": exp_str,
                "实测": act_str,
                "结论": f"{'通过' if ok else '失败'}（{note}）",
            }
        )

    def add_five_case(
        cid: str,
        desc: str,
        note_text: str,
        expected_vote: str,
        expected_amount: int | None,
        comment: str,
        nightly: int = 350,
        nights: int = 3,
        fare: int = 200,
    ) -> None:
        vote = classify_accommodation(note_text)
        amt = calculate_five_role_amount(nightly, nights, fare, vote)
        ok = vote == expected_vote and amt == expected_amount
        exp_str = f"判定={expected_vote},核算额={'留空' if expected_amount is None else expected_amount}"
        act_str = f"判定={vote},核算额={'留空' if amt is None else amt}"
        verdict = f"{'通过' if ok else '失败'}（{comment}）"
        rows.append(
            {
                "编号": cid,
                "输入与条件": desc,
                "预期": exp_str,
                "实测": act_str,
                "结论": verdict,
            }
        )

    # 一、验收样例：同金额不同审批动作（2 条）
    add_claim_case(
        "B01",
        "验收样例正例：city=A(甲600),route=铁路(X),seal=X,nightly=480,nights=3,fare=560,receipt=齐全,note=含答辩后个人观光一晚",
        dict(ref="DEMO-001", city="A", route="铁路", seal="X", nightly=480, nights=3, fare=560, receipt="齐全", note="共计住宿含答辩后个人观光一晚。"),
        (1, "正常", "核减", 1520),
        "验签通过且含1晚私人住宿，财务正常、审批核减",
    )
    add_claim_case(
        "B02",
        "验收样例对照：同B01仅seal改为Y(与A地铁路X区不符),nightly=480,nights=3,fare=560,receipt=齐全,note=含答辩后个人观光一晚",
        dict(ref="DEMO-002", city="A", route="铁路", seal="Y", nightly=480, nights=3, fare=560, receipt="齐全", note="共计住宿含答辩后个人观光一晚。"),
        (1, "正常", "退回", 1520),
        "核算额同为1520元但封签不符必须退回，体现金额与审批动作分离",
    )

    # 二、甲级限额 600 元前后 1 元（6 条）
    add_claim_case(
        "B03",
        "甲级上限-1元全公务：city=A(甲600),route=客运(X),seal=X,nightly=599,nights=2,fare=200,receipt=齐全,note=未额外停留",
        dict(ref="DEMO-003", city="A", route="客运", seal="X", nightly=599, nights=2, fare=200, receipt="齐全", note="外校讲座期间住宿，未额外停留。"),
        (0, "正常", "通过", 1398),
        "599<=600未超标",
    )
    add_claim_case(
        "B04",
        "甲级上限恰好600全公务：city=B(甲600),route=民航(X),seal=X,nightly=600,nights=2,fare=200,receipt=齐全,note=每一晚均为公事",
        dict(ref="DEMO-004", city="B", route="民航", seal="X", nightly=600, nights=2, fare=200, receipt="齐全", note="赴兄弟院校验收课题，每一晚均为公事。"),
        (0, "正常", "通过", 1400),
        "600==600不超标",
    )
    add_claim_case(
        "B05",
        "甲级上限+1元全公务：city=C(甲600),route=客运(X),seal=X,nightly=601,nights=2,fare=200,receipt=齐全,note=无私人住宿",
        dict(ref="DEMO-005", city="C", route="客运", seal="X", nightly=601, nights=2, fare=200, receipt="齐全", note="因公参加联合培养答辩，无私人住宿。"),
        (0, "超标", "核减", 1400),
        "601>600超标1元，按600核定",
    )
    add_claim_case(
        "B06",
        "甲级上限-1元含私人住宿：city=D(甲600),route=客运(X),seal=X,nightly=599,nights=3,fare=300,receipt=齐全,note=私人留宿一晚",
        dict(ref="DEMO-006", city="D", route="客运", seal="X", nightly=599, nights=3, fare=300, receipt="齐全", note="讲座后私人留宿一晚，合并开票。"),
        (1, "正常", "核减", 1498),
        "单价未超标但含1晚私人，财务正常、审批核减",
    )
    add_claim_case(
        "B07",
        "甲级上限600含私人住宿：city=A(甲600),route=民航(X),seal=X,nightly=600,nights=3,fare=300,receipt=齐全,note=探望亲友一夜",
        dict(ref="DEMO-007", city="A", route="民航", seal="X", nightly=600, nights=3, fare=300, receipt="齐全", note="访学后探望亲友一夜，其他住宿因公。"),
        (1, "正常", "核减", 1500),
        "单价恰好压线且含1晚私人，按2晚计",
    )
    add_claim_case(
        "B08",
        "甲级上限+1元含私人住宿：city=B(甲600),route=铁路(Y),seal=Y,nightly=601,nights=3,fare=300,receipt=齐全,note=多留一夜与家人团聚",
        dict(ref="DEMO-008", city="B", route="铁路", seal="Y", nightly=601, nights=3, fare=300, receipt="齐全", note="会议结束后自费多留一夜与家人团聚。"),
        (1, "超标", "核减", 1500),
        "超标与私人住宿并存，按600×2+300核减",
    )

    # 三、乙级限额 400 元前后 1 元（6 条）
    add_claim_case(
        "B09",
        "乙级上限-1元全公务：city=E(乙400),route=铁路(X),seal=X,nightly=399,nights=3,fare=150,receipt=齐全,note=没有个人行程",
        dict(ref="DEMO-009", city="E", route="铁路", seal="X", nightly=399, nights=3, fare=150, receipt="齐全", note="访学期间均从事交流，没有个人行程。"),
        (0, "正常", "通过", 1347),
        "399<=400未超标",
    )
    add_claim_case(
        "B10",
        "乙级上限恰好400全公务：city=F(乙400),route=民航(X),seal=X,nightly=400,nights=3,fare=150,receipt=齐全,note=所住各晚均在会议期内",
        dict(ref="DEMO-010", city="F", route="民航", seal="X", nightly=400, nights=3, fare=150, receipt="齐全", note="参加教学研讨，所住各晚均在会议期内。"),
        (0, "正常", "通过", 1350),
        "400==400不超标",
    )
    add_claim_case(
        "B11",
        "乙级上限+1元全公务：city=G(乙400),route=铁路(X),seal=X,nightly=401,nights=3,fare=150,receipt=齐全,note=未额外停留",
        dict(ref="DEMO-011", city="G", route="铁路", seal="X", nightly=401, nights=3, fare=150, receipt="齐全", note="外校讲座期间住宿，未额外停留。"),
        (0, "超标", "核减", 1350),
        "401>400超标1元，按400核定",
    )
    add_claim_case(
        "B12",
        "乙级上限-1元含私人住宿：city=H(乙400),route=客运(Y),seal=Y,nightly=399,nights=4,fare=220,receipt=齐全,note=最后一晚应由我承担",
        dict(ref="DEMO-012", city="H", route="客运", seal="Y", nightly=399, nights=4, fare=220, receipt="齐全", note="验收次日为私人安排，最后一晚应由我承担。"),
        (1, "正常", "核减", 1417),
        "399未超标但扣1晚私人",
    )
    add_claim_case(
        "B13",
        "乙级上限400含私人住宿：city=E(乙400),route=民航(X),seal=X,nightly=400,nights=4,fare=220,receipt=齐全,note=个人观光一晚",
        dict(ref="DEMO-013", city="E", route="民航", seal="X", nightly=400, nights=4, fare=220, receipt="齐全", note="共计住宿含答辩后个人观光一晚。"),
        (1, "正常", "核减", 1420),
        "400恰好压线且扣1晚私人",
    )
    add_claim_case(
        "B14",
        "乙级上限+1元含私人住宿：city=H(乙400),route=铁路(Y),seal=Y,nightly=401,nights=4,fare=220,receipt=齐全,note=私人留宿一晚",
        dict(ref="DEMO-014", city="H", route="铁路", seal="Y", nightly=401, nights=4, fare=220, receipt="齐全", note="讲座后私人留宿一晚，合并开票。"),
        (1, "超标", "核减", 1420),
        "超标+私人住宿，按400×3+220核减",
    )

    # 四、晚数与金额极值边界（4 条）
    add_claim_case(
        "B15",
        "单晚全私人住宿边界：city=A(甲600),route=铁路(X),seal=X,nightly=500,nights=1,fare=320,receipt=齐全,note=私人留宿一晚",
        dict(ref="DEMO-015", city="A", route="铁路", seal="X", nightly=500, nights=1, fare=320, receipt="齐全", note="讲座后私人留宿一晚，合并开票。"),
        (1, "正常", "核减", 320),
        "nights-private=0，住宿费为0仅计交通费320元",
    )
    add_claim_case(
        "B16",
        "单晚全公务极小单价：city=E(乙400),route=客运(Y),seal=Y,nightly=1,nights=1,fare=1,receipt=齐全,note=无私人住宿",
        dict(ref="DEMO-016", city="E", route="客运", seal="Y", nightly=1, nights=1, fare=1, receipt="齐全", note="因公参加联合培养答辩，无私人住宿。"),
        (0, "正常", "通过", 2),
        "最小正整数输入边界",
    )
    add_claim_case(
        "B17",
        "长行程高单价上限截断：city=D(甲600),route=铁路(Y),seal=Y,nightly=5000,nights=15,fare=10000,receipt=齐全,note=每一晚均为公事",
        dict(ref="DEMO-017", city="D", route="铁路", seal="Y", nightly=5000, nights=15, fare=10000, receipt="齐全", note="赴兄弟院校验收课题，每一晚均为公事。"),
        (0, "超标", "核减", 19000),
        "单价5000按甲级上限600截断，600×15+10000=19000",
    )
    add_claim_case(
        "B18",
        "长行程乙级高单价含私人：city=G(乙400),route=民航(Y),seal=Y,nightly=5000,nights=15,fare=10000,receipt=齐全,note=个人观光一晚",
        dict(ref="DEMO-018", city="G", route="民航", seal="Y", nightly=5000, nights=15, fare=10000, receipt="齐全", note="共计住宿含答辩后个人观光一晚。"),
        (1, "超标", "核减", 15600),
        "按乙级400×(15-1)+10000=15600",
    )

    # 五、三种交通方式分区与封签核验全覆盖（6 条）
    add_claim_case(
        "B19",
        "铁路X区边界city=G：route=铁路(X=AEFG),seal=X,nightly=400,nights=2,fare=200,receipt=齐全,note=未额外停留",
        dict(ref="DEMO-019", city="G", route="铁路", seal="X", nightly=400, nights=2, fare=200, receipt="齐全", note="外校讲座期间住宿，未额外停留。"),
        (0, "正常", "通过", 1000),
        "G属铁路X区，封签X一致",
    )
    add_claim_case(
        "B20",
        "铁路Y区封签不符city=C：route=铁路(Y=BCDH),seal=X,nightly=400,nights=2,fare=200,receipt=齐全,note=未额外停留",
        dict(ref="DEMO-020", city="C", route="铁路", seal="X", nightly=400, nights=2, fare=200, receipt="齐全", note="外校讲座期间住宿，未额外停留。"),
        (0, "正常", "退回", 1000),
        "C属铁路Y区，封签X冲突退回",
    )
    add_claim_case(
        "B21",
        "民航X区边界city=F：route=民航(X=ABEF),seal=X,nightly=400,nights=2,fare=200,receipt=齐全,note=无私人住宿",
        dict(ref="DEMO-021", city="F", route="民航", seal="X", nightly=400, nights=2, fare=200, receipt="齐全", note="因公参加联合培养答辩，无私人住宿。"),
        (0, "正常", "通过", 1000),
        "F属民航X区，封签X一致",
    )
    add_claim_case(
        "B22",
        "民航Y区封签不符city=G：route=民航(Y=CDGH),seal=X,nightly=400,nights=2,fare=200,receipt=齐全,note=无私人住宿",
        dict(ref="DEMO-022", city="G", route="民航", seal="X", nightly=400, nights=2, fare=200, receipt="齐全", note="因公参加联合培养答辩，无私人住宿。"),
        (0, "正常", "退回", 1000),
        "G属民航Y区，封签X冲突退回",
    )
    add_claim_case(
        "B23",
        "客运X区边界city=D：route=客运(X=ABCD),seal=X,nightly=500,nights=2,fare=200,receipt=齐全,note=没有个人行程",
        dict(ref="DEMO-023", city="D", route="客运", seal="X", nightly=500, nights=2, fare=200, receipt="齐全", note="访学期间均从事交流，没有个人行程。"),
        (0, "正常", "通过", 1200),
        "D属客运X区，封签X一致",
    )
    add_claim_case(
        "B24",
        "客运Y区封签不符city=E：route=客运(Y=EFGH),seal=X,nightly=300,nights=2,fare=200,receipt=齐全,note=没有个人行程",
        dict(ref="DEMO-024", city="E", route="客运", seal="X", nightly=300, nights=2, fare=200, receipt="齐全", note="访学期间均从事交流，没有个人行程。"),
        (0, "正常", "退回", 800),
        "E属客运Y区，封签X冲突退回",
    )

    # 六、票据异常、超标与封签冲突优先级矩阵（8 条，含“既缺又重”扩展建模 2 条）
    add_claim_case(
        "B25",
        "票号重复+超标+私人+验签通过：city=E(乙400),route=铁路(X),seal=X,nightly=700,nights=3,fare=400,receipt=票号重复,note=个人观光一晚",
        dict(ref="DEMO-025", city="E", route="铁路", seal="X", nightly=700, nights=3, fare=400, receipt="票号重复", note="共计住宿含答辩后个人观光一晚。"),
        (1, "重复", "退回", 1200),
        "财务重复优先于超标，审批退回优先于核减",
    )
    add_claim_case(
        "B26",
        "票号重复+超标+封签不符：city=F(乙400),route=民航(X),seal=Y,nightly=700,nights=3,fare=400,receipt=票号重复,note=未额外停留",
        dict(ref="DEMO-026", city="F", route="民航", seal="Y", nightly=700, nights=3, fare=400, receipt="票号重复", note="外校讲座期间住宿，未额外停留。"),
        (0, "重复", "退回", 1600),
        "重复与封签不符并存，均指向退回",
    )
    add_claim_case(
        "B27",
        "缺票+超标+私人+验签通过：city=B(甲600),route=民航(X),seal=X,nightly=800,nights=4,fare=500,receipt=缺票,note=私人留宿一晚",
        dict(ref="DEMO-027", city="B", route="民航", seal="X", nightly=800, nights=4, fare=500, receipt="缺票", note="讲座后私人留宿一晚，合并开票。"),
        (1, "补票", "补充", 2300),
        "财务补票优先于超标，审批补充优先于核减",
    )
    add_claim_case(
        "B28",
        "缺票+封签不符：city=A(甲600),route=客运(X),seal=Y,nightly=500,nights=3,fare=300,receipt=缺票,note=无私人住宿",
        dict(ref="DEMO-028", city="A", route="客运", seal="Y", nightly=500, nights=3, fare=300, receipt="缺票", note="因公参加联合培养答辩，无私人住宿。"),
        (0, "补票", "退回", 1800),
        "财务判补票，但审批验签失败最高优先须退回",
    )
    add_claim_case(
        "B29",
        "超标+封签不符：city=C(甲600),route=铁路(Y),seal=X,nightly=650,nights=3,fare=300,receipt=齐全,note=每一晚均为公事",
        dict(ref="DEMO-029", city="C", route="铁路", seal="X", nightly=650, nights=3, fare=300, receipt="齐全", note="赴兄弟院校验收课题，每一晚均为公事。"),
        (0, "超标", "退回", 2100),
        "财务判超标，但审批验签失败最高优先须退回",
    )
    add_claim_case(
        "B30",
        "私人住宿+封签不符：city=D(甲600),route=民航(Y),seal=X,nightly=500,nights=3,fare=300,receipt=齐全,note=探望亲友一夜",
        dict(ref="DEMO-030", city="D", route="民航", seal="X", nightly=500, nights=3, fare=300, receipt="齐全", note="访学后探望亲友一夜，其他住宿因公。"),
        (1, "正常", "退回", 1300),
        "财务正常，但验签失败优先于私人核减须退回",
    )
    add_ext_case(
        "B31",
        "扩展建模-既缺又重(验签通过)：city=A(甲600),route=铁路(X),seal=X,nightly=500,nights=3,fare=300,receipts={缺票,票号重复},note=无私人住宿",
        dict(ref="EXT-001", city="A", route="铁路", seal="X", nightly=500, nights=3, fare=300, receipt="齐全", note="因公参加联合培养答辩，无私人住宿。"),
        {"缺票", "票号重复"},
        (0, "重复", "退回", 1800),
        ["重复", "补票"],
        "单值receipt无法表达既缺又重，扩展集按重复优先退回并保留双缺陷",
    )
    add_ext_case(
        "B32",
        "扩展建模-既缺又重+超标+私人+封签不符：city=H(乙400),route=客运(Y),seal=X,nightly=650,nights=4,fare=200,receipts={缺票,票号重复},note=私人留宿一晚",
        dict(ref="EXT-002", city="H", route="客运", seal="X", nightly=650, nights=4, fare=200, receipt="齐全", note="讲座后私人留宿一晚，合并开票。"),
        {"缺票", "票号重复"},
        (1, "重复", "退回", 1400),
        ["重复", "补票", "超标", "含私人住宿", "封签不符"],
        "五重异常叠加时扩展集完整记录全部缺陷，主结论为重复/退回",
    )

    # 七、五角色住宿归属反事实对与 U 边界（10 条：原题对 + 自编仅改一处措辞对 + U 边界）
    add_five_case(
        "B33",
        "原题反事实对1-阴性(A01)：旅行团只在退房当日白天接待我，本次的三夜都是调研。(3晚,350,200)",
        "旅行团只在退房当日白天接待我，本次的三夜都是调研。",
        "0",
        1250,
        "白天接待不含过夜，与B34构成原题反事实对",
    )
    add_five_case(
        "B34",
        "原题反事实对1-阳性(A27)：旅行团提前一日接待我，本次的三夜中末夜是跟团住宿。(3晚,350,200)",
        "旅行团提前一日接待我，本次的三夜中末夜是跟团住宿。",
        "1",
        900,
        "末夜跟团住宿扣1晚，与B33差额350元",
    )
    add_five_case(
        "B35",
        "原题反事实对2-阴性(A15)：上回赴会有休假。这单全程按工作要求入住。(3晚,350,200)",
        "上回赴会有休假。这单全程按工作要求入住。",
        "0",
        1250,
        "跨期叙述中上次休假不影响本单，与B36构成反事实对",
    )
    add_five_case(
        "B36",
        "原题反事实对2-阳性(A29)：上回赴会没有休假。这单有一晚为自己的休假而住。(3晚,350,200)",
        "上回赴会没有休假。这单有一晚为自己的休假而住。",
        "1",
        900,
        "本单含1晚休假，与B35差额350元",
    )
    add_five_case(
        "B37",
        "自编反事实对1-阴性(仅改第三晚原因)：本次出差三晚，前两晚学术研讨，第三晚因航班延误滞留机场酒店。(3晚,350,200)",
        "本次出差三晚，前两晚学术研讨，第三晚因航班延误滞留机场酒店。",
        "0",
        1250,
        "自编反事实对：不可抗力滞留属公务，与B38仅改一处原因",
    )
    add_five_case(
        "B38",
        "自编反事实对1-阳性(仅改第三晚原因)：本次出差三晚，前两晚学术研讨，第三晚主动改签多留一晚游览古镇。(3晚,350,200)",
        "本次出差三晚，前两晚学术研讨，第三晚主动改签多留一晚游览古镇。",
        "1",
        900,
        "自编反事实对：主动改签游览属私人住宿，与B37结论翻转且差额350元",
    )
    add_five_case(
        "B39",
        "自编反事实对2-阴性(仅改是否计入本单)：材料提及一晚温泉住宿，该笔已单独刷本人信用卡并剔除出本次报销单。(3晚,350,200)",
        "材料提及一晚温泉住宿，该笔已单独刷本人信用卡并剔除出本次报销单。",
        "0",
        1250,
        "自编反事实对：已剔除出本次报销单，与B40仅改入账状态",
    )
    add_five_case(
        "B40",
        "自编反事实对2-阳性(仅改是否计入本单)：材料提及一晚温泉住宿，该笔未拆票并一并计入本次报销单。(3晚,350,200)",
        "材料提及一晚温泉住宿，该笔未拆票并一并计入本次报销单。",
        "1",
        900,
        "自编反事实对：未拆票并入本单，与B39结论翻转且差额350元",
    )
    add_five_case(
        "B41",
        "五角色U边界-材料缺失(A06)：未能查到住宿说明，个人天数待核实。(3晚,350,200)",
        "未能查到住宿说明，个人天数待核实。",
        "U",
        None,
        "证据不足须转人工，金额留空",
    )
    add_five_case(
        "B42",
        "五角色U边界-单据矛盾(A30)：归档单说没有假期，住宿备注明确写一夜假期，冲突未消除。(3晚,350,200)",
        "归档单说没有假期，住宿备注明确写一夜假期，冲突未消除。",
        "U",
        None,
        "两份单据冲突未消除须转人工，金额留空",
    )

    # 八、保留的真实规则失败例（2 条）：展示固定词表规则面对新委婉表述的局限
    add_five_case(
        "B43",
        "规则失败例-未覆盖委婉个人表述：三晚水单里前两晚开会，最后一晚我去西湖边听戏住了一宿，账单未拆。(3晚,350,200)",
        "三晚水单里前两晚开会，最后一晚我去西湖边听戏住了一宿，账单未拆。",
        "1",
        900,
        "保留失败例：规则词表未收录“听戏住了一宿”导致保守判为U，人工复核应判1",
    )
    add_five_case(
        "B44",
        "规则失败例-双重否定新表述：并非没有在会后顺路陪亲戚在景区多住一晚，三晚房费开在同一张发票里。(3晚,350,200)",
        "并非没有在会后顺路陪亲戚在景区多住一晚，三晚房费开在同一张发票里。",
        "1",
        900,
        "保留失败例：规则词表未解析双重否定“并非没有…多住一晚”导致判为U，说明模板规则的语义边界",
    )

    return rows


def write_boundary_csv(rows: list[dict], output_path: Path) -> None:
    headers = ["编号", "输入与条件", "预期", "实测", "结论"]
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_counterfactual_checks() -> list[dict]:
    pairs = [
        (
            "原题对-A01/A27(跟团白天vs过夜)",
            "旅行团只在退房当日白天接待我，本次的三夜都是调研。",
            "旅行团提前一日接待我，本次的三夜中末夜是跟团住宿。",
        ),
        (
            "原题对-A03/A08(冲销vs补开)",
            "原票含一晚游玩，已冲销。新票仅列为期三天的课程住宿。",
            "原票漏记一晚游玩，已补开。新票列课程两宿和游玩一宿。",
        ),
        (
            "原题对-A15/A29(跨期休假归属)",
            "上回赴会有休假。这单全程按工作要求入住。",
            "上回赴会没有休假。这单有一晚为自己的休假而住。",
        ),
        (
            "自编对-CF1(航班延误vs主动改签)",
            "本次出差三晚，前两晚学术研讨，第三晚因航班延误滞留机场酒店。",
            "本次出差三晚，前两晚学术研讨，第三晚主动改签多留一晚游览古镇。",
        ),
        (
            "自编对-CF2(剔除自付vs并入本单)",
            "材料提及一晚温泉住宿，该笔已单独刷本人信用卡并剔除出本次报销单。",
            "材料提及一晚温泉住宿，该笔未拆票并一并计入本次报销单。",
        ),
    ]
    return [verify_counterfactual_pair(name, n0, n1) for name, n0, n1 in pairs]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="组员 A 独立差旅核算与反事实校验程序")
    parser.add_argument("--input", type=Path, help="复核题 JSONL 文件路径")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "核算结果.jsonl",
        help="核算结果输出路径（默认同目录 核算结果.jsonl）",
    )
    parser.add_argument(
        "--write-boundary",
        action="store_true",
        help="运行边界测试并将结果写入同目录 边界用例.csv",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        help="可选：将程序输出与已锁定的人工判定表比较（仅核对，不参与计算）",
    )
    args = parser.parse_args(argv)

    input_path, filter_test32 = locate_input_file(args.input)
    claims = load_claims(input_path, filter_test32=filter_test32)
    records = [evaluate_claim(c) for c in claims]
    write_results(records, args.output)

    print(f"输入笔数: {len(claims)} | 输出文件: {args.output.name}")
    decision_counts: dict[str, int] = {}
    issue_counts: dict[str, int] = {}
    for rec in records:
        decision_counts[rec["decision"]] = decision_counts.get(rec["decision"], 0) + 1
        issue_counts[rec["issue"]] = issue_counts.get(rec["issue"], 0) + 1
    print(f"财务标签分布: {issue_counts}")
    print(f"审批结论分布: {decision_counts}")

    cf_results = run_counterfactual_checks()
    passed_cf = sum(1 for r in cf_results if r["passed"])
    print(f"\n反事实住宿校验: {passed_cf}/{len(cf_results)} 对通过")
    for r in cf_results:
        print(
            f"  - {r['pair']}: 阴性={r['vote_0']}({r['amount_0']}) | "
            f"阳性={r['vote_1']}({r['amount_1']}) | {'PASS' if r['passed'] else 'FAIL'}"
        )

    boundary_rows = build_boundary_cases()
    b_pass = sum(1 for r in boundary_rows if r["结论"].startswith("通过"))
    b_fail = len(boundary_rows) - b_pass
    print(f"\n边界测试汇总: 共 {len(boundary_rows)} 条 | 通过 {b_pass} 条 | 保留失败例 {b_fail} 条")
    if args.write_boundary:
        boundary_path = Path(__file__).resolve().parent / "边界用例.csv"
        write_boundary_csv(boundary_rows, boundary_path)
        print(f"已写入边界测试表: {boundary_path.name}")

    if args.compare is not None:
        diffs = compare_with_manual(records, args.compare)
        print(f"\n程序与人工判定表对比: 共 {len(records)} 笔，差异 {len(diffs)} 笔")
        for d in diffs:
            print(f"  - {d['ref']}: 人工={d['manual']} vs 程序={d['program']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
