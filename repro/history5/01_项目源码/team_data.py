"""Generate the extra fixed S5 challenge, with answers kept out of inference inputs."""

import hashlib
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "03_数据集与评测"
CASES = DATA / "five_cases.jsonl"
GOLD = DATA / "five_answers.json"

# Counterfactual pairs. The invoice has three nights in both halves.
PAIRS = """酒店的周末记录是上学期携家人出游的旧票。这张三晚只报实验。|酒店的周末记录就是本期的。三晚里有一晚携家人游玩。
拟休假一夜的申请撤回了，三晚见习照常。|拟休假一夜的申请获批了，三晚里有一晚休假。
我帮同住者预订了一晚个人住宿，那笔未列入我的账单。|我给自己预订的一晚个人住宿列入了我的账单。
三晚夜班工作之余偶尔逛街，住宿均为值班需要。|两晚夜班工作结束后又逛了一天，第三晚纯为游玩。
旅行团只在退房当日白天接待我，本次的三夜都是调研。|旅行团提前一日接待我，本次的三夜中末夜是跟团住宿。
会议后我留下看望朋友，另开的那张私人发票已自费结清。|会议后我留下看望朋友，私人那一夜尚在这张发票里。
更正前的版本多列一晚休闲，更正后三晚都在驻场。|更正前的版本写三晚驻场，更正后发现有一晚休闲。
配偶另外住店，所报三晚都由本人带队比赛。|配偶另外住店，所报三晚中本人有一晚用于家庭聚会。
第三晚错标为休假，随附的当晚监考签到表已澄清。|第三晚错标为监考，核实是本人个人假期。
旅行手册写着增住一宿，实际当天返校，票内三宿全为公事。|旅行手册写着当天返校，实际私人增住一宿，票内已有此项。
这三晚在项目现场。下一趟才准备见家人。|这三晚里头两晚在项目现场。最后一晚用来见家人。
本人住宿全在科研日程内，晚饭后短暂看望亲友。|本人住宿只有两晚在科研日程内，余下一晚用于看望亲友。
去年的培训结束后多留一天观光。本次没有附加行程。|去年的培训没有额外安排。这次我在所报三晚里留出一晚观光。
住店期间有半天空档，第三夜仍为次日公事提前驻点。|住店期间有半天空档，第三夜专门留下参加私人聚会。
休息日整晚做样本登记，住宿三晚都有公务记录。|休息日整晚自由活动，住宿三晚中仅此一晚无公事。
一夜私事曾在订单里，已由我拆分付款，本次报销全为项目。|一夜私事仍在本订单里，未拆分付款，报销时请扣去。
私人延住是对方来访人员的事。本人住宿三晚均系路演。|私人延住的是我。本人路演住两晚，另有一晚私住也报上了。
准备多留一晚参加婚礼，最终只线上参加，住宿三晚由会议安排。|我参加了婚礼。所报三晚有两晚会议住宿，余下就是婚礼当晚。
本张发票开的是三晚授课，假期探访在开票日期以外。|本张发票开的是两晚授课和一晚假期探访。
休假原排在最后一晚，临时补课导致整段均因公。|补课原排在最后一晚，调课后我在酒店度过了个人假期。
返程列车停运使第三晚成为必要的公务住宿。|返程列车正常，我放弃返回是因为想多住一夜逛古城。
假期住亲戚家不在酒店入账，此处三晚全为驻会。|在酒店度过一晚假期，已连同两晚驻会一起入账。
材料提到一晚探访，那是随行老师的账。本单本人外勤三晚。|材料提到一晚探访，那是我本人的账。本单其余为外勤。
提前到场一夜是布置设备的工作安排，其余开会。|提前到场一夜是私人旅游的安排，其余开会。
留宿三晚，包括周日的项目答辩准备。|留宿三晚，包括周日专程见老同学的一晚。
上回赴会有休假。这单全程按工作要求入住。|上回赴会没有休假。这单有一晚为自己的休假而住。
原票含一晚游玩，已冲销。新票仅列为期三天的课程住宿。|原票漏记一晚游玩，已补开。新票列课程两宿和游玩一宿。
陪家属住了一夜是上周，三天前开始的本次全属公派值守。|三天前开始的本次值守占两夜，账单还含一夜陪家属的住宿。
账面最后一晚看似空闲，实际通宵整理数据。|账面最后一晚看似整理数据，实际为本人度假。
三晚住宿都在校际比赛期间，另一次探亲没有报账。|两晚住宿在校际比赛期间，探亲那晚也报在这三晚之中。
三晚全部用于考察。曾想单独游览一宿，已放弃。|三晚之中仅两晚用于考察。我确实单独游览了一宿。
因会务需要我周五晚还在现场，次日白天才去逛街。|会务已经结束，周五晚特意住下只为次日逛街，账单包括这晚。"""

UNRESOLVED = """末夜是否属于本次公差，现有材料没写，仍待确认。
两张清单在个人住宿一栏分别写零和一，无法确定哪张有效。
申请人还没确认延住的那晚有没有并入本单。
酒店说一晚私住尚在票内，经办人说已拆票，需核对。
行程说明缺失，三晚性质暂时不详。
住宿记录有一处涂改，个人过夜数无法辨认。
无法确认最后那晚是否为工作需要，请等单位回函。
末夜写了待查，现阶段不能判断公私性质。
日程表写休假，签到册又显示同一夜值班，目前无法裁定。
私住一晚可能在本单，也可能在另一张票上，还没查清。
未能查到住宿说明，个人天数待核实。
归档单说没有假期，住宿备注明确写一夜假期，冲突未消除。
只有酒店名称，无法确定本次是否包含私人一晚。
末晚是否探亲还是因公留宿尚无结论。
个人款是否已由本人自行结算仍不明，正在联系。
有关个人住宿的两份证明互相矛盾，需本人解释。"""

REQUESTS = {
    "A": [
        "核账时只看实报总金额。",
        "这次可报销多少钱？",
        "只给一个最终核算数额即可。",
        "报表只缺应报的总钱数。",
        "学校应承担的合计是多少元？",
        "请回复这张申请核减之后的人民币合计。",
        "对账用，告诉我核定费用总数。",
        "这趟差旅最后能报多少？",
    ],
    "D": [
        "只想知道申请是否获准。",
        "请存档这次最终审批状态。",
        "这张报销被批准了吗？",
        "经费申请有没有通过？",
        "想确认最后是退回还是放行。",
        "仅需差旅审核结论。",
        "我想查一下这次批复的结果。",
        "只给本单最终处理决定。",
    ],
    "N": [
        "请把金额跟审批结论一并保存。",
        "我要收款账号和姓名。",
        "请连同发票和明细全部转交。",
        "暂时不需要任何结果。",
        "提供住宿地点和行程原文。",
        "能否把原始材料装订留档？",
        "先不留存，稍后再定。",
        "请把报销总计、批复一起发来。",
    ],
}


def encode(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def make():
    data = []
    gold = {}
    refs = json.loads((DATA / "answers.json").read_text(encoding="utf8"))

    def add(group, c, answer, pair=None):
        assert c["ref"] not in gold
        data.append({"group": group, "claim": c, "pair": pair})
        gold[c["ref"]] = {"business": answer}

    for line in (DATA / "travel.jsonl").read_text(encoding="utf8").splitlines():
        x = json.loads(line)
        if x["ref"].startswith("TEST"):
            add("main", x, refs[x["ref"]])
    for line in (DATA / "contrast32.jsonl").read_text(encoding="utf8").splitlines():
        x = json.loads(line)
        add("contrast", x["claim"], x["gold"], x["pair"])

    def base(i, note):
        return {
            "ref": f"CUSTOM-{400 + i}",
            "city": "A",
            "route": "铁路",
            "note": note,
            "nights": 3,
            "nightly": 350,
            "fare": 200,
            "seal": "X",
            "receipt": "齐全",
            "extra": "常规",
        }

    for pair, line in enumerate(PAIRS.splitlines()):
        assert len(line.split("|")) == 2
        for private, note in enumerate(line.split("|")):
            add(
                "transfer",
                base(2 * pair + private, note),
                {
                    "private": private,
                    "issue": "正常",
                    "amount": [1250, 900][private],
                    "decision": ["通过", "核减"][private],
                },
                pair + 1,
            )
    for i, note in enumerate(UNRESOLVED.splitlines()):
        add("unclear", base(64 + i, note), None)
    assert len(data) == 432 and len({x["claim"]["note"] for x in data if x["group"] != "main"}) == 112
    inputs = [
        (k, q, permission)
        for k, qs in REQUESTS.items()
        for q in qs
        for permission in ("amount", "decision", "none")
    ] * 6
    Random(261216).shuffle(inputs)
    for case, (k, q, permission) in zip(data, inputs, strict=True):
        case["archive"] = {"request": q, "permit": permission}
        gold[case["claim"]["ref"]]["intent"] = k
    return "".join(encode(c) + "\n" for c in data).encode("utf8"), (encode(gold) + "\n").encode("utf8")


if __name__ == "__main__":
    for f, b in zip([CASES, GOLD], make(), strict=True):
        if f.is_file():
            if f.read_bytes() != b:
                raise SystemExit(f"冻结输入内容不符，未覆盖 {f.name}")
        else:
            f.write_bytes(b)
        print(f.name, hashlib.sha256(b).hexdigest())
