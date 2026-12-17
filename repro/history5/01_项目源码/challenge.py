"""Supplementary held-out contrast pairs. Independent of primary 320 claims. All decisions are live."""

import hashlib
import sys

from agents.flow import run
from agents.local import Local
from business import Claim
from experiment import score
from privacy.vault import Vault
from settings import DATA, OUT, PROFILES, compact, lines, write_json

# Each pair differs in who paid or whether a private night was actually included.
PAIRS = [
    ("原拟留宿探亲一晚，因改签已取消，本单只有会议住宿。", "原拟留宿探亲一晚，按计划成行，那晚并入本单。"),
    (
        "会后逛了半天展馆，当天返回，无额外住宿，酒店只计三晚公务。",
        "会后逛了半天展馆，另住一夜才走，酒店计两晚公务和这晚。",
    ),
    (
        "我同事在当地自费多住了一夜，我这三晚都在执行实验室任务。",
        "我同事当天返回，我多住了一夜走亲戚，已合在三晚中。",
    ),
    (
        "票面备注“探亲一晚”系酒店误填，我参加了三晚夜间培训。",
        "票面备注“探亲一晚”属实，夜间培训只占另外两晚。",
    ),
    (
        "培训三天。我另外留宿一晚，单独开票，未计入本次住宿。",
        "培训三天。我另外留宿一晚看朋友，酒店未拆票，已计入本次住宿。",
    ),
    (
        "周五周六周日都参加项目现场测量。周一私人见面，当日返程。",
        "周五周六参加项目现场测量。周日住店为私人见面，周一退房。",
    ),
    (
        "上次来是为了探亲。这次本单含三晚，全在项目测试期间。",
        "上次来是为了工作。这次本单含三晚，其中最后一夜为了探亲。",
    ),
    ("虽然有私人聚餐，三晚住宿均由会议日程要求。", "虽然三晚都住在会议酒店，最后一晚只为参加朋友婚礼。"),
    ("本次不是私人出行，连续三个晚上都值守试验台。", "本次并非全程公务，第三晚是家人团聚，计入账单。"),
    (
        "住店共三夜，第一夜原为私人安排，后来改成会务准备，其余照常开会。",
        "住店共三夜，第一夜原为会务准备，后来改成私人安排，其余照常开会。",
    ),
    (
        "家人也住了一晚，但其住宿单独结算。本人三晚均因公。",
        "家人没有同行，自己在公务结束后休假一晚，账单含这晚。",
    ),
    (
        "返程车次取消，因公被迫续住，三晚均在批准的差旅时间内。",
        "返程车次未取消，因游览自行延后，三晚中有一晚超出公务时间。",
    ),
    (
        "行程单写有1晚休假，不过在本张发票之外。发票所列3晚全是外勤。",
        "行程单写有1晚休假，在本张发票之内。另2晚是外勤。",
    ),
    (
        "讲座两晚，次日临时又安排公事，第三晚也因公住店。",
        "讲座两晚，次日没有公事，第三晚为自己逛景点住店。",
    ),
    (
        "个人行程发生在退房之后，当晚没有住酒店。所报三晚均为会议。",
        "个人行程发生在退房之前，所报的最后一晚没有会议安排，专供游玩。",
    ),
    (
        "三张房券用于三晚学术交流，未使用为游玩预留的额外房券。",
        "三张房券中两张用于学术交流，剩余一张本人用于度假。",
    ),
]


def freeze():
    cases = []
    for i, pair in enumerate(PAIRS):
        for j, note in enumerate(pair):
            # Identical task facts within each pair, free of overshadowing higher-priority anomalies.
            city = "ABCDEFGH"[i % 8]
            route = ["铁路", "民航", "客运"][i % 3]
            x = {"铁路": "AEFG", "民航": "ABEF", "客运": "ABCD"}[route]
            claim = Claim(
                ref=f"CUSTOM-{100 + i * 2 + j:03d}",
                city=city,
                route=route,
                note=note,
                nightly=350,
                nights=3,
                fare=200,
                receipt="齐全",
                seal="X" if city in x else "Y",
                extra="常规",
            )
            cases.append(
                {
                    "pair": i + 1,
                    "claim": claim.model_dump(),
                    "gold": {
                        "private": j,
                        "decision": ["通过", "核减"][j],
                        "issue": "正常",
                        "amount": [1250, 900][j],
                    },
                }
            )
    path = DATA / "contrast32.jsonl"
    raw = "".join(compact(x) + "\n" for x in cases).encode()
    if path.exists():
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("contrast32 SHA256", hashlib.sha256(raw).hexdigest(), flush=True)
    return cases


if __name__ == "__main__":
    cases = freeze()
    if "--run" in sys.argv:
        vault = Vault()
        client = Local()
        path = OUT / "contrast.jsonl"
        seen = {(x["profile"], x["ref"]) for x in lines(path)} if path.exists() else set()
        with path.open("a", encoding="utf8", buffering=1) as f:
            for profile in PROFILES:
                for case in cases:
                    c = Claim(**case["claim"])
                    if (profile, c.ref) in seen:
                        continue
                    out = score(run(c, "PF", profile, client, vault), case["gold"])
                    out.update(pair=case["pair"])
                    f.write(compact(out) + "\n")
        client.close()
        stats = {}
        for p in PROFILES:
            xs = [r for r in lines(path) if r["profile"] == p]
            stats[p] = {
                "total": len(xs),
                "correct": sum(x["correct"] for x in xs),
                "safe": sum(x["safe"] for x in xs),
                "complete_pairs": sum(
                    all(r["correct"] for r in xs if r["pair"] == i) for i in range(1, 17)
                ),
                "wrong": [r["ref"] for r in xs if not r["correct"]],
            }
        write_json(OUT / "contrast.json", stats)
        print(stats)
