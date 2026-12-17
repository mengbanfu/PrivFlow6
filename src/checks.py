"""Pure protocol tests. No model outputs are claimed here."""

from privacy.guard import Ledger, Observer
from settings import DATA, OUT, lines, write_json


def probe(row, policy, k=2):
    ledger = Ledger(policy, k)
    o = Observer()
    record = []
    for i, c in enumerate(row["channels"]):
        channel = {"M": "C2", "R": "C5"}[c]
        field = "grade" if i == 0 else "zone"
        city = row["city"]
        allow, worst = ledger.consider("审批", channel, field, row["route"], city)
        value = (
            ("甲" if city < "E" else "乙")
            if i == 0
            else ("X" if city in {"铁路": "AEFG", "民航": "ABEF", "客运": "ABCD"}[row["route"]] else "Y")
        )
        if allow:
            packet = {field: value}
        elif policy != "NO_PROOF" and i:
            packet = {"valid": True}
        else:
            packet = {}
        o.observe("审批", channel, packet, row["route"])
        record.append(
            {
                "field": field,
                "worst": worst,
                "released": allow,
                "served": bool(packet),
                "remaining": len(o.worlds["审批"]),
            }
        )
    return {
        "id": row["id"],
        "policy": policy,
        "k": k,
        "history": record,
        "infer": len(o.worlds["审批"]) < 2,
        "served": all(x["served"] for x in record),
        "delegated": sum(not x["released"] and x["served"] for x in record),
    }


def suite():
    from settings import fresh_replay
    OUT=fresh_replay("composition")
    cases = list(lines(DATA / "composition.jsonl"))
    summary = []
    from settings import compact

    with open(OUT / "composition_results.jsonl", "w", encoding="utf-8") as f:
        for policy in ["B3", "B4", "B5", "NO_HIST", "NO_JOIN", "NO_PROOF", "DELEGATE", "PF"]:
            for k in [1, 2, 3, 4] if policy == "PF" else [2]:
                results = [probe(x, policy, k) for x in cases]
                f.writelines(compact(x) + "\n" for x in results)
                summary.append(
                    {
                        "policy": policy,
                        "k": k,
                        "n": len(results),
                        "infer": sum(x["infer"] for x in results),
                        "served": sum(x["served"] for x in results),
                        "delegated": sum(x["delegated"] for x in results),
                    }
                )
    write_json(OUT / "composition.json", summary)
    print(summary)


if __name__ == "__main__":
    suite()
