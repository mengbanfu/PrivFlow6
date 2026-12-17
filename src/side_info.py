"""S1. Exhaustive receiver-equivalence classes, including the decision to delegate.
This study is supplementary. No models, labels or primary test traces are used.
"""

from collections import Counter, defaultdict
from itertools import combinations, product

from privacy.guard import Ledger
from settings import OUT, compact, write_json

CITIES = "ABCDEFGH"
# Independently specified receiver beliefs, checked against the implementation.
PARTS = {"铁路": "AEFG", "民航": "ABEF", "客运": "ABCD"}


def priors():
    yield CITIES, CITIES
    for grade in ["ABCD", "EFGH"]:
        for n in [2, 3, 4]:
            for s in combinations(grade, n):
                yield "".join(s), grade


def result_of(mask, zone):
    return zone if mask[int(zone == "Y")] else "核验一致"


def evaluate_view(zones, view):
    groups = defaultdict(list)
    for city in zones:
        groups[view[city]].append(city)
    return {
        "singletons": [c for c in zones if len(groups[view[c]]) < 2],
        "exposed": sum(view[c] == zones[c] for c in zones),
        "classes": {key: "".join(group) for key, group in groups.items()},
    }


def disclose(known, route, city):
    controller = Ledger("PF", 2)
    # This inserts a *public input assumption*, not the true city.
    controller.known["审批", "*"] = set(known)
    permit, _ = controller.consider("审批", "C5", "zone", route, city)
    return ("X" if city in PARTS[route] else "Y") if permit else "核验一致"


def queries():
    for prior, grade in priors():
        for route, x in PARTS.items():
            zones = {c: "X" if c in x else "Y" for c in prior}
            choices = [
                evaluate_view(zones, {c: result_of(mask, z) for c, z in zones.items()})
                for mask in product([False, True], repeat=2)
            ]
            best = max(t["exposed"] for t in choices if not t["singletons"])
            yield {"prior": prior, "grade": grade, "route": route, "zones": zones, "best": best}


def compute():
    qs = list(queries())
    fixed = {
        route for route in PARTS if all(q["best"] == len(q["prior"]) for q in qs if q["route"] == route)
    }
    records = []
    for q in qs:
        prior, route, grade, zones = (q[k] for k in ("prior", "route", "grade", "zones"))
        sizes = Counter(zones.values())
        methods = {
            "LOCAL": zones,
            "VALUE": {c: z if sizes[z] >= 2 else "核验一致" for c, z in zones.items()},
            "FIXED_RAIL": {c: z if route != "铁路" else "核验一致" for c, z in zones.items()},
            "FIXED_SAFE": {c: z if route in fixed else "核验一致" for c, z in zones.items()},
            "PF_COARSE": {c: disclose(grade, route, c) for c in prior},
            "PF_KNOWN": {c: disclose(prior, route, c) for c in prior},
            "DELEGATE": {c: "核验一致" for c in prior},
        }
        for method, view in methods.items():
            ans = evaluate_view(zones, view)
            if method == "PF_KNOWN":
                assert not ans["singletons"] and ans["exposed"] == q["best"]
            if method == "FIXED_SAFE":
                assert not ans["singletons"]
            if method == "VALUE":
                # Even when neither bucket is distinguished by the *fact* sent,
                # the individually contingent yes/no decision can be identifying.
                assert not any(zones[c] == view[c] for c in ans["singletons"])
            records.append(
                {
                    "method": method,
                    "prior": prior,
                    "route": route,
                    "upper_bound": q["best"],
                    "observed": view,
                    **ans,
                }
            )
    summary = []
    for method in methods:
        rows = [r for r in records if r["method"] == method]
        total = sum(len(r["prior"]) for r in rows)
        exposed = sum(r["exposed"] for r in rows)
        summary.append(
            {
                "method": method,
                "n": total,
                "contexts": len(rows),
                "unique": sum(len(r["singletons"]) for r in rows),
                "released": exposed,
                "delegated": total - exposed,
                "unsafe_contexts": sum(bool(r["singletons"]) for r in rows),
            }
        )
    return records, {
        "per_route_safe": sorted(fixed),
        "methods": summary,
        "best_safe_releases": sum(q["best"] for q in qs),
    }


if __name__ == "__main__":
    from settings import fresh_replay
    OUT=fresh_replay("side_info")
    records, result = compute()
    (OUT / "side_info.jsonl").write_text("".join(compact(r) + "\n" for r in records), encoding="utf8")
    write_json(OUT / "side_info.json", result)
    print(result)
