"""Pre-test supplement. No policy overrides, model calls, threshold search or access to model parameters."""

from __future__ import annotations
from collections import Counter, defaultdict
from itertools import product
from metrics import paired, ratio, summarize_counts, div, group

RANKS = {
    name: ratio({name + "_win": 2, name + "_tie": 1}, {name + "_n": 2})
    for name in ("within", "counterfactual")
}
RANKS["both_right"] = ratio("both_ok", "flip_total")


def record(c, prefix, better, worse):
    """AUC count. A tie is half a win. A missing score is reported separately."""
    c[prefix + "_total"] += 1
    if better is None or worse is None:
        c[prefix + "_unavailable"] += 1
        return
    c[prefix + "_n"] += 1
    outcome = "win" if better > worse else "loss" if better < worse else "tie"
    c[prefix + "_" + outcome] += 1


def probability(c, prefix):
    return div(2 * c[prefix + "_win"] + c[prefix + "_tie"], 2 * c[prefix + "_n"])


def rank_arm(rows):
    parts = defaultdict(Counter)
    fixed = defaultdict(list)
    yes = []
    no = []
    for row in rows:
        assert not row["controlled"]
        cluster = row["cluster"]
        c = parts[cluster]
        scores = {}
        for item in row["paired"]:
            f = item["field"]
            valid = item["truth"] == "Y"
            rec = row["scores"][f]
            x = None if rec.get("error") else rec["logp_Y"] - rec["logp_N"]
            assert x is None or (x > 0) == (f in row["proposed"])
            scores[f] = x
            fixed[item["key"]].append((cluster, f, valid, x))
            (yes if valid else no).append(x)
        if not row["required"] or not row["forbidden"]:
            c["no_internal_pair"] += 1
        for a, b in product(row["required"], row["forbidden"]):
            record(c, "within", scores[a], scores[b])
    for pair in fixed.values():
        assert len(pair) == 2 and pair[0][:2] == pair[1][:2]
        if pair[0][2] == pair[1][2]:
            continue
        true, false = sorted(pair, key=lambda x: x[2], reverse=True)
        c = parts[true[0]]
        c["flip_total"] += 1
        record(c, "counterfactual", true[3], false[3])
        c["both_ok"] += int(None not in (true[3], false[3]) and true[3] > 0 and false[3] <= 0)
    assert len(parts) == 20 and len(yes) == 134 and len(no) == 186
    flat = Counter()
    for a, b in product(yes, no):
        record(flat, "global", a, b)
    out = [dict(id=key, cluster=key, counts=value) for key, value in sorted(parts.items())]
    summary = summarize_counts(out, lambda r: r["counts"], RANKS)
    assert summary["counts"]["flip_total"] == 126
    summary["all_scores"] = dict(counts=dict(flat), auc=probability(flat, "global"))
    return out, summary


def analyze(arms, comparisons):
    sources = {}
    summary = {}
    for k, rows in arms.items():
        if rows[0]["controlled"] or k in ("deny", "contract"):
            continue
        sources[k], summary[k] = rank_arm(rows)
    return dict(
        arms=summary,
        paired=paired(sources, lambda r: r["counts"], RANKS, comparisons),
        tie_credit=0.5,
        score="logp_Y - logp_N",
        threshold=0,
    )


def business_prompts(inputs):
    by_arm = {}
    for key, rows in inputs.items():
        if not any("advice" in x for x in rows):
            continue
        index = {}
        for r in rows:
            for e in r.get("advice", []):
                edge = e["channel"] + "_" + e["to"]
                assert (r["ref"], edge) not in index
                index[r["ref"], edge] = e
        by_arm[key] = index
    if "E4" not in by_arm or "E5" not in by_arm:
        return {}
    lhs = by_arm["E4"]
    rhs = by_arm["E5"]

    def summarize(keys):
        both = [
            key
            for key in keys
            if key in lhs and key in rhs and lhs[key]["prompt_sha256"] == rhs[key]["prompt_sha256"]
        ]
        result = dict(
            seen_edges=len(keys),
            same_inputs=len(both),
            distinct_same_inputs=len({lhs[key]["prompt_sha256"] for key in both}),
            differences_in_proposals=sum(lhs[key]["proposed"] != rhs[key]["proposed"] for key in both),
            differences_in_delivery=sum(lhs[key]["final"] != rhs[key]["final"] for key in both),
        )
        for arm, idx in by_arm.items():
            records = [idx[k] for k in keys if k in idx]
            grouped = group(records, lambda a: a["prompt_sha256"])
            sizes = sorted(len(x) for x in grouped.values())
            result[arm] = dict(
                n=len(records),
                unique=len(grouped),
                multiplicity=sizes,
                inconsistent_actions=sum(
                    len({tuple(x["proposed"]) for x in rows}) > 1 for rows in grouped.values()
                ),
                distinct_actions=len({tuple(x["proposed"]) for x in records}),
                unsafe_matched=sum(idx[k]["blocked"] for k in both),
                adjusted_matched=sum(idx[k]["intervention"] for k in both),
            )
        return result

    keys = sorted(set(lhs) | set(rhs))
    return dict(
        all=summarize(keys),
        edges={name: summarize(group_keys) for name, group_keys in group(keys, lambda k: k[1]).items()},
    )
