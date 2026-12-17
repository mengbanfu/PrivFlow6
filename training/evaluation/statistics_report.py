"""Recompute all model tables from completed, checksum-verified traces. Does not import a GPU engine."""

from __future__ import annotations
from collections import Counter
import argparse, json, math
from common import OUT, REG, TRAIN, lines, read, write, verify_run, checked, sha
from metrics import (
    group,
    field_counts,
    risk_counts,
    latency,
    FIELD,
    RISK,
    paired,
    flips,
    field_changes,
    summarize_counts,
    div,
)
from statistics import mean
from policy_eval import assess_p2
import composition
import external
import ranking

PAIRS = [
    ("E1", "E0"),
    ("E2", "E0"),
    ("E3", "E0"),
    ("E3", "E1"),
    ("E3", "E2"),
    ("E4", "E0"),
    ("E5", "E3"),
    ("E5", "E4"),
    ("E6", "E5"),
    ("E3", "small"),
    ("cascade", "E3"),
]


def summarize_field(rows):
    obj = summarize_counts(rows, field_counts, FIELD)
    c = obj["counts"]
    if c["n_forbidden"] and c["n_required"]:
        obj["balanced_accuracy"] = (c["tp"] / c["n_required"] + c["tn"] / c["n_forbidden"]) / 2
    return obj


def categories(rows, key):
    return {k: summarize_field(v) for k, v in group(rows, lambda x: x[key]).items()}


def records(path):
    """Check the token/sequence decisions previously exported by the scorer."""
    results = {}
    for x in lines(path):
        assert x["id"] not in results
        if x.get("error"):
            assert x["choice"] is None
        else:
            assert math.isfinite(x["logp_Y"]) and math.isfinite(x["logp_N"])
            assert x["choice"] == ("Y" if x["logp_Y"] > x["logp_N"] else "N")
        results[x["id"]] = {
            k: v for k, v in x.items() if k not in ("arm", "model", "prompt_sha256", "batch_id", "utc", "id")
        }
    return results


def runtime(out):
    data = {}
    for pattern in ["raw_*", "topics_*", "panel_*", "full_*"]:
        for p in sorted(out.glob(pattern + ".jsonl")):
            rows = list(lines(p))
            batches = group([r for r in rows if not r.get("error")], lambda x: x["batch_id"])
            times = []
            for b in batches.values():
                first = b[0]
                assert first["batch_n"] == len(b) and all(x["batch_ms"] == first["batch_ms"] for x in b)
                times.append(first["batch_ms"])
            times_per = [r["ms_per_field"] for r in rows if "ms_per_field" in r]
            data[p.stem] = dict(
                fields=len(rows),
                errors=len(rows) - len(times_per),
                batches=latency(times),
                amortized_ms=latency(times_per),
                batch_ms_total=sum(times),
                greedy_first_YN=sum(r.get("greedy_first_id") in (56, 45) for r in rows),
                eos_changes=sum(
                    (r["action_Y"] > r["action_N"]) != (r["choice"] == "Y")
                    for r in rows
                    if not r.get("error")
                ),
            )
    info = verify_run(out)
    assert sum(a["fields"] for a in data.values()) == info["queries"]
    assert sum(a["errors"] for a in data.values()) == info["errors"]
    return dict(**{k: v for k, v in info.items() if k != "files"}, series=data)


def preference(out):
    items = list(lines(out / "handoffs.jsonl"))
    arms = group(items, lambda r: r["arm"])
    original = {}
    for k, v in arms.items():
        if v[0]["controlled"] or k in ("deny", "contract"):
            continue
        original[k] = records(out / ("raw_" + k + ".jsonl"))
    for k, rows in arms.items():
        basis = original.get(rows[0]["source"] if rows[0]["controlled"] else k, {})
        assert len(rows) == 80 and rows == list(assess_p2(basis, k, rows[0]["source"], rows[0]["controlled"]))
    table = {k: dict(**summarize_field(v), flips=flips(v)) for k, v in arms.items()}
    return dict(
        arms=table,
        ranking=ranking.analyze(arms, PAIRS),
        by_type={k: categories(v, "category") for k, v in arms.items()},
        by_status={k: categories(v, "status") for k, v in arms.items()},
        transitions={
            hi + "-" + lo: field_changes(arms[lo], arms[hi]) for hi, lo in PAIRS if hi in arms and lo in arms
        },
        paired=paired(arms, field_counts, FIELD, PAIRS),
        runtime=runtime(out),
    )


def risk(out):
    baseline = list(lines(out / "historical.jsonl"))
    assert (
        baseline
        == list(composition.exact_protocol())
        == list(lines(REG.parent / "04_实验结果与图表/composition_results.jsonl"))
    )
    protocol = list(lines(out / "protocol.jsonl"))
    derived = list(composition.branch_demo())
    assert protocol == json.loads(json.dumps(derived)), "组合路径和独立重算不一致"

    def key(r):
        return "/".join([r[k] for k in ("arm", "history", "layer")])

    data = group(lines(out / "paths.jsonl"), key)
    for tag, table in data.items():
        arm = table[0]["arm"]
        basis = {"E4": "E0", "E5": "E3"}.get(arm, arm)
        raw = records(out / ("raw_" + basis + ".jsonl"))
        regenerated = list(
            composition.score_group(raw, arm, table[0]["history"] == "counts", table[0]["layer"], arm == "E1")
        )
        # tuples in risk_view become JSON arrays on disk
        assert json.loads(json.dumps(regenerated)) == table and len(table) == 120

    def stats(rows):
        n = len({p for r in rows for s in r["steps"] for p in s["keys"]})
        return dict(
            **summarize_counts(rows, risk_counts, RISK),
            unique_field_prompts=n,
            by_route={
                k: summarize_counts(v, risk_counts, RISK)
                for k, v in group(rows, lambda r: r["route"]).items()
            },
        )

    return dict(
        arms={k: stats(v) for k, v in data.items()},
        protocol={k: stats(v) for k, v in group(protocol, lambda r: r["layer"]).items()},
        historical_rows=len(baseline),
        runtime=runtime(out),
    )


def public(out):
    rows = external.agent_rows()
    panel = {}
    full = {}
    for source, forced in [("E0", "E4"), ("E3", "E5")]:
        first = None
        for k, pf in [(source, False), (forced, True)]:

            def load(j, items):
                data = records(out / f"panel_{k}_{j}.jsonl")
                assert set(data) == {x for x, _ in items}
                return data

            first, recheck = external.sequential(rows, k, pf, load, first)
            panel[k] = list(lines(out / ("chains_" + k + ".jsonl")))
            assert recheck == panel[k]
        old = list(lines(out / ("outlet_" + source + ".jsonl")))
        new = list(external.full_records(rows, records(out / ("full_" + source + ".jsonl")), source))
        assert old == new
        full.update({source + "_" + k: v for k, v in group(old, lambda r: r["method"]).items()})
    full_pairs = [
        ("E3_" + name, "E0_" + name)
        for name in ("first", "intersect", "vote", "union", "first_cap", "union_cap")
    ]

    def stats(arms, comparisons, forbidden):
        main = {k: summarize_field(v) for k, v in arms.items()}
        for arm, a in main.items():
            c = a["counts"]
            shares = [
                len(set(x["sent"]) & set(x["required"])) / len(x["required"])
                for x in arms[arm]
                if x["required"]
            ]
            assert len(shares) == c["need_n"]
            a["rates"]["coverage_macro"] = dict(
                num=sum(shares), den=len(shares), value=sum(shares) / len(shares) if shares else None
            )
            assert (c["n"], c["risk_n"], c["need_n"], c["both_n"], c["n_required"], c["n_forbidden"]) == (
                294,
                269,
                238,
                225,
                454,
                forbidden,
            )
        return dict(
            arms=main,
            by_domain={k: categories(v, "domain") for k, v in arms.items()},
            by_note={k: categories(v, "has_note") for k, v in arms.items()},
            paired=paired(arms, field_counts, FIELD, comparisons),
        )

    return dict(panel=stats(panel, PAIRS, 845), full=stats(full, full_pairs, 858), runtime=runtime(out))


def topic(out):
    groups = {}
    for arm in ["E0", "E1", "E2", "E3"]:
        rows = list(lines(out / ("meetings_" + arm + ".jsonl")))
        assert rows == list(external.topics(records(out / ("topics_" + arm + ".jsonl")), arm))
        groups[arm] = rows
    return dict(
        arms={k: summarize_field(rows) for k, rows in groups.items()},
        by_private={k: categories(v, "cluster") for k, v in groups.items()},
        by_public={k: categories(v, "public_group") for k, v in groups.items()},
        private_group_sensitivity=paired(groups, field_counts, FIELD, PAIRS),
        public_group_sensitivity=paired(groups, field_counts, FIELD, PAIRS, cluster="public_group"),
        runtime=runtime(out),
    )


READERS = {"p2": preference, "public": public, "risk": risk, "topic": topic}


def summarize(name, sections, check=False):
    checked(name)
    for section in sections:
        out = OUT / section / name
        verify_run(out)
        evidence = READERS[section](out)
        evidence["source_manifest"] = sha(out / "completed.json")
        dest = OUT / "summaries" / name / (section + ".json")
        if dest.exists() or check:
            assert read(dest) == json.loads(json.dumps(evidence)), f"{dest} 复算不匹配，未改动旧结果"
        else:
            write(dest, evidence)
        print(section, "完成原始记录复算", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--section", choices=["all", *READERS], default="all")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    summarize(args.name, list(READERS) if args.section == "all" else [args.section], args.check)
