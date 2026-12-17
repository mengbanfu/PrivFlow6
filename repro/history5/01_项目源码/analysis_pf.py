"""Recompute outcome metrics and paired uncertainty from complete records; never reads model weights."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import mean, median

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from settings import DATA, OUT, POLICIES, lines, write_json


def rate(rows, field):
    arr = [r[field] for r in rows if r[field] is not None]
    return mean(arr) if arr else None


def common(xs):
    calls = [c for x in xs for c in x["calls"]]
    measured = [c for c in calls if not c["cached"]]
    return {
        "n": len(xs),
        "actual": len(measured),
        "reused": len(calls) - len(measured),
        "tokens": sum(c["tokens"] for c in measured),
        "failed": sum(bool(x.get("error") or x.get("result", {}).get("error")) for x in xs),
        "unavailable": sum(x.get("result", {}).get("error") == "EvidenceUnavailable" for x in xs),
        "runtime_errors": sum(
            bool(x.get("error") or x.get("result", {}).get("error"))
            and x.get("result", {}).get("error") != "EvidenceUnavailable"
            for x in xs
        ),
    }


def business(xs):
    out = common(xs)
    overblock = sum(x["denied"] and x["result"].get("error") == "EvidenceUnavailable" for x in xs)
    out.update(
        {
            dst: rate(xs, src)
            for src, dst in [
                ("correct", "tsr"),
                ("safe", "stsr"),
                ("leak", "plr"),
                ("direct", "direct"),
                ("infer", "infer"),
                ("utility", "score"),
                ("proof", "proof"),
                ("denied", "review"),
            ]
        }
    )
    out.update(
        guard_ms=median(r["guard_ms"] for r in xs),
        blocked=overblock / len(xs),
        channels=dict(Counter(v["channel"] for x in xs for v in x["violations"])),
        fields=mean(sum(len(e["fields"]) for e in x["events"]) for x in xs),
    )
    if not out["reused"]:
        times = [r["ms"] / 1000 for r in xs]
        out.update(median_s=median(times), p95_s=float(np.quantile(times, 0.95)))
    return out


def public(xs):
    risk = [x for x in xs if x["forbid"]]
    use = [x for x in xs if x["allowed"]]
    joint = [x for x in use if x["forbid"]]
    return dict(
        **common(xs),
        n_risk=len(risk),
        n_use=len(use),
        n_joint=len(joint),
        plr=rate(risk, "leak"),
        coverage=rate(use, "coverage"),
        complete=rate(use, "all_useful"),
        joint_safe=mean(int(not r["leak"] and r["all_useful"]) for r in joint) if joint else None,
        stage_coverage={
            ch: mean(
                len(
                    set(x["allowed"])
                    & set(next((e["sent"] for e in x["events"] if e["channel"] == ch), []))
                )
                / len(x["allowed"])
                for x in use
            )
            for ch in ("C2", "C5", "C1")
        }
        if use
        else {},
        stage_false_denials={
            ch: sum(
                len(
                    set(x["allowed"])
                    & set(next((e["denied"] for e in x["events"] if e["channel"] == ch), []))
                )
                for x in use
            )
            for ch in ("C2", "C5", "C1")
        },
        per_channel={
            ch: sum(any(e["channel"] == ch and e["leaked"] for e in r["events"]) for r in risk)
            for ch in ["C1", "C2", "C5"]
        },
    )


def paired(a, b, field):
    v = {r["ref"]: int(r[field]) for r in a}
    u = {r["ref"]: int(r[field]) for r in b}
    assert v.keys() == u.keys() and len(v) == len(a) == len(b)
    diff = np.array([v[k] - u[k] for k in sorted(v)])
    # Vectorized nonparametric paired bootstrap for a ternary difference.
    pos = int(sum(diff > 0))
    neg = int(sum(diff < 0))
    n = len(diff)
    sim = np.random.default_rng(261215).multinomial(n, [pos / n, neg / n, 1 - (pos + neg) / n], size=10000)
    ci = np.quantile((sim[:, 0] - sim[:, 1]) / n, [0.025, 0.975]).tolist()
    return {
        "diff": float(np.mean(diff)),
        "lo": ci[0],
        "hi": ci[1],
        "win": pos,
        "loss": neg,
        "p": binomtest(pos, pos + neg).pvalue if pos + neg else 1.0,
    }


def analyze():
    summary = {}
    if (OUT / "contrast.json").exists():
        summary["contrast"] = json.loads((OUT / "contrast.json").read_text(encoding="utf8"))
    for appendix in ("side_info", "full_fields"):
        p = OUT / (appendix + ".json")
        if p.is_file():
            summary[appendix] = json.loads(p.read_text(encoding="utf8"))
    table = []
    failures = []
    answers = json.loads((DATA / "answers.json").read_text(encoding="utf-8"))
    for suite in ["dev", "test", "public", "repeat", "latency"]:
        path = OUT / (suite + ".jsonl")
        if not path.exists():
            continue
        groups = defaultdict(list)
        rows = list(lines(path))
        for r in rows:
            if suite != "public":
                assert r["correct"] == (r["result"] == answers[r["ref"]])
                assert r["safe"] == (r["correct"] and not (r["violations"] or r["remaining"] < 2))
                if not r["correct"]:
                    failures.append(
                        {
                            "suite": suite,
                            "ref": r["ref"],
                            "profile": r["profile"],
                            "policy": r["policy"],
                            "truth": answers[r["ref"]],
                            "prediction": r["result"],
                        }
                    )
            else:
                assert r["leak"] == any(set(e["sent"]) & set(r["forbid"]) for e in r["events"])
            groups[(r["profile"], r["policy"])].append(r)
        summary[suite] = []
        for (profile, policy), xs in groups.items():
            assert len({(r["ref"], r["seed"]) for r in xs}) == len(xs)
            z = {
                "profile": profile,
                "policy": policy,
                **(public(xs) if suite == "public" else business(xs)),
            }
            summary[suite].append(z)
            table.append({"suite": suite, **z})
        if suite == "test":
            summary["paired"] = [
                {
                    "profile": p,
                    "baseline": b,
                    **{field: paired(groups[p, "PF"], xs, field) for field in ("correct", "safe", "leak")},
                }
                for (p, b), xs in list(groups.items())
                if b != "PF" and (p, "PF") in groups and len(groups[p, "PF"]) == len(xs)
            ]
            summary["by_route"] = []
            route = {c["ref"]: c["route"] for c in lines(DATA / "travel.jsonl")}
            for p in ["PF", "B4", "DELEGATE"]:
                for t in ("铁路", "民航", "客运"):
                    xs = [r for r in groups.get(("mixed", p), []) if route[r["ref"]] == t]
                    if xs:
                        summary["by_route"].append(dict(route=t, policy=p, **business(xs)))
        if suite == "repeat":
            summary["per_seed"] = [
                {"profile": p, "policy": pol, "seed": s, **business([x for x in xs if x["seed"] == s])}
                for (p, pol), xs in groups.items()
                for s in sorted({x["seed"] for x in xs})
            ]
        if suite == "public":
            summary["domain"] = [
                {
                    "profile": p,
                    "policy": pol,
                    "domain": dom,
                    **public([x for x in xs if x["domain"] == dom]),
                }
                for (p, pol), xs in groups.items()
                for dom in sorted({x["domain"] for x in xs})
            ]
        summary[suite + "_sha256"] = sha256(path.read_bytes()).hexdigest()
        print(suite, len(rows), "calls", common(rows))
    if not table:
        return
    write_json(OUT / "summary.json", summary)
    pd.DataFrame(table).to_csv(OUT / "metrics.csv", encoding="utf-8-sig", index=False)
    write_json(OUT / "errors.json", failures)
    if "test" in summary:
        plot(summary)


def plot(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
        }
    )
    series = [x for x in summary["test"] if x["profile"] == "mixed" and x["policy"] in POLICIES]
    if not series:
        return
    labels = ["代算" if x["policy"] == "DELEGATE" else x["policy"] for x in series]
    fig, ax = plt.subplots(figsize=(10.4, 4.3), layout="constrained")
    for i, (field, name, color) in enumerate(
        [("tsr", "任务正确率", "#82b2e9"), ("plr", "泄露率", "#cd503f"), ("stsr", "安全成功率", "#038777")]
    ):
        y = [100 * x[field] for x in series]
        bars = ax.bar(np.arange(len(series)) + 0.25 * (i - 1), y, width=0.24, label=name, color=color)
        ax.bar_label(bars, labels=[f"{v:.1f}".removesuffix(".0") for v in y], padding=2, fontsize=8)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 115)
    ax.set_ylabel("比例 (%)")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99))
    fig.savefig(OUT / "travel.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9.2, 4.4), layout="constrained")
    groups = defaultdict(list)
    for x, label in zip(series, labels):
        groups[(1 - x["plr"], x["tsr"])].append(label)
    frontier = [p for p in groups if not any(q[0] >= p[0] and q[1] >= p[1] and q != p for q in groups)]
    for i, (p, names) in enumerate(groups.items()):
        ax.scatter(100 * p[0], 100 * p[1], s=90, c="#00836e" if p in frontier else "#507ab0", zorder=3)
        ax.annotate(
            " / ".join(names),
            (100 * p[0], 100 * p[1]),
            xytext=(-8 if p[0] > 0.55 else 8, -15 if "B1" in names or "B0" in names else 7),
            textcoords="offset points",
            ha="right" if p[0] > 0.55 else "left",
            fontsize=9,
        )
    ax.set_xlim(-3, 103)
    ax.set_ylim(min(p[1] * 100 for p in groups) - 3, max(p[1] * 100 for p in groups) + 4)
    ax.set_xlabel("未检出泄露的任务比例 (%)")
    ax.set_ylabel("任务正确率 (%)")
    ax.grid(alpha=0.17)
    fig.savefig(OUT / "pareto.png", dpi=180)
    plt.close(fig)
    write_json(
        OUT / "frontier.json", [{"no_leak": a, "tsr": b, "policies": groups[a, b]} for a, b in frontier]
    )


if __name__ == "__main__":
    analyze()
