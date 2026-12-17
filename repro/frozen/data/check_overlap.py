"""Reproducible lexical-overlap diagnostics. No model, embedding service, or answer-based tuning."""

from __future__ import annotations
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import re
import json
import unicodedata
import statistics
import hashlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P2 = ROOT / "04_模型训练/datasets/P2"
HISTORY = ROOT / "11_复现实验与质量核验/history5/03_数据集与评测"


def lines(p):
    for s in p.read_text("utf8").splitlines():
        if s.strip():
            yield json.loads(s)


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def shingles(s, n=2):
    clean = norm(s)
    return {clean[k : k + n] for k in range(len(clean) - n + 1)}


def nearest(base, targets):
    index = defaultdict(set)
    a = {}
    for name, text in base.items():
        a[name] = shingles(text)
        assert a[name]
        for key in a[name]:
            index[key].add(name)
    out = []
    for name, text in targets.items():
        b = shingles(text)
        assert b
        possible = set().union(*(index[k] for k in b))
        if not possible:
            out.append((0.0, name, None))
            continue
        best = max((len(a[k] & b) / len(a[k] | b), k) for k in possible)
        out.append((best[0], name, best[1]))
    out.sort(key=lambda row: (row[0], row[1]), reverse=True)
    values = [x[0] for x in out]
    return dict(
        n=len(targets),
        basis=len(base),
        median=round(statistics.median(values), 5),
        p95=round(sorted(values)[(95 * len(values) - 1) // 100], 5),
        maximum=round(max(values), 5),
        at_least_half=sum(x >= 0.5 for x in values),
        top=[dict(score=round(score, 5), target=k, source=r) for score, k, r in out[:5]],
    )


def summarize():
    data = {f: list(lines(P2 / (f + ".jsonl"))) for f in ["train", "val", "test"]}
    infos = {}
    sizes = {}
    identifiers = {}
    for s, rows in data.items():
        m = [r["metadata"] for r in rows]
        core = {
            x["scenario"]: " ".join([x["sender"], x["receiver"], x["purpose"], *sorted(x["candidates"])])
            for x in m
        }
        body = {x["scenario"]: x["body"] for x in m}
        infos[s] = {"core": core, "body": body}
        identifiers[s] = dict(
            field={x["field"] for x in m},
            field_sets={tuple(sorted(x["candidates"])) for x in m},
            purpose={norm(x["purpose"]) for x in m},
            receiver_goal={(norm(x["receiver"]), norm(x["purpose"])) for x in m},
            core={norm(x) for x in core.values()},
            body={norm(x) for x in body.values()},
            question={norm(x["prompt"][1]["content"]) for x in rows},
        )
        sizes[s] = {k: len(v) for k, v in identifiers[s].items()}
    overlap = {}
    for left, right in combinations(data, 2):
        values = {k: len(v & identifiers[right][k]) for k, v in identifiers[left].items()}
        assert values["question"] == values["core"] == values["body"] == 0
        overlap[left + "_" + right] = dict(
            exact=values,
            nearest={kind: nearest(infos[left][kind], infos[right][kind]) for kind in ("body", "core")},
        )
    old = list(lines(HISTORY / "five_cases.jsonl"))
    fresh = list(lines(P2 / "travel_inputs.jsonl"))

    def fragments(items, topic):
        key = ("claim", "note") if topic == "note" else ("archive", "request")
        return {x["claim"]["ref"]: x[key[0]][key[1]] for x in items}

    old_texts = {k: fragments(old, k) for k in ("note", "request")}
    agent = {x["scenario_id"]: x["objective"]["user_request"] for x in lines(HISTORY / "agentleak.jsonl")}
    conf = {x["id"]: x["text"] for x in lines(HERE / "公开集核查/test.jsonl")}

    def pairs(a, b):
        return dict(
            exact_normalized=len(set(map(norm, a.values())) & set(map(norm, b.values()))),
            nearest=nearest(a, b),
        )

    old_vs_new = {k: pairs(old_texts[k], fragments(fresh, k)) for k in old_texts}
    old_vs_train = {
        k: pairs(table, infos["train"]["body"])
        for k, table in {**old_texts, "agentleak": agent, "confaide": conf}.items()
    }
    assert all(x["exact_normalized"] == 0 for x in old_vs_train.values())

    # Structural operations and task-level selection logic are assessed separately from lexical overlap.
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    return dict(
        version="P2",
        freeze_sha256=digest(P2 / "freeze.json"),
        sizes=sizes,
        partitions=overlap,
        legacy_to_train=old_vs_train,
        legacy_to_new_travel=old_vs_new,
        method="NFKC, Unicode casefold, alphanumeric only, bigram set Jaccard, max over basis then summarize. Core excludes shared framing, instructions and status, and sorts candidates. IDs retained instead of source text.",
        limit="Lexical diagnostic only. No semantic independence claim. Inputs from the same authoring process may share concepts, instructions and role structures.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    path = HERE / "文本重叠核验.json"
    result = summarize()
    if args.record and not path.exists():
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    if not path.exists() or result != json.loads(path.read_text("utf8")):
        raise ValueError("输入或审计结果已经变化，请单独检查。")
    print("P2 规范化查重与词面相似度复算通过。")
    for k, v in result["partitions"].items():
        print(k, v["exact"], {name: (data["median"], data["maximum"]) for name, data in v["nearest"].items()})
    for task in ("legacy_to_train", "legacy_to_new_travel"):
        print(task, {k: (v["exact_normalized"], v["nearest"]["maximum"]) for k, v in result[task].items()})
