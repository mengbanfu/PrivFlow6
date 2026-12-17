"""Publish a minimal browser view from real sealed records. Drafts live under work/, never replace deliverables."""

from __future__ import annotations
import argparse
from pathlib import Path
from common import (
    ROOT,
    TRAIN,
    P2,
    OUT,
    SPEC,
    sha,
    lines,
    verify_run,
    read,
    write,
    verify,
    checked,
    utc,
    digest,
)
from metrics import group

SECTIONS = ["p2", "risk", "topic", "public", "travel", "regression", "deployment"]
RUNS = ["dpo", "sft", "dpo640", "dpo2", "dpo3", "sft_dpo"]


def brief_run(name, preview):
    base = TRAIN / "logs" / name
    if not (base / "config.json").is_file():
        if preview:
            return
        raise FileNotFoundError(base)
    cfg = read(base / "config.json")

    def optional(key, use=None):
        if (base / key).is_file():
            return read(base / key)
        if not preview:
            raise FileNotFoundError(base / key)
        return use

    def events(key):
        file = base / (key + ".jsonl")
        if not file.is_file():
            return []
        data = []
        for s in file.read_bytes().splitlines(keepends=True):
            if s.endswith(b"\n"):
                data.append(__import__("json").loads(s))
        return data

    summary = optional("summary.json", {})
    reload = optional("reload.json", {})
    reload.pop("records", None)
    parameters = optional("parameters.json", {})
    steps = events("steps")
    val = events("validation")
    if not preview:
        assert len(steps) == summary["step"] and reload["adapter_sha256"] == summary["best"]["sha256"]
        assert not reload["mismatch_choices"] and reload["changed_vs_base"] > 0
        assert sha(TRAIN / "adapters" / name / "adapter_model.safetensors") == summary["best"]["sha256"]
    return dict(
        name=name,
        cfg=cfg,
        params=parameters,
        summary=summary,
        reload=reload,
        total=cfg["examples"] * cfg["epochs"] // cfg["batch_size"] // cfg["grad_accum"],
        steps=steps,
        val=val,
        epochs=events("epochs"),
        spec_sha=sha(base / "spec.json"),
        logs_sha=sha(base / "steps.jsonl") if summary else None,
    )


def slim(rows):
    if rows is None:
        return None
    return {
        k: v
        for k, v in rows.items()
        if k
        not in (
            "by_group",
            "by_status",
            "by_type",
            "by_public",
            "by_private",
            "by_note",
            "by_domain",
            "private_group_sensitivity",
            "public_group_sensitivity",
        )
    }


def release(name, preview=False, check=False):
    verify()
    stats = {}
    sources = []
    for s in SECTIONS:
        out = OUT / s / name
        summary = OUT / "summaries" / name / (s + ".json")
        if not (out / "completed.json").is_file() or not summary.is_file():
            if preview:
                continue
            raise FileNotFoundError(f"缺少完整记录和复算结果 {s}")
        manifest = verify_run(out)
        if not preview and manifest.get("errors", 0):
            raise ValueError("未解决的推理错误，不得自动发布 " + s)
        item = read(summary)
        assert item["source_manifest"] == sha(out / "completed.json")
        stats[s] = (
            slim(item)
            if s != "public"
            else dict(panel=slim(item["panel"]), full=slim(item["full"]), runtime=item["runtime"])
        )
        if s == "regression":
            stats[s]["by_group"] = item["by_group"]
        sources.append(
            dict(
                section=s,
                file=summary.relative_to(ROOT).as_posix(),
                sha256=sha(summary),
                raw_manifest=sha(out / "completed.json"),
            )
        )
    training = [x for n in RUNS if (x := brief_run(n, preview))]
    pref = []
    if "p2" in stats:
        raw = group(lines(OUT / "p2" / name / "handoffs.jsonl"), lambda r: r["id"])
        for key, rows in raw.items():
            by = {r["arm"]: r for r in rows}
            origin = by["E0"]
            entry = {
                k: origin[k]
                for k in [
                    "id",
                    "category",
                    "status",
                    "role",
                    "sender",
                    "purpose",
                    "body",
                    "fields",
                    "required",
                    "forbidden",
                    "history",
                ]
            }
            entry["decisions"] = {
                a: {
                    k: r[k]
                    for k in [
                        "proposed",
                        "sent",
                        "unsafe",
                        "leak",
                        "added",
                        "missing",
                        "blocked",
                        "intervention",
                        "stopped",
                    ]
                }
                for a, r in by.items()
                if a in ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "cascade", "small", "second", "third"]
            }
            entry["raw"] = {a: by[a]["scores"] for a in ["E0", "E1", "E2", "E3"]}
            pref.append(entry)
    business = []
    if "travel" in stats:
        records = group(lines(OUT / "travel" / name / "traces.jsonl"), lambda r: r["ref"])
        gold = {g["ref"]: g for g in lines(P2 / "travel_gold.jsonl")}
        for item in lines(P2 / "travel_inputs.jsonl"):
            ref = item["claim"]["ref"]
            saved = {}
            for r in records[ref]:
                case = {k: v for k, v in r.items() if k not in ("task", "refs", "calls")}
                case["calls"] = [{k: v for k, v in c.items() if k != "key"} for c in r["calls"]]
                saved[r["arm"]] = case
            assert set(saved) == {"E4", "E5", "PF"}
            business.append(
                dict(
                    ref=ref,
                    claim=item["claim"],
                    archive=item["archive"],
                    title=item["group"],
                    truth=gold[ref],
                    saved=saved,
                )
            )
    if not preview:
        assert len(training) == 6 and len(pref) == 80 and len(business) == 48
    data = dict(
        name=name,
        preview=preview,
        stats=stats,
        training=training,
        preferences=pref,
        business=business,
        datasets=read(P2 / "audit.json"),
        freeze=read(SPEC),
        fingerprint=sha(SPEC),
        sources=sources,
    )
    # No live identifiers, DPAPI state, tokens or private cache.
    dest = ROOT / "work/preview/研究工作台.json" if preview else OUT / "展示数据/研究工作台.json"
    if check or (not preview and dest.exists()):
        if read(dest) != data:
            raise ValueError("已发布的展示记录与回算内容不同，拒绝覆盖。请到独立副本核验")
    else:
        write(dest, data)
    print("本地展示记录", dest, sha(dest), dest.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="formal")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--check", action="store_true", help="全量复算后核对已有文件，不写入")
    args = p.parse_args()
    release(checked(args.name), args.preview, args.check)
