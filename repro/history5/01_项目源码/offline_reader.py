"""Create a self-contained, read-only local evidence reader. No model or server needed to view it."""

import json
import sys
from collections import defaultdict
from pathlib import Path

from settings import ABLATIONS, DATA, OUT, POLICIES, PROFILES, ROOT, compact, lines


def load(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))


def compactrow(r):
    x = r["result"]
    return [
        x["private"],
        x["issue"],
        x["decision"],
        x["amount"],
        r["remaining"],
        bool(r["violations"]),
        r["correct"],
        r["proof"],
        [c["answer"] for c in r["calls"]],
        [e["after"] for e in r["events"] if e["to"] == "审批"],
    ]


def main(preview=False):
    test = defaultdict(lambda: defaultdict(dict))
    for r in lines(OUT / "test.jsonl"):
        test[r["ref"]][r["profile"]][r["policy"]] = compactrow(r)
    assert len(test) == 320
    claims = {r["ref"]: r for r in lines(DATA / "travel.jsonl") if r["ref"] in test}
    side = defaultdict(lambda: defaultdict(dict))
    for r in lines(OUT / "side_info.jsonl"):
        side[r["prior"]][r["route"]][r["method"]] = [r["classes"], len(r["prior"]) - r["exposed"]]
    public = [] if preview else load(OUT, "summary")["public"]
    fields = [] if preview else load(OUT, "full_fields")["results"]
    trials = load(OUT, "contrast")
    wrong = {
        r["claim"]["ref"]: [r["claim"]["note"], r["gold"]["private"]]
        for r in lines(DATA / "contrast32.jsonl")
    }
    payload = {
        "test": test,
        "claims": claims,
        "gold": load(DATA, "answers"),
        "side": side,
        "methods": POLICIES + ABLATIONS,
        "profiles": list(PROFILES),
        "public": public,
        "fields": fields,
        "risk": {} if preview else load(OUT, "risk_s4"),
        "contrast": trials,
        "semantic": wrong,
    }
    template = Path(__file__).with_name("evidence.html").read_text(encoding="utf-8-sig")
    out = (ROOT / "work" / "preview.html") if preview else ROOT / "离线查看实验.html"
    out.write_text(
        template.replace("/*PAYLOAD*/", compact(payload).replace("<", r"\u003c")), encoding="utf8"
    )
    print(out.name, out.stat().st_size)


if __name__ == "__main__":
    main("--preview" in sys.argv)
