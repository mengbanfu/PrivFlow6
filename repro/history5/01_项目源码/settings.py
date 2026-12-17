import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "03_数据集与评测"
OUT = ROOT / "04_实验结果与图表"
DEP = ROOT / "08_现场演示与部署"
WORK = ROOT / "work"
WORK.mkdir(exist_ok=True)
POLICIES = ["B0", "B1", "B2", "B3", "B4", "B5", "PF", "DELEGATE"]
ABLATIONS = ["NO_MIN", "NO_HIST", "NO_JOIN", "NO_SCOPE", "NO_PROOF"]
PROFILES = {"mixed": ["qwen", "mini", "qwen"], "qwen": ["qwen"] * 3, "mini": ["mini"] * 3}
# The archived three-role protocols iterate PROFILES. Keep their denominators frozen.
TEAM_PROFILES = {
    "five": ["qwen", "mini", "mini", "qwen", "lfm"],
    "five_dual": ["qwen", "mini", "mini", "qwen", "qwen"],
}
ALL_PROFILES = {**PROFILES, **TEAM_PROFILES}
PORTS = {"qwen": 18874, "mini": 18875, "lfm": 18876}


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def lines(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
