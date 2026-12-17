"""Shared run isolation for offline experiments. No evaluation procedure writes into a dataset."""

from __future__ import annotations
import hashlib, json, sys, os, platform, re
from datetime import datetime, timezone
from pathlib import Path

THIS = Path(__file__).resolve().parent
TRAIN = THIS.parent
ROOT = TRAIN.parent
SRC = ROOT / "01_项目源码"
OUT = ROOT / "05_实验结果与图表"
P2 = TRAIN / "datasets/P2"
sys.path[:0] = [str(TRAIN / "scripts"), str(SRC)]
from freeze import verify, SPEC, REG as REG, EXTERNAL as EXTERNAL
from settings import compact, lines as lines


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(x):
    return hashlib.sha256(compact(x).encode()).hexdigest()


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_text("utf-8"))


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(p.suffix + ".part")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(temp, p)


def append(p, obj):
    with Path(p).open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def jsonl(p, items):
    with Path(p).open("x", encoding="utf-8", newline="\n") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def checked(x):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,51}", x):
        raise ValueError("实验名必须由英文字母开头")
    return x


def code_snapshot():
    sources = [
        *THIS.glob("*.py"),
        *(SRC / "pf6").glob("*.py"),
        *(SRC / "agents").glob("*.py"),
        *(SRC / "privacy").glob("*.py"),
        *(
            SRC / m
            for m in (
                "business.py",
                "checks.py",
                "field_study.py",
                "public_eval.py",
                "settings.py",
                "models.py",
            )
        ),
    ]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(sources) if p.is_file()}


def folder(section, name, config):
    verify()
    out = OUT / section / checked(name)
    out.mkdir(exist_ok=False, parents=True)
    write(
        out / "config.json",
        dict(
            started=utc(),
            freeze=sha(SPEC),
            code=code_snapshot(),
            platform=platform.platform(),
            python=platform.python_version(),
            **config,
        ),
    )
    return out


def report(out, **kw):
    record = dict(utc=utc(), **kw)
    append(out / "events.jsonl", record)
    print(compact(record), flush=True)


def seal(out, **kw):
    """A completion record covers inputs, raw traces and diagnostics in a single run folder."""
    if (out / "completed.json").exists():
        raise ValueError("实验已经封存")
    files = {f.relative_to(out).as_posix(): sha(f) for f in sorted(out.rglob("*")) if f.is_file()}
    write(out / "completed.json", dict(utc=utc(), files=files, **kw))


def verify_run(out):
    info = read(out / "completed.json")
    failed = [
        name
        for name, expected in info["files"].items()
        if not (out / name).is_file() or sha(out / name) != expected
    ]
    if failed:
        raise ValueError("封存记录不一致 " + str(failed))
    return info


def adapter(name, expected_config=None):
    name = checked(name)
    p = TRAIN / "adapters" / name
    summary = read(TRAIN / "logs" / name / "summary.json")
    if expected_config is not None:
        expected = read(TRAIN / "configs" / (checked(expected_config) + ".json"))
        logs = TRAIN / "logs" / name
        actual = read(logs / "config.json")
        if not (expected == actual == summary["config"] == read(logs / "spec.json")["config"]):
            raise ValueError(f"训练配置与评测要求不一致 {name}，应为 {expected_config}")
        conf = read(p / "adapter_config.json")
        settings = dict(
            base_model_name_or_path=expected["base"],
            revision=expected["revision"],
            r=expected["rank"],
            lora_alpha=expected["alpha"],
            lora_dropout=expected["dropout"],
            task_type="CAUSAL_LM",
            peft_type="LORA",
            inference_mode=True,
            use_rslora=False,
            use_dora=False,
            bias="none",
            rank_pattern={},
            alpha_pattern={},
        )
        if any(conf.get(key) != value for key, value in settings.items()) or set(
            conf.get("target_modules", [])
        ) != set(expected["targets"]):
            raise ValueError("适配器参数与实验配置不符 " + name)
    digest = sha(p / "adapter_model.safetensors")
    if digest != summary["best"]["sha256"] or summary["freeze_sha"] != sha(SPEC):
        raise ValueError("适配器权重与训练记录不符 " + name)
    if not (TRAIN / "logs" / name / "reload.json").exists():
        raise ValueError("缺少独立重加载记录 " + name)
    reload = read(TRAIN / "logs" / name / "reload.json")
    if reload["adapter_sha256"] != digest or reload["mismatch_choices"] or reload["changed_vs_base"] < 1:
        raise ValueError("重载不通过")
    return p
