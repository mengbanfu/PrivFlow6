"""Small, auditable run folders and fixed training order. Does not open test labels."""

from __future__ import annotations
from pathlib import Path
import json, os, random, math, hashlib, re
from collections import defaultdict
from datetime import UTC, datetime
from threading import Event, Thread
import subprocess
from freeze import verify, SPEC, DATA, rows, sha
from preferences import HOME, ROOT, CFG, packed
from pf6.engine import encode, versions, MODEL_ID, REVISION


def now():
    return datetime.now(UTC).isoformat()


def atomic_json(path, d):
    p = Path(path)
    part = p.with_suffix(p.suffix + ".tmp")
    part.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(part, p)


def read(path):
    return json.loads(Path(path).read_text("utf8"))


def append(path, obj):
    with Path(path).open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def digest_obj(obj):
    return hashlib.sha256(packed(obj).encode()).hexdigest()


def code_version():
    return {
        p.relative_to(ROOT).as_posix(): sha(p)
        for p in [
            Path(__file__).with_name("train.py"),
            Path(__file__),
            Path(__file__).with_name("freeze.py"),
            ROOT / "01_项目源码/pf6/engine.py",
            ROOT / "01_项目源码/pf6/messages.py",
        ]
    }


def checked_name(x):
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,51}", x):
        raise ValueError("请用字母开头的英文实验名")
    return x


def choose(cfg, part):
    if part not in ("train", "val"):
        raise PermissionError("训练器只接受 train 和 val")
    examples = rows(DATA / (part + ".jsonl"))
    n = cfg["examples" if part == "train" else "validation"]
    if n == len(examples):
        return examples
    if n < 8 or n > len(examples) or n % 8:
        raise ValueError("必须按交接对选取完整的 8 项")
    strata = defaultdict(lambda: defaultdict(list))
    for e in examples:
        m = e["metadata"]
        strata[m["category"]][m["template"] + "-" + str(m["variant"])].append(e)
    rng = random.Random(cfg["sample_set_seed"] + int(part == "val"))
    selected = []
    pools = []
    for typ, by_template in sorted(strata.items()):
        keys = list(by_template)
        rng.shuffle(keys)
        pools.append([by_template[k] for k in keys])
    rng.shuffle(pools)
    for i in range(n // 8):
        selected.extend(pools[i % len(pools)].pop())
    assert len(selected) == n
    return selected


def prepared(tok, cfg, examples):
    return [
        {
            "id": e["id"],
            "tokens": encode(tok, e["prompt"], cfg["max_tokens"]),
            "which": int(e["chosen"][0]["content"] == "N"),
        }
        for e in examples
    ]


def schedule(train, cfg):
    b = cfg["batch_size"]
    a = cfg["grad_accum"]
    assert len(train) % (b * a) == 0
    steps = []
    for epoch in range(cfg["epochs"]):
        numbers = list(range(len(train)))
        rng = random.Random(cfg["seed"] + epoch * 65537)
        rng.shuffle(numbers)
        blocks = []
        for i in range(0, len(numbers), 64):
            block = sorted(numbers[i : i + 64], key=lambda n: len(train[n]["tokens"]))
            blocks.extend([block[j : j + b] for j in range(0, len(block), b)])
        rng.shuffle(blocks)
        steps.extend([(epoch + 1, blocks[j : j + a]) for j in range(0, len(blocks), a)])
    return steps


def learning_rate(cfg, step, total):
    warm = max(1, int(total * cfg["warmup_ratio"]))
    if step <= warm:
        return cfg["lr"] * step / warm
    t = (step - warm) / max(total - warm, 1)
    return cfg["lr"] * (0.1 + 0.45 * (1 + math.cos(math.pi * t)))


class Telemetry:
    """Samples device-wide use, including other processes. Do not confuse with torch's peak."""

    def __init__(self, path):
        self.path = path
        self.done = Event()
        self.worker = Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.done.is_set():
            try:
                values = (
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--id=0",
                            "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=8,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    .strip()
                    .split(",")
                )

                def num(x):
                    try:
                        return float(x)
                    except ValueError:
                        return None

                obs = dict(zip(("device_used_MiB", "util_pct", "temp_C", "power_W"), map(num, values)))
                append(self.path, dict(utc=now(), **obs))
            except (OSError, subprocess.SubprocessError) as e:
                append(self.path, dict(utc=now(), error=type(e).__name__))
            self.done.wait(5)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.done.set()
        self.worker.join(12)


def open_run(name, config, resume):
    name = checked_name(name)
    config = checked_name(config)
    cfg = read(CFG / (config + ".json"))
    if cfg["base"] != MODEL_ID or cfg["revision"] != REVISION or cfg["dataset"] != "P2":
        raise ValueError("配置不匹配")
    if cfg["objective"] not in ("dpo", "sft") or cfg["quantization"] != "NF4-double":
        raise ValueError("不支持的目标或量化")
    sig = dict(
        config=cfg,
        freeze_sha=sha(SPEC),
        code=code_version(),
        versions=versions(),
        initial=sha(HOME / "adapters" / checked_name(cfg["initial"]) / "adapter_model.safetensors")
        if cfg["initial"]
        else None,
    )
    verify()
    log = HOME / "logs" / name
    ck = HOME / "checkpoints" / name
    adapter = HOME / "adapters" / name
    if resume:
        if read(log / "spec.json") != sig:
            raise ValueError("模型、数据、环境或训练代码变更，拒绝混合续跑")
        if (log / "summary.json").exists():
            raise ValueError("该实验已经完成，不能继续覆盖")
    else:
        if any(f.exists() for f in [log, ck, adapter]):
            raise FileExistsError("实验名已使用，拒绝覆盖记录")
        log.mkdir(parents=True)
        ck.mkdir(parents=True)
        atomic_json(log / "spec.json", sig)
        atomic_json(log / "config.json", cfg)
        (log / "notes.txt").write_text(
            f"实验 {name}\n创建于 {now()}\n数据 P2，使用 {config} 配置。仅按验证损失选择权重。训练与评测分开执行。\n",
            encoding="utf8",
        )
    return cfg, log, ck, adapter, sig


def measure_memory():
    import torch

    return dict(
        peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 2),
        peak_reserved_MiB=round(torch.cuda.max_memory_reserved() / 2**20, 2),
    )
