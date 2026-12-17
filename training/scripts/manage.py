"""Isolated, local training and independent weight verification. Keep an append-only console transcript."""

import argparse
from datetime import datetime
import json, os, re, sys, subprocess, shutil
from pathlib import Path
from contextlib import contextmanager

HOME = Path(__file__).resolve().parents[1]
ROOT = HOME.parent
LOG = HOME / "logs"
WORK = ROOT / "work"
CHOICES = ["smoke", "dpo", "sft", "dpo640", "dpo2", "dpo3", "sft_dpo"]


def valid_name(name):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,51}", name):
        raise SystemExit("实验名需由英文字母开头，只使用字母、数字、短横线和下划线。")
    return name


def environment():
    work = WORK / "tmp"
    work.mkdir(parents=True, exist_ok=True)
    return dict(
        os.environ,
        TMP=str(work),
        TEMP=str(work),
        HF_HOME=str(WORK / "hf"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_DISABLED="true",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )


@contextmanager
def gpu_job():
    """Prevent concurrent official trainers, evaluators or live servers in this installation."""
    import msvcrt

    WORK.mkdir(exist_ok=True)
    with open(WORK / "compute.lock", "a+b") as fd:
        fd.seek(0)
        try:
            msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            raise SystemExit("本项目已经有训练、评测或在线服务在使用推理资源。请先结束那个进程。") from e
        try:
            yield
        finally:
            fd.seek(0)
            msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)


def invoke(args, log):
    cmd = [sys.executable, "-Bu", *map(str, args)]
    with log.open("a", encoding="utf8", newline="\n") as dest:
        print(datetime.now().astimezone().isoformat(), " ".join(cmd), file=dest, flush=True)
        with subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
        ) as p:
            for line in p.stdout:
                print(line, end="", flush=True)
                dest.write(line)
                dest.flush()
            rc = p.wait()
        print(datetime.now().astimezone().isoformat(), "exit", rc, file=dest)
        if rc:
            raise SystemExit(rc)


def incomplete():
    return sorted(
        [
            p
            for p in LOG.iterdir()
            if p.is_dir() and (p / "spec.json").is_file() and not (p / "summary.json").exists()
        ],
        key=lambda p: (p / "events.jsonl" if (p / "events.jsonl").exists() else p).stat().st_mtime,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "resume", "reload", "smoke", "check"])
    p.add_argument("--name")
    p.add_argument("--config", choices=CHOICES)
    p.add_argument("--stop-after", type=int)
    args = p.parse_args()
    LOG.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.action == "check":
        with gpu_job():
            invoke([HOME / "scripts/environment_check.py"], LOG / f"check_{stamp}.log")
        return
    if args.action == "resume" and not args.name:
        pending = incomplete()
        if not pending:
            raise SystemExit("没有未完成的训练。完成的实验不可续写。")
        args.name = pending[-1].name
    cfg = args.config or ("smoke" if args.action == "smoke" else "dpo")
    name = valid_name(args.name or ("local_" + cfg + "_" + stamp))
    exp = LOG / name
    transcript = LOG / (name + "-console.log")
    if args.action == "resume":
        spec = json.loads((exp / "config.json").read_text("utf8"))
        configs = [
            c for c in CHOICES if spec == json.loads((HOME / "configs" / (c + ".json")).read_text("utf8"))
        ]
        if len(configs) != 1:
            raise ValueError("找不到唯一匹配的原始配置")
        cfg = configs[0]
    if args.action == "smoke" and cfg != "smoke":
        raise SystemExit("最小测试只能使用 smoke.json")
    trainer = [HOME / "scripts/train.py", "--config", cfg, "--name", name]
    validator = [HOME / "scripts/reload_check.py", "--name", name]
    print(f"实验 {name}，记录 {transcript}", flush=True)
    with gpu_job():
        if args.action != "reload":
            if shutil.disk_usage(ROOT).free < 220 * 1024**2:
                raise SystemExit("磁盘不足以保存本次运行。不会删除已有内容。")
            if args.action == "smoke":
                invoke([*trainer, "--stop-after", 1], transcript)
                invoke([*trainer, "--resume"], transcript)
            else:
                if args.action == "resume":
                    trainer.append("--resume")
                if args.stop_after:
                    trainer += ["--stop-after", args.stop_after]
                invoke(trainer, transcript)
                if not (exp / "summary.json").is_file():
                    print("已暂停并保存断点。请运行 python training/scripts/manage.py resume --name " + name)
                    return
        invoke(validator, transcript)


if __name__ == "__main__":
    main()
