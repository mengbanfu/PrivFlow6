"""Three distinct local GGUF inference servers. No reuse of opaque listeners or system-wide kills."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from agents.local import health
from settings import DEP, PORTS, ROOT, WORK

sys.path.insert(0, str(DEP))
from prepare import ASSETS, sha

# Settings control only the llama.cpp business models. The privacy adviser still runs on the GPU.
LAYERS = {"standard": {"qwen": 14, "mini": 8, "lfm": 0}, "low": {"qwen": 0, "mini": 0, "lfm": 0}}


def locations():
    previous = ROOT.parent / "PrivFlow5" / "08_现场演示与部署"
    # Always prefer a complete local installation. A damaged local resource must fail loudly.
    runtime = (DEP if (DEP / "runtime").is_dir() else previous) / "runtime"
    models = (DEP if (DEP / "models").is_dir() else previous) / "models"
    return runtime, models


def inspect_assets():
    runtime, models = locations()
    manifest = json.loads((DEP / "runtime-manifest.json").read_text(encoding="utf-8"))
    if not (runtime / "llama-server.exe").is_file():
        raise FileNotFoundError("缺少 b13332 运行时，请运行首次准备或使用离线回放")
    for name, checksum in manifest.items():
        if Path(name).name != name or sha(runtime / name) != checksum:
            raise ValueError("运行时校验失败 " + name)
    if {x.name for x in runtime.glob("*.dll")} - set(manifest):
        raise ValueError("运行时中存在未知动态库")
    assets = {}
    for model in PORTS:
        file = models / (model + ".gguf")
        expected = next(x[2] for x in ASSETS if x[0] == file.name)
        if not file.is_file() or sha(file) != expected:
            raise ValueError("缺少模型或哈希不符 " + model + "，请检查本地 GGUF")
        assets[model] = expected
    return dict(runtime=runtime, folder=models, sha256=assets)


def free(port):
    with socket.socket() as s:
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def start(profile="standard"):
    layers = LAYERS[profile]
    for port in PORTS.values():
        if not free(port):
            raise RuntimeError(f"本机端口 {port} 已占用。请先关闭本项目其他运行实例")
    info = inspect_assets()
    exe = info["runtime"] / "llama-server.exe"
    processes = []
    try:
        for model, port in PORTS.items():
            file = info["folder"] / (model + ".gguf")
            args = [
                str(exe),
                "-m",
                str(file),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--alias",
                model,
                "-ngl",
                str(layers[model]),
                "-c",
                "2048",
                "-np",
                "1",
                "-b",
                "256",
                "-ub",
                "128",
                "--no-webui",
                "--offline",
                "--threads",
                "6",
                "--threads-batch",
                "8",
            ]
            if not layers[model]:
                args.extend(["--device", "none"])
            env = dict(os.environ, HF_HUB_OFFLINE="1", LLAMA_CACHE=str(WORK / "llama-cache"))
            with open(WORK / (model + ".log"), "ab") as log:
                p = subprocess.Popen(
                    args,
                    cwd=WORK,
                    stdout=log,
                    stderr=log,
                    env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            processes.append(p)
            print("业务模型", model, p.pid, profile, flush=True)
            for _ in range(160):
                if p.poll() is not None:
                    raise RuntimeError(f"{model} 退出 {p.returncode}，详见 work/{model}.log")
                if health()[model]:
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("模型启动超时 " + model)
        return processes
    except BaseException:
        stop(processes)
        raise


def stop(processes):
    for p in reversed(processes):
        if p.poll() is None:
            p.terminate()
    for p in processes:
        try:
            p.wait(timeout=12)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)


if __name__ == "__main__":
    procs = start("low" if "--low" in sys.argv else "standard")
    try:
        print(health(), flush=True)
        while all(p.poll() is None for p in procs) and not (WORK / "stop.models").exists():
            time.sleep(2)
    finally:
        stop(procs)
        (WORK / "stop.models").unlink(missing_ok=True)
