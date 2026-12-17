"""Run three separate, local text-only inference endpoints, with bounded context."""

import json
import os
import subprocess
import sys
import time

from agents.local import health
from settings import DEP, PORTS, WORK

sys.path.insert(0, str(DEP))
from prepare import ASSETS, sha


def start():
    runtime = DEP / "runtime"
    manifest = json.loads((DEP / "runtime-manifest.json").read_text(encoding="utf-8"))
    exe = runtime / "llama-server.exe"
    if not exe.is_file():
        raise FileNotFoundError("缺少推理运行时，请先执行首次准备")
    for name, checksum in manifest.items():
        if sha(runtime / name) != checksum:
            raise ValueError("运行时校验失败 " + name)
    if {x.name for x in runtime.glob("*.dll")} - set(manifest):
        raise ValueError("运行时中存在未知动态库")
    processes = []
    try:
        for model, port in PORTS.items():
            if health()[model]:
                continue
            file = DEP / "models" / f"{model}.gguf"
            expected = next(x[2] for x in ASSETS if x[0] == file.name)
            if sha(file) != expected:
                raise ValueError("模型文件校验失败 " + model)
            args = [
                str(exe),
                "-m",
                file.name,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--alias",
                model,
                "-ngl",
                "0" if model == "lfm" else os.environ.get("PF_LAYERS_" + model.upper(), "99"),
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
                "--log-disable",
            ]
            if model == "lfm":
                # Leave GPU memory for the two larger models, even in the normal profile.
                args.extend(["--device", "none", "--threads", "6", "--threads-batch", "6"])
            with open(WORK / (model + ".log"), "ab") as log:
                p = subprocess.Popen(
                    args, cwd=file.parent, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW
                )
            processes.append(p)
            print(model, p.pid, flush=True)
            for _ in range(120):
                if p.poll() is not None:
                    raise RuntimeError(f"{model} exited {p.returncode}")
                if health()[model]:
                    break
                time.sleep(1)
            else:
                raise RuntimeError("模型启动超时 " + model)
        return processes
    except BaseException:
        stop(processes)
        raise


def stop(processes):
    for p in processes:
        if p.poll() is None:
            p.terminate()
        p.wait(timeout=10)


if __name__ == "__main__":
    procs = start()
    try:
        print(health(), flush=True)
        while procs and all(p.poll() is None for p in procs) and not (WORK / "stop.models").exists():
            time.sleep(2)
    finally:
        stop(procs)
        (WORK / "stop.models").unlink(missing_ok=True)
