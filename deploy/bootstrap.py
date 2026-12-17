"""Prepare or check one PrivFlow 6 copy. Reads a sibling PrivFlow5 installation only as a weight source.
Use --check for offline checks only, --training-only when the five-role business runtime isn't needed.
"""

from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import re
import subprocess
import sys
import venv

DEP = Path(__file__).resolve().parent
ROOT = DEP.parent
WORK = ROOT / "work"
TRAINING = ROOT / "training"
CONFIG = TRAINING / "configs"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TRAINING / "scripts"))


def run(args):
    print("正在执行", " ".join(str(s) for s in args[:5]), flush=True)
    subprocess.run([str(x) for x in args], check=True, cwd=ROOT)


def requirements():
    locked = (CONFIG / "environment.lock").read_text("utf8").strip().splitlines()
    url = (CONFIG / "requirements.in").read_text("utf8").splitlines()[0].strip()
    if not url.startswith("torch @ https://download.pytorch.org/whl/cu124/torch-2.5.1") or not re.search(
        "#sha256=[a-f0-9]{64}$", url
    ):
        raise RuntimeError("CUDA wheel 必须使用带固定 SHA-256 的上游版本")
    if (
        len(locked) < 20
        or locked.count("torch==2.5.1+cu124") != 1
        or not all(re.fullmatch(r"[A-Za-z0-9_.-]+==[a-zA-Z0-9.+-]+", s) for s in locked)
    ):
        raise RuntimeError("环境锁文件不正确")
    return [url if row.startswith("torch==") else row for row in locked]


def missing():
    rows = (CONFIG / "environment.lock").read_text("utf8").strip().splitlines()
    current = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            current[re.sub("[-_.]+", "-", name.lower())] = dist.version
    bad = []
    for row in rows:
        key, version = row.split("==")
        now = current.get(re.sub("[-_.]+", "-", key.lower()))
        if now != version:
            bad.append((key, version, now))
    return bad


def environment(check):
    if not PY.exists():
        if check:
            raise FileNotFoundError("没有可用的项目 .venv，请运行首次准备。")
        if (ROOT / ".venv").exists():
            raise RuntimeError("发现已有但不完整的 .venv。请保留原副本，在新的解压目录中准备。")
        print("正在建立项目独立 Python 环境", flush=True)
        venv.EnvBuilder(with_pip=True, clear=False, symlinks=False).create(PY.parents[1])
    if (ROOT / ".venv").is_symlink() or not (ROOT / ".venv").resolve().is_relative_to(ROOT):
        raise RuntimeError("独立环境不得指向项目外部。")
    if Path(sys.executable).resolve() != PY.resolve():
        return subprocess.call([str(PY), "-Bu", str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT)
    if Path(sys.prefix).resolve() != PY.parents[1].resolve() or sys.prefix == sys.base_prefix:
        raise RuntimeError("只能安装到本项目的独立 Python 环境。")
    bad = missing()
    if bad:
        print("缺少或版本不匹配", bad[:12])
        if check:
            raise RuntimeError("离线核对未通过，未安装任何依赖")
        target = WORK / "requirements-windows-cuda124.txt"
        target.write_text("\n".join(requirements()) + "\n", encoding="utf8")
        run(
            [
                PY,
                "-B",
                "-m",
                "pip",
                "--isolated",
                "install",
                "--no-cache-dir",
                "--no-compile",
                "--disable-pip-version-check",
                "--only-binary=:all:",
                "--timeout",
                "120",
                "--retries",
                "5",
                "-r",
                target,
            ]
        )
    if missing():
        raise RuntimeError("安装版本与环境锁仍有差异")
    run([PY, "-B", "-m", "pip", "--isolated", "check", "--disable-pip-version-check"])
    print("独立环境依赖已逐包核对", flush=True)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="仅核对，不联网、不安装")
    parser.add_argument("--training-only", action="store_true", help="不准备业务端模型或前端")
    parser.add_argument(
        "--local-business", action="store_true", help="单独安装本副本的 GGUF 与运行库，即便相邻目录已有此资源"
    )
    a = parser.parse_args()
    if platform.system() != "Windows" or sys.version_info[:2] != (3, 11) or sys.maxsize < 2**32:
        raise RuntimeError("要求 Windows x64 和 64 位 CPython 3.11，程序不会修改系统 Python")
    (WORK / "tmp").mkdir(exist_ok=True, parents=True)
    os.environ.update(
        TMP=str(WORK / "tmp"),
        TEMP=str(WORK / "tmp"),
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_INPUT="1",
        HF_HOME=str(WORK / "hf"),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
    )
    # Only one process prepares files, release the lock before any subsequent model job.
    if not PY.exists() or Path(sys.executable).resolve() != PY.resolve():
        return environment(a.check)
    from manage import gpu_job

    with gpu_job():
        environment(a.check)
        import fetch_base

        try:
            fetch_base.check()
        except (OSError, RuntimeError):
            if a.check:
                raise
            run([PY, "-Bu", TRAINING / "scripts/fetch_parallel.py", "6"])
            fetch_base.check()
        print("训练底座通过文件核对", fetch_base.REV)
        if not a.training_only:
            import models
            import prepare

            try:
                state = models.inspect_assets()
                if a.local_business and not (
                    state["runtime"].parent == DEP and state["folder"].parent == DEP
                ):
                    raise FileNotFoundError("需要当前副本内的模型和运行库")
            except (OSError, ValueError) as exc:
                if a.check:
                    raise
                print("准备当前副本的业务资源", exc, flush=True)
                prepare.prepare()
                state = models.inspect_assets()
            print("三项 GGUF 已验证", state["folder"], "b13332 已验证", state["runtime"])
            front = SRC / "frontend" / "dist" / "index.html"
            if not front.is_file():
                raise FileNotFoundError("未找到预构建前端，请按部署说明执行 npm ci 和 npm run build")
            adapter = TRAINING / "adapters" / "dpo" / "adapter_model.safetensors"
            summ = TRAINING / "logs" / "dpo" / "summary.json"
            if (
                not summ.is_file()
                or not adapter.is_file()
                or prepare.sha(adapter) != json.loads(summ.read_text("utf8"))["best"]["sha256"]
            ):
                raise RuntimeError("主 DPO 适配器或发布摘要不完整，请从交付包恢复，不会自动重训")
            print("前端入口及已训练的主适配器通过核对")
    print("本机静态核对结束。GPU 前后向另用 训练环境检查 和 训练最小测试。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, KeyError, ImportError, OSError, subprocess.CalledProcessError) as error:
        print("准备失败", type(error).__name__, str(error)[:900])
        sys.exit(2)
