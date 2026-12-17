"""Start only this installation's services on loopback. A local one-time stop file closes owned processes."""

from __future__ import annotations
import argparse, contextlib, json, os, secrets, sys, threading, time, webbrowser
import httpx, uvicorn
from models import start, stop, free
from settings import ROOT, WORK
from host_capacity import print_before_load
from pf6.service import load_online, unavailable

sys.path.insert(0, str(ROOT / "training/scripts"))
from manage import gpu_job

PORT = 18963
URL = f"http://127.0.0.1:{PORT}/"


def already(quiet):
    if free(PORT):
        return False
    try:
        state = httpx.get(URL + "api/health", timeout=5, trust_env=False).json()
        if state.get("edition") != "PrivFlow6" or not state.get("sample_data"):
            raise ValueError
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        raise SystemExit("端口 18963 已有其他程序占用。本项目不会替它关闭服务。")
    print("PrivFlow 6 已运行", URL, "当前模式", state.get("profile"), flush=True)
    if not quiet:
        webbrowser.open(URL)
    return True


def serve(args, procs, advisers, status, profile):
    from backend import app as console

    console.configure(profile, procs, advisers, status)
    conf = uvicorn.Config(
        console.app,
        host="127.0.0.1",
        port=PORT,
        access_log=False,
        log_level="warning",
        timeout_keep_alive=5,
        server_header=False,
    )
    server = uvicorn.Server(conf)
    token = secrets.token_hex(12)
    live = WORK / "web-run.json"
    marker = WORK / ("stop-" + token)

    def monitor():
        opened = False
        while not server.should_exit:
            if marker.is_file():
                with console.lock:
                    active = any(not x["done"] for x in console.jobs.values())
                if not active:
                    server.should_exit = True
                    return
            if server.started and not opened:
                print("PrivFlow 6 工作台", URL, "使用 python deploy/stop.py 或 Ctrl+C 退出。", flush=True)
                if not args.quiet:
                    webbrowser.open(URL)
                opened = True
            time.sleep(0.35)

    live.write_text(
        json.dumps(dict(pid=os.getpid(), token=token, profile=profile, port=PORT)), encoding="utf8"
    )
    threading.Thread(target=monitor, daemon=True).start()
    try:
        server.run()
    finally:
        marker.unlink(missing_ok=True)
        if live.is_file() and json.loads(live.read_text("utf8"))["token"] == token:
            live.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low", action="store_true", help="三台业务推理服务使用 CPU，隐私模型仍需 CUDA")
    parser.add_argument("--quiet", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--console", action="store_true", help="仅展示记录，不加载模型")
    parser.add_argument(
        "--managed", action="store_true", help="兼容旧的进程入口，所有实例都可用同一停止程序退出"
    )
    args = parser.parse_args()
    if already(args.quiet):
        return
    profile = "read-only" if args.console else "low" if args.low else "standard"
    if not (ROOT / "src/frontend/dist/index.html").is_file():
        raise SystemExit("前端构建产物缺失，请在 src/frontend 运行 npm ci 和 npm run build，或打开 demo/index.html。")
    with contextlib.nullcontext() if args.console else gpu_job():
        procs = []
        advisers = {}
        status = unavailable("当前以只读工作台模式启动。")
        try:
            if not args.console:
                print_before_load()
                try:
                    print("正在校验 Qwen3-1.7B 及 DPO 权重，并复核验证批次…", flush=True)
                    advisers, status = load_online()
                    print("DPO 适配器通过启动核验", status["sha256"][:16], flush=True)
                except (
                    RuntimeError,
                    MemoryError,
                    ValueError,
                    KeyError,
                    OSError,
                    ImportError,
                    AssertionError,
                    TypeError,
                    IndexError,
                ) as e:
                    status = unavailable(
                        "隐私模型加载失败。请运行训练环境检查并核对适配器。" + type(e).__name__
                    )
                    print("双层实时推理已停用。", status["warning"], str(e)[:240], flush=True)
                try:
                    print("校验三份 GGUF 和 b13332，正在启动业务服务…", flush=True)
                    procs = start(profile)
                except (OSError, RuntimeError, ValueError, MemoryError) as e:
                    status.update(business_error="业务模型启动失败，请核对文件、主机内存和显存，或使用只读工作台。")
                    print(status["business_error"], e, flush=True)
            serve(args, procs, advisers, status, profile)
        finally:
            stop(procs)


if __name__ == "__main__":
    main()
