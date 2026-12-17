import socket
import sys
import threading
import webbrowser

import httpx
import uvicorn

from models import start, stop
from settings import WORK


def main():
    # Do not interfere with an existing instance.
    url = "http://127.0.0.1:18873/"
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", 18873)) == 0:
            try:
                status = httpx.get(url + "api/health", timeout=5, trust_env=False).json()
                if status.get("sample_data") is not True or set(status["models"]) != {
                    "mini",
                    "qwen",
                    "lfm",
                }:
                    raise ValueError("service")
            except (ValueError, TypeError, KeyError, AttributeError, httpx.HTTPError):
                print("端口 18873 被其他服务占用，请先查看端口占用情况。")
                raise SystemExit(2)
            print("工作台已在运行 " + url)
            if "--quiet" not in sys.argv:
                webbrowser.open(url)
            return
    procs = []
    try:
        if "--console" not in sys.argv:
            print("正在校验并启动三个本地模型…", flush=True)
            try:
                procs = start()
            except (OSError, ValueError, RuntimeError, TimeoutError) as e:
                print("模型启动未成功，仍可浏览已保存的实验和回放。", e)
        if "--quiet" not in sys.argv:
            threading.Timer(2, lambda: webbrowser.open(url)).start()
        print("工作台 " + url + "  按 Ctrl+C 安全关闭。", flush=True)
        conf = uvicorn.Config(
            "backend.app:app", host="127.0.0.1", port=18873, access_log=False, log_level="warning"
        )
        server = uvicorn.Server(conf)
        if "--managed" in sys.argv:
            # Controlled shutdown for the end-to-end preflight run.
            marker = WORK / "stop.web"
            marker.unlink(missing_ok=True)

            def watch():
                import time

                while not server.should_exit:
                    if marker.exists():
                        marker.unlink(missing_ok=True)
                        server.should_exit = True
                        return
                    time.sleep(0.4)

            threading.Thread(target=watch, daemon=True).start()
        server.run()
    finally:
        stop(procs)


if __name__ == "__main__":
    main()
