"""Batch runner for the registered protocol, with sampled device telemetry."""

import subprocess
import sys
import threading
from datetime import UTC, datetime

from settings import OUT, WORK


def monitor(event):
    with (OUT / "gpu.csv").open("a", encoding="utf8", buffering=1) as f:
        if not f.tell():
            f.write("utc,used_MiB,util_percent,temp_C,power_W\n")
        while not event.is_set():
            try:
                vals = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=10,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                f.write(datetime.now(UTC).isoformat() + "," + vals.strip() + "\n")
            except (OSError, subprocess.SubprocessError):
                pass
            event.wait(5)


if __name__ == "__main__":
    end = threading.Event()
    sampler = threading.Thread(target=monitor, args=(end,), daemon=True)
    sampler.start()
    try:
        for suite in sys.argv[1:] or ["latency", "test", "public", "repeat"]:
            if suite not in ("latency", "test", "public", "repeat", "dev"):
                raise ValueError("suite")
            print(suite, datetime.now(UTC).isoformat(), flush=True)
            with (WORK / (suite + ".log")).open("a", encoding="utf-8") as f:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(__import__("pathlib").Path(__file__).with_name("experiment.py")),
                        suite,
                    ],
                    check=True,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
        subprocess.run(
            [sys.executable, str(__import__("pathlib").Path(__file__).with_name("analysis_pf.py"))],
            check=True,
        )
    finally:
        end.set()
        sampler.join(timeout=10)
