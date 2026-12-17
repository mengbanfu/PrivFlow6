"""Read-only host commit probe for Windows. No process enumeration or OS setting change."""

import argparse, ctypes as c, datetime as dt, json, re, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class Perf(c.Structure):
    _fields_ = (
        [("cb", c.c_uint)]
        + [
            (f, c.c_size_t)
            for f in "used limit peak total available cache kernel paged nonpaged page".split()
        ]
        + [(f, c.c_uint) for f in "handles processes threads".split()]
    )


def probe():
    rec = Perf()
    if not c.windll.psapi.GetPerformanceInfo(c.byref(rec), c.sizeof(rec)):
        raise c.WinError()
    mib = rec.page / 2**20
    return dict(
        utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        commit_used_MiB=round(rec.used * mib),
        commit_limit_MiB=round(rec.limit * mib),
        free_commit_MiB=round((rec.limit - rec.used) * mib),
        ram_free_MiB=round(rec.available * mib),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag")
    p.add_argument("--minutes", type=int, default=90)
    p.add_argument("--folder", choices=["travel", "regression"], default="regression")
    a = p.parse_args()
    if not a.tag:
        print(probe())
    elif re.fullmatch(r"[a-z0-9_]{1,40}", a.tag) and 0 < a.minutes <= 150:
        end = time.monotonic() + 60 * a.minutes
        complete = ROOT / "05_实验结果与图表" / a.folder / "formal/completed.json"
        with (HERE / (a.tag + ".jsonl")).open("x", encoding="utf8") as out:
            while time.monotonic() < end:
                s = probe()
                out.write(json.dumps(s, separators=(",", ":")) + "\n")
                out.flush()
                if complete.exists():
                    break
                time.sleep(10)
        print(s)
    else:
        p.error("非法记录名或时限")
