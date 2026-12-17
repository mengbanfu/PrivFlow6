"""Read-only Windows headroom check. Advisory only. Never enumerates applications."""

from __future__ import annotations

import ctypes
import sys


class _PerformanceInfo(ctypes.Structure):
    _fields_ = (
        [("cb", ctypes.c_uint32)]
        + [
            (k, ctypes.c_size_t)
            for k in "used limit peak total available cache kernel paged nonpaged page".split()
        ]
        + [(k, ctypes.c_uint32) for k in "handles processes threads".split()]
    )


def read_headroom() -> tuple[int, int] | None:
    """Return available system commit and available RAM in MiB, or None."""
    if sys.platform != "win32":
        return None
    try:
        perf = _PerformanceInfo()
        if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(perf), ctypes.sizeof(perf)):
            return None
        if not perf.page or perf.limit < perf.used or perf.available > perf.total:
            return None
        mib = perf.page / (1024 * 1024)
        return int((perf.limit - perf.used) * mib), int(perf.available * mib)
    except (AttributeError, OSError):
        return None


def advisory(headroom: tuple[int, int] | None, *, loading: bool = False) -> str:
    if headroom is None:
        return ""
    commit, free = headroom
    # Conservative alerts for this host, never an access gate or an estimate of GPU usage.
    if commit < (12288 if loading else 2048):
        return "Windows 可用提交额度偏低。建议先保存其他工作，减少并行大任务，或使用只读工作台。"
    if free < (8192 if loading else 2048):
        return "可用物理内存偏低。低显存模式仍使用主机内存，建议减少并行任务或查看离线回放。"
    return ""


def print_before_load():
    headroom = read_headroom()
    if headroom is not None:
        print(f"主机可用提交额度 {headroom[0]} MiB，可用物理内存 {headroom[1]} MiB。", flush=True)
        message = advisory(headroom, loading=True)
        if message:
            print("资源提示", message, flush=True)
