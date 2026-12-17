"""Check the installed backend and run a CUDA NF4 gradient round trip. No model updates."""

import sys, json, shutil, subprocess, platform
from importlib import metadata
from freeze import verify, SPEC, sha
from preferences import HOME, ROOT, CFG
from pf6.engine import verify_assets, tokenizer, versions, endings, seed_all
import torch


def main():
    print("工作目录", ROOT, "解释器", sys.executable)
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("请使用项目专用虚拟环境")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    print(json.dumps(versions(), ensure_ascii=False))
    pinned = {}
    for entry in (CFG / "requirements-local.txt").read_text("utf8").splitlines():
        if "==" not in entry:
            continue
        pkg, version = entry.split("==")
        if metadata.version(pkg) != version:
            raise ValueError(f"{pkg} 需要 {version}，当前为 {metadata.version(pkg)}")
        pinned[pkg] = version
    print("已核对的直接依赖", len(pinned))
    print("数据冻结", verify()["frozen_utc"], sha(SPEC))
    print("检查本地模型完整性…", flush=True)
    verify_assets()
    print("token ID", endings(tokenizer()))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要支持 BF16 的 CUDA 设备。离线工作台可单独运行。")
    from bitsandbytes.nn import Linear4bit

    seed_all(261217)
    layer = Linear4bit(
        64, 128, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True
    ).cuda()
    x = torch.randn(2, 64, requires_grad=True, dtype=torch.bfloat16, device="cuda")
    layer(x).float().square().sum().backward()
    if not torch.isfinite(x.grad).all() or x.grad.norm().item() == 0:
        raise RuntimeError("4 位层梯度异常")
    print("NF4 输入梯度范数", x.grad.norm().item())
    free, total = torch.cuda.mem_get_info()
    print(
        "显存剩余 / CUDA 可用总量 MiB",
        round(free / 2**20),
        round(total / 2**20),
        "磁盘剩余 GiB",
        round(shutil.disk_usage(ROOT).free / 2**30, 2),
    )
    print("环境检查通过。没有进行优化器更新。")


if __name__ == "__main__":
    main()
