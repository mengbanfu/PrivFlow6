"""One-time verified fetch. Never loads unverified executables or weights."""

import hashlib
import json
import os
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = [
    (
        "qwen.gguf",
        "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
    ),
    (
        "mini.gguf",
        "https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/7564922f37fa5bbb62b87f09a55c12f1f91d7a6a/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        "fd46fc371ff0509bfa8657ac956b7de8534d7d9baaa4947975c0648c3aa397f4",
    ),
    (
        "lfm.gguf",
        "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/8ed288026e23958ad9dfa92d53ed773a8eee7125/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
        "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5",
    ),
    (
        "cuda.zip",
        "https://github.com/ggml-org/llama.cpp/releases/download/b13332/cudart-llama-bin-win-cuda-12.4-x64.zip",
        "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    ),
    (
        "llama.zip",
        "https://github.com/ggml-org/llama.cpp/releases/download/b13332/llama-b13332-bin-win-cuda-12.4-x64.zip",
        "46c25a115355d53a2bded66dda9142768c35a72ffd44bea9d0af04fceb98f3c4",
    ),
]


def sha(f):
    with open(f, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(item):
    name, url, digest = item
    target = HERE / "models" / name
    target.parent.mkdir(exist_ok=True)
    if target.exists() and sha(target) == digest:
        return target
    if target.exists():
        raise ValueError("现有文件哈希不符，拒绝覆盖 " + name)
    part = target.with_suffix(target.suffix + ".part")
    for i in range(5):
        print("fetch", name, i, flush=True)
        r = subprocess.run(
            [
                "curl.exe",
                "-fsSL",
                "--proto",
                "=https",
                "--connect-timeout",
                "15",
                "--speed-time",
                "50",
                "--speed-limit",
                "4096",
                "-C",
                "-",
                "-o",
                str(part),
                url,
            ],
            check=False,
        )
        if part.exists() and sha(part) == digest:
            os.replace(part, target)
            print("verified", name, flush=True)
            return target
        if part.exists() and r.returncode in (0, 33, 36, 416):
            part.rename(part.with_suffix(".invalid" + str(time.time_ns())))
        time.sleep(3 + i)
    raise RuntimeError("Failed to download or verify " + name)


def valid_runtime():
    folder = HERE / "runtime"
    expected = json.loads((HERE / "runtime-manifest.json").read_text("utf8"))
    if {p.name for p in folder.glob("*.dll")} - set(expected):
        raise ValueError("runtime 中存在未登记的动态库，请使用新的项目副本")
    return all(
        (folder / name).is_file() and sha(folder / name) == digest
        for name, digest in expected.items()
    )


def prepare():
    required = list(ASSETS[:3])
    if not valid_runtime():
        required.extend(ASSETS[3:])
    with ThreadPoolExecutor(4) as pool:
        files = list(pool.map(fetch, required))
    if not valid_runtime():
        # Install just the 34 listed runtime files. Validate bytes before activation.
        manifest = json.loads((HERE / "runtime-manifest.json").read_text("utf8"))
        target = HERE / "runtime"
        target.mkdir(exist_ok=True)
        for f in (item for item in files if item.suffix == ".zip"):
            with zipfile.ZipFile(f) as z:
                for item in z.infolist():
                    name = Path(item.filename).name
                    if item.is_dir() or name not in manifest:
                        continue
                    path = target / name
                    if path.exists():
                        if sha(path) != manifest[name]:
                            raise ValueError("现有运行库文件校验失败，拒绝覆盖 " + name)
                        continue
                    part = path.with_suffix(path.suffix + ".tmp")
                    with z.open(item) as src, part.open("wb") as out:
                        import shutil
                        shutil.copyfileobj(src, out, 1024**2)
                    if sha(part) != manifest[name]:
                        raise ValueError("新运行库散列不匹配 " + name)
                    part.rename(path)
        if not valid_runtime():
            raise RuntimeError("推理运行库校验失败")
    print("GGUF 和 b13332 已校验")


if __name__ == "__main__":
    prepare()
