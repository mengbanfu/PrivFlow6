"""Verify the recorded experiments with Python 3.11+. No downloads or model calls."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"Path outside the snapshot: {relative}")
    return path


def restore(directory):
    # Every recorded digest refers to the layout used when the run was made.
    # Only the source files that changed at publication need a second copy.
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf8"))
    for name, expected in manifest["sha256"].items():
        head, rest = name.split("/", 1)
        active = f'{manifest["roots"][head]}/{rest}'
        source = inside(ROOT, manifest["originals"].get(name, active))
        target = inside(directory, name)
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {source.relative_to(ROOT)}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    print(f'Checked {len(manifest["sha256"])} archived files.', flush=True)
    audit = directory / next(key for key, val in manifest["roots"].items() if val == "repro")
    suite = audit / "suite.py"
    suite.write_bytes((HERE / "suite.py").read_bytes())
    return suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["all", "manifest", "inputs", "train", "inference", "board"],
                        default="all", help="Run one group of checks. Every group verifies the archive first.")
    args = parser.parse_args()
    if sys.version_info < (3, 11) or not __debug__:
        parser.error("Use Python 3.11 or newer without -O.")
    subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", "training/scripts/freeze.py", "--verify"],
                   cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix="pf6-") as temp:
        directory = Path(temp).resolve()
        suite = restore(directory)
        if args.scope != "manifest":
            subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", str(suite), "--scope", args.scope],
                           cwd=directory, check=True)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Verification failed: {exc}")
