import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    prose = runpy.run_path(str(ROOT / ".ecosystem/scripts/ci_policy.py"))["prose"]
    paths = subprocess.check_output(["git", "ls-files", "-z"]).split(b"\0")
    inputs = [
        os.fsdecode(path)
        for path in paths
        if prose(path) and Path(os.fsdecode(path)).is_file()
    ]
    if not inputs:
        raise SystemExit("No tracked prose inputs were found")
    return subprocess.call(
        [
            "lychee",
            "--config",
            str(ROOT / ".github/lychee.toml"),
            "--no-progress",
            "--include-fragments",
            "--max-concurrency",
            "4",
            "--timeout",
            "20",
            "--max-retries",
            "2",
            *sys.argv[1:],
            *inputs,
        ]
    )


if __name__ == "__main__":
    sys.exit(main())
