"""Thin compatibility wrapper delegating chapter generation and execution to tools/build_notebooks.py.

Canonical sources live in lessons/00_*.py .. lessons/19_*.py and solution_lessons/00_solutions.py .. 19_solutions.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefixes", nargs="*", help="Optional two-digit chapter prefixes, e.g. 00 01")
    parser.add_argument("--check", action="store_true", help="Verify notebook sync without modifying files")
    parser.add_argument("--no-run", action="store_true", help="Build .ipynb structure without executing cells")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel worker count when executing notebooks")
    args = parser.parse_args()

    cmd = [sys.executable, str(ROOT / "tools" / "build_notebooks.py")]
    if args.check:
        cmd.append("--check")
    if args.prefixes:
        cmd += ["--only", *args.prefixes]
    subprocess.run(cmd, check=True)

    if not args.no_run and not args.check:
        exec_cmd = [sys.executable, str(ROOT / "tools" / "check_notebooks.py"), "--execute"]
        if args.jobs > 1:
            exec_cmd += ["--jobs", str(args.jobs)]
        if len(args.prefixes) == 1:
            exec_cmd += ["--pattern", f"{args.prefixes[0]}_*.ipynb"]
        subprocess.run(exec_cmd, check=True)


if __name__ == "__main__":
    main()
