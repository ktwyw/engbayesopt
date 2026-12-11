"""Thin compatibility wrapper delegating chapter generation to tools/build_notebooks.py.

Canonical sources live in lessons/00_*.py .. lessons/19_*.py and solution_lessons/00_solutions.py .. 19_solutions.py.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--no-run"]
    cmd = [sys.executable, str(ROOT / "tools" / "build_notebooks.py")]
    if "--check" in args:
        cmd.append("--check")
        prefixes = [a for a in args if a != "--check"]
    else:
        prefixes = args
    if prefixes:
        cmd += ["--only", *prefixes]
    subprocess.run(cmd, check=True)
    if "--no-run" not in sys.argv[1:] and "--check" not in args:
        exec_cmd = [sys.executable, str(ROOT / "tools" / "check_notebooks.py"), "--execute"]
        if len(prefixes) == 1:
            exec_cmd += ["--pattern", f"{prefixes[0]}_*.ipynb"]
        subprocess.run(exec_cmd, check=True)


if __name__ == "__main__":
    main()
