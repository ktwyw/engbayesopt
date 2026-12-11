"""Validate and optionally execute all 40 lesson and solution notebooks in fresh kernels."""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]

BAD_MATH_PATTERNS = [
    (re.compile(r"\(\$"), "adjacent opening paren before inline math '($'"),
    (re.compile(r"\$\)"), "adjacent closing paren after inline math '$)'"),
    (re.compile(r"\w-\$|\S\$-[A-Za-z0-9]"), "hyphen touching inline math delimiter (e.g. 'word-$x$' or '$x$-word')"),
    (re.compile(r"\^\*"), "unbraced superscript asterisk '^*' (use '^{\\ast}')"),
    (re.compile(r"\$[–—]|[–—]\$"), "en/em-dash touching math delimiter"),
    (re.compile(r"\\,|\\;|\\!"), "LaTeX thin/negative space '\\,', '\\;', or '\\!'"),
]


def strip_code_fences_and_spans(md: str) -> str:
    text = re.sub(r"```.*?```", "", md, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", "", text)
    return text


def check_markdown_hygiene(md: str, label: str) -> None:
    cleaned = strip_code_fences_and_spans(md)
    for regex, description in BAD_MATH_PATTERNS:
        match = regex.search(cleaned)
        if match:
            raise AssertionError(f"MathJax hygiene violation in {label}: {description} near {match.group(0)!r}")
    for line in cleaned.splitlines():
        if line.lstrip().startswith("|"):
            for match in re.finditer(r"\$[^$]+\$", line):
                if "|" in match.group(0):
                    raise AssertionError(f"GFM table pipe inside inline math in {label}: {match.group(0)!r}")
    prose_no_math = re.sub(r"\$\$.*?\$\$", "", cleaned, flags=re.DOTALL)
    prose_no_math = re.sub(r"\$[^$]*\$", "", prose_no_math)
    prose_no_links = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", prose_no_math)
    if "!" in prose_no_links:
        raise AssertionError(f"Exclamation mark in prose of {label}")


def discover_notebooks(pattern: str) -> list[Path]:
    paths = sorted((ROOT / "notebooks").rglob(pattern)) + sorted((ROOT / "solutions").rglob(pattern))
    return [p for p in paths if ".ipynb_checkpoints" not in p.parts]


def check_one(path: Path, execute: bool) -> str:
    start = time.perf_counter()
    rel = path.relative_to(ROOT).as_posix()
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for idx, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"{rel}#cell-{idx}")
        elif cell.cell_type == "markdown":
            check_markdown_hygiene(cell.source, f"{rel}#cell-{idx}")

    if execute:
        subprocess.run(
            [sys.executable, str(ROOT / "tools" / "execute_inprocess.py"), str(path)],
            check=True,
            timeout=360,
        )
        notebook = nbformat.read(path, as_version=4)

    code_cells = [c for c in notebook.cells if c.cell_type == "code"]
    figures = 0
    for idx, cell in enumerate(code_cells):
        if cell.get("execution_count") is None:
            raise AssertionError(f"Unexecuted code cell in {rel} (code cell {idx})")
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                raise AssertionError(f"Error output in {rel} (code cell {idx})")
            if "image/png" in out.get("data", {}):
                figures += 1
    if figures < 1:
        raise AssertionError(f"Expected at least 1 embedded PNG figure in {rel}")
    elapsed = time.perf_counter() - start
    return f"PASS {rel}: {len(code_cells)} code cells, {figures} figures ({elapsed:.2f}s)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pattern", default="[0-9][0-9]_*.ipynb")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel worker processes for --execute")
    args = parser.parse_args()

    os.environ["MPLBACKEND"] = "Agg"
    notebooks = discover_notebooks(args.pattern)
    if not notebooks:
        raise SystemExit(f"No notebooks matched pattern {args.pattern!r}")

    if args.jobs > 1 and args.execute:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(check_one, p, True) for p in notebooks]
            for fut in futures:
                print(fut.result(), flush=True)
    else:
        for path in notebooks:
            print(check_one(path, args.execute), flush=True)

    print(f"Passed {len(notebooks)} notebooks.")


if __name__ == "__main__":
    main()
