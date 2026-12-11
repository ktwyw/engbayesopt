"""Documentation, metadata, MathJax hygiene, and book-structure tests."""

from __future__ import annotations

import re
from pathlib import Path

import nbformat

import engbayesopt

ROOT = Path(__file__).resolve().parents[1]

BAD_MATH_PATTERNS = [
    (re.compile(r"\(\$"), "adjacent opening paren before inline math '($'"),
    (re.compile(r"\$\)"), "adjacent closing paren after inline math '$)'"),
    (re.compile(r"\w-\$|\S\$-[A-Za-z0-9]"), "hyphen touching inline math delimiter (e.g. 'word-$x$' or '$x$-word')"),
    (re.compile(r"\^\*"), "unbraced superscript asterisk '^*'"),
    (re.compile(r"\$[–—]|[–—]\$"), "en/em-dash touching math delimiter"),
    (re.compile(r"\\,|\\;|\\!"), "LaTeX thin/negative space '\\,', '\\;', or '\\!'"),
]

PRIVATE_REPOS = {
    "engbalance",
    "engsep",
    "engreact",
    "engdiscrete",
    "engnumeric",
    "engmolines",
    "englincontrol",
    "spectral-methods-in-python",
    "python-for-engineers-case-studies",
    "math-perturbation-methods",
    "engrheo",
    "engthermo",
    "engcolloid",
    "engmath",
    "engstat",
    "fluidmech",
    "engregress",
    "engstoch",
    "generalized-bingham-determinant-fit",
}


def _strip_code(md: str) -> str:
    text = re.sub(r"```.*?```", "", md, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", "", text)
    return text


def _assert_clean_markdown(md: str, label: str) -> None:
    cleaned = _strip_code(md)
    for regex, desc in BAD_MATH_PATTERNS:
        m = regex.search(cleaned)
        assert m is None, f"MathJax collision in {label}: {desc} near {m.group(0)!r}"
    for line in cleaned.splitlines():
        if line.lstrip().startswith("|"):
            for m in re.finditer(r"\$[^$]+\$", line):
                assert "|" not in m.group(0), f"Raw pipe inside GFM table math in {label}: {m.group(0)!r}"
    no_math = re.sub(r"\$\$.*?\$\$", "", cleaned, flags=re.DOTALL)
    no_math = re.sub(r"\$[^$]*\$", "", no_math)
    no_img = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", no_math)
    no_badge = re.sub(r"\[!\[", "[[", no_img)
    assert "!" not in no_badge, f"Exclamation mark in prose of {label}"


def test_version_and_affiliation_consistency():
    assert engbayesopt.__version__ == "1.1.0"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    myst = (ROOT / "myst.yml").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert 'version = "1.1.0"' in pyproject
    assert "version: 1.1.0" in citation
    assert "regression analysis" not in citation.lower()
    for name, text in (("CITATION.cff", citation), ("myst.yml", myst), ("README.md", readme)):
        assert "School of Engineering, Nazarbayev University" in text, f"Missing NU affiliation in {name}"
        assert "Digital Sciences" not in text, f"Forbidden former school name in {name}"

    for priv in PRIVATE_REPOS:
        assert f"ktwyw/{priv}" not in readme, f"README links to private repo ktwyw/{priv}"


def test_myst_toc_files_exist():
    myst = (ROOT / "myst.yml").read_text(encoding="utf-8")
    files = re.findall(r"^\s*-\s*file:\s*(\S+)\s*$", myst, flags=re.MULTILINE)
    assert len(files) == 1 + 20 + 20 + 4
    for rel in files:
        assert (ROOT / rel).is_file(), f"Missing file referenced in myst.yml: {rel}"


def test_markdown_and_notebook_mathjax_hygiene():
    md_files = [
        ROOT / "README.md",
        ROOT / "CHANGELOG.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "DATA_LICENSE.md",
        ROOT / "notebooks" / "README.md",
        ROOT / "solutions" / "README.md",
        ROOT / "docs" / "intro.md",
        ROOT / "docs" / "notation.md",
        ROOT / "docs" / "THEORY.md",
        ROOT / "docs" / "references.md",
    ]
    for path in md_files:
        _assert_clean_markdown(path.read_text(encoding="utf-8"), path.relative_to(ROOT).as_posix())

    nbs = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb")) + sorted(
        (ROOT / "solutions").glob("[0-9][0-9]_solutions.ipynb")
    )
    assert len(nbs) == 40
    for nb_path in nbs:
        nb = nbformat.read(nb_path, as_version=4)
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "markdown":
                _assert_clean_markdown(cell.source, f"{nb_path.relative_to(ROOT).as_posix()}#cell-{idx}")


def test_all_relative_markdown_links_resolve():
    """Every relative .ipynb or .md link across README, docs, and all 40 notebooks must exist on disk."""
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    md_files = [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "DATA_LICENSE.md",
        ROOT / "notebooks" / "README.md",
        ROOT / "solutions" / "README.md",
        ROOT / "docs" / "intro.md",
        ROOT / "docs" / "notation.md",
        ROOT / "docs" / "THEORY.md",
        ROOT / "docs" / "references.md",
    ]
    for md_path in md_files:
        cleaned = _strip_code(md_path.read_text(encoding="utf-8"))
        for target in link_re.findall(cleaned):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_file = target.split("#", 1)[0]
            if rel_file:
                resolved = (md_path.parent / rel_file).resolve()
                assert resolved.exists(), f"Broken relative link {target!r} in {md_path.relative_to(ROOT)}"

    nbs = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb")) + sorted(
        (ROOT / "solutions").glob("[0-9][0-9]_solutions.ipynb")
    )
    for nb_path in nbs:
        nb = nbformat.read(nb_path, as_version=4)
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "markdown":
                continue
            cleaned = _strip_code(cell.source)
            for target in link_re.findall(cleaned):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel_file = target.split("#", 1)[0]
                if rel_file:
                    resolved = (nb_path.parent / rel_file).resolve()
                    assert resolved.exists(), (
                        f"Broken relative link {target!r} in {nb_path.relative_to(ROOT)}#cell-{idx}"
                    )
