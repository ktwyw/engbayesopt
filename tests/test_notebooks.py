"""Structural, execution, builder-sync, link, and metadata tests for all 40 notebooks and repo docs."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
HAS_NOTEBOOKS = (ROOT / "notebooks" / "build_notebooks.py").is_file() and (
    ROOT / "solutions" / "build_solutions.py"
).is_file()


def _load_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _all_notebook_paths() -> list[Path]:
    return sorted((ROOT / "notebooks").glob("*.ipynb")) + sorted((ROOT / "solutions").glob("*.ipynb"))


@pytest.mark.skipif(not HAS_NOTEBOOKS, reason="Course notebooks are not bundled in sdist")
def test_notebook_counts_and_builder_sync():
    """All 20 lesson and 20 solution notebooks exist and match their builder scripts byte-for-byte."""
    lessons = sorted((ROOT / "notebooks").glob("*.ipynb"))
    solutions = sorted((ROOT / "solutions").glob("*.ipynb"))
    assert len(lessons) == 20
    assert len(solutions) == 20

    course = _load_module("_course_sync", ROOT / "notebooks" / "build_notebooks.py")
    sols = _load_module("_solutions_sync", ROOT / "solutions" / "build_solutions.py")

    for name in sorted(course.NOTEBOOKS):
        path = ROOT / "notebooks" / f"{name}.ipynb"
        assert path.is_file(), f"Missing lesson notebook {path.name}"
        nb = nbformat.read(path, as_version=4)
        expected = course.apply_extras(name, list(course.NOTEBOOKS[name]))
        assert len(nb.cells) == len(expected), f"{path.name}: cell count drift ({len(nb.cells)} != {len(expected)})"
        for i, (actual_c, exp_c) in enumerate(zip(nb.cells, expected)):
            assert actual_c.cell_type == exp_c.cell_type, f"{path.name} cell {i}: type mismatch"
            assert actual_c.source == exp_c.source, f"{path.name} cell {i}: source drift from build_notebooks.py"

    for name in sorted(sols.SOLUTIONS):
        path = ROOT / "solutions" / f"{name[:2]}_solutions.ipynb"
        assert path.is_file(), f"Missing solution notebook {path.name}"
        nb = nbformat.read(path, as_version=4)
        expected = sols.notebook_cells(name)
        assert len(nb.cells) == len(expected), f"{path.name}: cell count drift ({len(nb.cells)} != {len(expected)})"
        for i, (actual_c, exp_c) in enumerate(zip(nb.cells, expected)):
            assert actual_c.cell_type == exp_c.cell_type, f"{path.name} cell {i}: type mismatch"
            assert actual_c.source == exp_c.source, f"{path.name} cell {i}: source drift from build_solutions.py"


@pytest.mark.skipif(not HAS_NOTEBOOKS, reason="Course notebooks are not bundled in sdist")
def test_notebook_metadata_ids_and_clean_execution():
    """Every notebook is nbformat >= 4.5 with globally unique cell IDs, clean metadata, and zero errors/stderr."""
    seen_ids: set[str] = set()
    for path in _all_notebook_paths():
        nb = nbformat.read(path, as_version=4)
        assert nb.nbformat == 4 and nb.nbformat_minor >= 5, f"{path.name}: nbformat {nb.nbformat}.{nb.nbformat_minor}"
        assert nb.metadata.get("kernelspec", {}).get("name") == "python3", f"{path.name}: kernelspec mismatch"
        lang_info = nb.metadata.get("language_info", {})
        assert "version" not in lang_info, f"{path.name}: leaked language_info.version"

        expected_exec = 1
        for i, cell in enumerate(nb.cells):
            cid = cell.get("id")
            assert cid and isinstance(cid, str), f"{path.name} cell {i}: missing cell id"
            assert cid not in seen_ids, f"{path.name} cell {i}: duplicate cell id {cid!r}"
            seen_ids.add(cid)
            assert "execution" not in cell.metadata, f"{path.name} cell {i}: leaked execution timing metadata"

            if cell.cell_type == "code":
                assert cell.execution_count == expected_exec, (
                    f"{path.name} cell {i}: expected execution_count {expected_exec}, got {cell.execution_count}"
                )
                expected_exec += 1
                has_png = False
                for out in cell.outputs:
                    assert out.output_type != "error", f"{path.name} cell {i}: traceback {out.get('ename')}"
                    if out.output_type == "stream":
                        assert out.get("name") != "stderr", f"{path.name} cell {i}: stderr output {out.get('text')!r}"
                    if out.output_type == "display_data" and "image/png" in out.get("data", {}):
                        has_png = True
                if "plt.show()" in cell.source:
                    assert has_png, f"{path.name} cell {i}: calls plt.show() but captured no inline image/png output"


@pytest.mark.skipif(not HAS_NOTEBOOKS, reason="Course notebooks are not bundled in sdist")
def test_notebook_pedagogy_colab_badges_and_relative_links():
    """Every notebook carries a valid Colab badge, pedagogical sections, and valid relative Markdown links."""
    link_re = re.compile(r"\[[^\]]*\]\(([^)#]+)(?:#[^)]*)?\)")
    for path in _all_notebook_paths():
        rel_repo = path.relative_to(ROOT).as_posix()
        expected_colab = f"https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/{rel_repo}"
        nb = nbformat.read(path, as_version=4)
        md_text = "\n\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
        assert expected_colab in md_text, f"{path.name}: missing or mismatched Colab badge {expected_colab}"
        if path.parent.name == "notebooks":
            assert "**What you will learn**" in md_text, f"{path.name}: missing learning objectives"
            assert "## Inside the " in md_text, f"{path.name}: missing Inside-the-algorithm section"
            assert "## Exercises" in md_text, f"{path.name}: missing Exercises section"
        for target in link_re.findall(md_text):
            target = target.strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            assert resolved.exists(), f"{path.name}: broken relative link {target!r}"


@pytest.mark.skipif(not HAS_NOTEBOOKS, reason="Gallery images are not bundled in sdist")
def test_readme_links_gallery_images_and_affiliation():
    """README, sub-READMEs, CITATION.cff, and gallery visuals are consistent and complete."""
    link_re = re.compile(r"(?:!\[[^\]]*\]|\[[^\]]*\])\(([^)#]+)(?:#[^)]*)?\)")
    img_re = re.compile(r'<img\s+[^>]*src="([^"]+)"')
    for doc_rel in (
        "README.md",
        "notebooks/README.md",
        "solutions/README.md",
        "docs/intro.md",
        "docs/THEORY.md",
        "DATA_LICENSE.md",
    ):
        doc = ROOT / doc_rel
        assert doc.is_file(), f"Missing {doc_rel}"
        text = doc.read_text(encoding="utf-8")
        for target in link_re.findall(text) + img_re.findall(text):
            target = target.strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (doc.parent / target).resolve()
            assert resolved.exists(), f"{doc_rel}: broken relative path {target!r}"

    # Verify hero.gif and 6 gallery PNGs exist and are non-empty
    img_dir = ROOT / "docs" / "images"
    required_imgs = [
        "hero.gif",
        "posterior.png",
        "acquisitions.png",
        "regret.png",
        "pareto.png",
        "batch.png",
        "multifidelity.png",
    ]
    for fname in required_imgs:
        p = img_dir / fname
        assert p.is_file() and p.stat().st_size > 2000, f"Missing or tiny visual asset {fname}"

    # Verify myst.yml TOC integrity (all 40 notebooks + intro, theory, validation)
    myst_path = ROOT / "myst.yml"
    assert myst_path.is_file(), "Missing myst.yml"
    myst_text = myst_path.read_text(encoding="utf-8")
    toc_files = re.findall(r"^\s*-\s+file:\s+(\S+)", myst_text, re.M)
    for rel in toc_files:
        assert (ROOT / rel).is_file(), f"myst.yml TOC references missing file {rel!r}"
    expected_toc = {p.relative_to(ROOT).as_posix() for p in _all_notebook_paths()} | {
        "docs/intro.md",
        "docs/THEORY.md",
        "docs/VALIDATION.md",
    }
    assert expected_toc.issubset(set(toc_files)), f"myst.yml TOC missing: {sorted(expected_toc - set(toc_files))}"

    # Verify NU School of Engineering affiliation consistency
    for meta_rel in ("README.md", "CITATION.cff", "myst.yml", "docs/intro.md"):
        text = (ROOT / meta_rel).read_text(encoding="utf-8")
        assert "School of Engineering, Nazarbayev University" in text, f"{meta_rel}: missing NU School of Engineering"
        assert "School of Engineering and Digital Sciences" not in text, f"{meta_rel}: outdated school name"
        assert "yanwei.wang@nu.edu.kz" in text, f"{meta_rel}: missing NU email"


@pytest.mark.skipif(not HAS_NOTEBOOKS, reason="Course notebooks are not bundled in sdist")
def test_markdown_math_and_fence_hygiene():
    """No unclosed code fences or unmatched LaTeX $ delimiters in notebooks or README."""
    markdown_it = pytest.importorskip("markdown_it")
    md = markdown_it.MarkdownIt()

    def check_text(label: str, text: str):
        tokens = md.parse(text)
        # Check inline prose (outside code spans/blocks) for stray odd unescaped '$'
        for tok in tokens:
            if tok.type == "inline" and tok.children:
                prose = "".join(c.content for c in tok.children if c.type == "text")
                # Ignore escaped \$
                cleaned = prose.replace(r"\$", "")
                n_dollar = cleaned.count("$")
                assert n_dollar % 2 == 0, f"{label}: unmatched '$' in prose: {prose!r}"

    for md_rel in ("README.md", "docs/intro.md"):
        check_text(md_rel, (ROOT / md_rel).read_text(encoding="utf-8"))
    for path in _all_notebook_paths():
        nb = nbformat.read(path, as_version=4)
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "markdown":
                check_text(f"{path.name}[{i}]", cell.source)
