"""Collect the current main figure and appendix figures S1--S3 at native print size.

This is an art proof, not a second set of captions. Use the manuscript LaTeX
files for captions. The historical figure_book.pdf and its manifest are untouched.
Requires the Poppler CLI (pdfunite, pdfinfo, pdftotext); no Python dependencies.
"""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


BOOK = Path(__file__).resolve().parents[1] / "paper_figures/nist_physics_comparison_v1"
STEMS = ("main_physical_validity_4panel", "appendix_heat_traces_8case",
         "appendix_smoke_traces_8case", "appendix_material_ignition")
OUTPUT = "main_and_appendix_figure_book.pdf"


def pages(path):
    info = subprocess.check_output(["pdfinfo", path], text=True)
    match = re.search(r"^Pages:\s+(\d+)", info, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"Could not verify page count: {path}")
    return int(match.group(1))


def page_text(path, n):
    return subprocess.check_output(["pdftotext", "-layout", "-f", str(n),
                                    "-l", str(n), path, "-"])


def build(folder):
    sources = [folder / (name + ".pdf") for name in STEMS]
    missing = [p.name for p in sources if not p.is_file()]
    if missing:
        raise SystemExit("Cannot build current proof; missing figure PDFs: " + ", ".join(missing))
    for p in sources:
        if pages(p) != 1:
            raise ValueError(f"Expected single-page artwork: {p}")
    dest = folder / OUTPUT
    with TemporaryDirectory(dir=folder) as scratch:
        tmp = Path(scratch) / OUTPUT
        # Combine existing PDF page objects: no re-rendering, resizing or font substitution.
        subprocess.run(["pdfunite", *sources, tmp], check=True)
        if pages(tmp) != len(sources):
            raise ValueError("Merged proof has the wrong page count")
        for n, src in enumerate(sources, start=1):
            original = page_text(src, 1)
            if not original.strip() or page_text(tmp, n) != original:
                raise ValueError(f"Figure text lost or reordered: {src.name}")
        tmp.replace(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, default=BOOK)
    print(build(parser.parse_args().figure_dir))
