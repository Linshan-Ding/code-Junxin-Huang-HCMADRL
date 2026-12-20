#!/usr/bin/env python3
"""Compile the TikZ schematics of the paper, check them and copy them to the manuscript.

    cd paper_assets && python3 scripts/make_schematics.py

Each source in SOURCES lives in figures/src/ and inputs the style contract
figures/scifig-preamble-v2.tex and the vector pictograms of
figures/scifig-pictograms.tex. For each one the script

  1. compiles it with pdflatex in a temporary directory, with SOURCE_DATE_EPOCH
     fixed and no trailer ID, so that an unchanged source gives a
     byte-identical PDF,
  2. runs figures/figcheck.py on the result and stops on any FAIL or note,
  3. renders figures/_proofs/<name>.png at 200 dpi for visual review, and
  4. copies the PDF to the figures/ folder of the manuscript.

The paper includes these PDFs at their natural size, so the width set in the
source is the printed width and must not exceed the text width (164.6 mm).
The manuscript is the sibling checkout by default, or $HCMAGRL_PAPER.

The sources are Figure 2 (fig-architecture), Figure 3 (fig-hetero-graph),
Figure 4 (fig-action-sets), Figure 5 (fig-hmagrl-framework) and Figure 6
(fig-edge-attention). Figures 3 to 6 replace the earlier Visio exports
fig-{graph-state,action-mask,framework,attention}.pdf, which stay in the
manuscript repository unreferenced and are never overwritten, because the new
sources carry other names.

Figure 15 is not built here. It is compiled from
industrial_case/figures/fig_industrial_system.tex by make_industrial_figures.py
and keeps the older style file figures/scifig-preamble.tex, which the early
TikZ drafts figures/src/fig-{framework,graph-state,action-mask,attention}.tex
also use. Those drafts are kept for reference only and are not built.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1]
ROOT = ASSETS.parent
FIGURES = ASSETS / "figures"
PROOFS = FIGURES / "_proofs"
PAPER = Path(os.environ.get("HCMAGRL_PAPER", ROOT.parent / "Junxin_Huang_HCMAGRL_RMS_FRT")).resolve()

# figures/src/<name>.tex -> <paper>/figures/<name>.pdf, in the order of the paper
SOURCES = ["fig-architecture", "fig-hetero-graph", "fig-action-sets",
           "fig-hmagrl-framework", "fig-edge-attention"]
TEXT_WIDTH_MM = 164.6                   # \textwidth of the cas-sc layout (468.33 pt)
EPOCH = "1767225600"                    # 2026-01-01 00:00 UTC, fixed PDF dates

sys.path.insert(0, str(FIGURES))
import figcheck  # noqa: E402


def compile_pdf(name: str, build: Path) -> Path:
    compiler = shutil.which("pdflatex")
    if compiler is None:
        sys.exit("[FAIL] pdflatex is needed to compile the schematics")
    env = dict(os.environ, SOURCE_DATE_EPOCH=EPOCH, FORCE_SOURCE_DATE="1")
    # \pdftrailerid{} drops the trailer /ID, which pdfTeX derives from the output path
    run = subprocess.run([compiler, "-interaction=nonstopmode", "-halt-on-error",
                          "-output-directory=" + str(build), "-jobname=" + name,
                          r"\pdftrailerid{}\input{" + name + ".tex}"],
                         cwd=FIGURES / "src", env=env, capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit(f"[FAIL] {name}.tex did not compile:\n{run.stdout[-1500:]}")
    return build / (name + ".pdf")


def width_mm(pdf: Path) -> float:
    doc = figcheck.fitz.open(pdf)
    return doc[0].rect.width * figcheck.PT2MM


def main():
    if not (PAPER / "main.tex").exists():
        sys.exit(f"[FAIL] no manuscript at {PAPER}")
    PROOFS.mkdir(exist_ok=True)
    for name in SOURCES:
        with tempfile.TemporaryDirectory() as tmp:
            pdf = compile_pdf(name, Path(tmp))
            fails, notes = figcheck.check(pdf)
            (Path(tmp) / (name + ".check.png")).replace(PROOFS / (name + ".check.png"))
            if fails or notes:
                sys.exit(f"[FAIL] {name}: {len(fails)} FAIL, {len(notes)} note, see _proofs/{name}.check.png\n   "
                         + "\n   ".join(fails + notes))
            width = width_mm(pdf)
            if width > TEXT_WIDTH_MM:
                sys.exit(f"[FAIL] {name} is {width:.1f} mm wide, the text width is {TEXT_WIDTH_MM} mm")
            figcheck.fitz.open(pdf)[0].get_pixmap(dpi=200).save(PROOFS / (name + ".png"))
            target = PAPER / "figures" / (name + ".pdf")
            shutil.copy2(pdf, target)
        print(f"  {name}.pdf  {width:.1f} mm wide, 0 FAIL, 0 note  -> {target}")


if __name__ == "__main__":
    main()
