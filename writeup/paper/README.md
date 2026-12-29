# Paper draft (arXiv preprint, target mid-January 2027)

LaTeX source of the J21–J33 preprint. The outline, wording rules and checklist
are in `../paper-outline.md`; every number traces to a dated entry in
`plans/j-space-decomposition.md` or to an `analysis_stdout.txt` under `results/`.

Build, from the repo root:

    python writeup/paper/make_figures.py      # F1-F8 and F2b -> writeup/paper/figures/
    cd writeup/paper && latexmk -pdf main.tex

To send the draft to someone before the arXiv post, build a copy with a red
"please don't share" line on every page (the normal build is unchanged):

    cd writeup/paper && latexmk -pdf -jobname=Seker_preprint_DRAFT_do-not-share_<date> -usepretex='\def\draftcopy{}' main.tex

LaTeX packages beyond a basic install: `tabularx`, `xurl`, `booktabs`, `cleveref`
(TeX Live: `texlive-latex-extra`). arXiv has all of them.

`make_figures.py` reads only the registered analysis outputs
(`results/j24`, `j25`, `j29`, `j30`, `j30b`, `j30c`, `j31`, `j31c`, `j32`, J30's readout and J33's report files), checks the headline values
against the plan entries, and refuses to draw if any differ. It needs
matplotlib only. `results/` is gitignored, so the figure PDFs are committed.

Status (2026-12-28): abstract, sections 1-9 and the appendix drafted; F1-F8 and
F2b built. Remaining red `\todo{}` placeholders: authors, date,
section 2's averaging detail, the preregistration-log URL. Search for `TODO`
before submission, including in `refs.bib`.
