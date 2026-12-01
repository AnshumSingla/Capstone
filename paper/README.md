# Manuscript: Journal of Thermal Biology

Elsevier `elsarticle` template, numbered references (`elsarticle-num`, cited as [1]).

- `main.tex`: manuscript (highlights, abstract, keywords, text, declarations)
- `references.bib`: references (entries with `note = {VERIFY ...}` still need checking against the publisher record)
- `highlights.txt`: highlights as a separate file (Elsevier asks for one at submission)
- `figures/`: figure files; `figures/make_figures.py` rebuilds Figs 3, 4 and 6 and the crops for Figs 2 and 5 from the project outputs

Local build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
Overleaf: upload the whole `paper/` folder (zip), set `main.tex` as the main document, compiler pdfLaTeX.
