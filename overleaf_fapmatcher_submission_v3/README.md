# FAPMatcher Submission Draft v3

This package contains a polished C-tier submission-style draft for Chapter 3 and Chapter 4.

Compile on Overleaf with XeLaTeX:

```bash
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

Chapter 4 contains concrete table environments directly inside `chapter4_experiments.tex`.

No new experiment results are introduced. Published baseline values are shown only when exact local values are available; otherwise entries are marked as `--`.
