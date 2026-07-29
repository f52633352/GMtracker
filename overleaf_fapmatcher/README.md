# FAPMatcher Overleaf Draft

This folder contains Overleaf-ready LaTeX files for Chapter 3 and Chapter 4.

Compile with XeLaTeX:

```bash
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

Files:

- `main.tex`: ctex-compatible entry point.
- `chapters/chapter3_method.tex`: Chapter 3 method/theory draft.
- `chapters/chapter4_experiments.tex`: Chapter 4 experiment draft.
- `tables/*.tex`: generated booktabs tables.
- `references.bib`: valid placeholder BibTeX entries.

Caveat:

All reported experiments are controlled internal evaluations or mini experiments. They are not official benchmark submissions and should not be described as leaderboard or full benchmark results.

Generated tables:

- `table_mot_controlled.tex`
- `table_llm_student.tex`
- `table_edge_patch.tex`
- `table_scannet_mini.tex`
- `table_3dmatch_mini.tex`
- `table_runtime.tex`

Missing or limited metrics:

- MOT HOTA/MT/ML are unavailable in the current controlled evaluator.
- Some paper-aligned MOT overall candidate-reduction fields are `NA`; Stage 2H and completed-six controlled summaries are reported separately.
- ScanNet/3DMatch are mini controlled experiments, not full benchmark evaluations.
- Stage 7 student edge and strategy models are limited by small teacher data and label imbalance.
