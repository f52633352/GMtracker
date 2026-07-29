# FAPMatcher Submission Draft v2

This package contains polished Chapter 3 and Chapter 4 LaTeX files for advisor review.

Compile with XeLaTeX on Overleaf:

```bash
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

Main files:
- `chapters/chapter3_method.tex`
- `chapters/chapter4_experiments.tex`
- `tables/table_ablation.tex`
- `references.bib`

The draft uses existing frozen outputs only. It does not introduce new experimental numbers. Missing cross-task LLM/student/patch ablation results are marked as `Missing` rather than inferred from other tasks.
