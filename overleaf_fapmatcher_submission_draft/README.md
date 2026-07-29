# FAPMatcher Submission Draft

This is the clean submission-style Overleaf package for advisor review.

Compile with XeLaTeX on Overleaf:

```bash
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

Files:

- `main.tex`: ctex-compatible entry file.
- `chapters/chapter3_method.tex`: polished method section.
- `chapters/chapter4_experiments.tex`: polished experiment section.
- `tables/*.tex`: booktabs tables.
- `references.bib`: valid BibTeX placeholders where exact metadata is unavailable.
- `revision_notes.md`: source and limitation notes.

Scope:

- No new experiments were run for this package.
- Numbers are taken from frozen FGAP outputs.
- The draft avoids leaderboard-style claims and presents results as controlled/mini evaluations where appropriate.

Tables:

- `table_mot_controlled.tex`
- `table_llm_student.tex`
- `table_edge_patch.tex`
- `table_scannet_mini.tex`
- `table_3dmatch_mini.tex`
- `table_runtime.tex`
