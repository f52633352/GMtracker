# FGAP Paper-Metric Alignment

This package collects existing controlled FGAP experiment outputs into metric tables
whose columns align with the metric categories used by the original task papers.

It does not train models and does not run full official MOTChallenge, ScanNet, or
3DMatch benchmarks. Missing paper metrics are emitted as `NA` with explicit notes.

Default command:

```powershell
python experiments\fgap_paper_metrics\collect_paper_metric_tables.py --outputs_root outputs --superglue_root external\SuperGluePretrainedNetwork --output_dir outputs\fgap_paper_metric_aligned
```
