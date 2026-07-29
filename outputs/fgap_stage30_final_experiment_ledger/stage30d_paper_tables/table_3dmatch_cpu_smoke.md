# 3DMatch CPU-Smoke Table

| method | FMR | IR | RR | RRE | RTE | Cand.Red. |
| --- | --- | --- | --- | --- | --- | --- |
| GeoTransformer CPU-smoke baseline | 0.0875 | 0.0172 | 0.1250 | 36.1268 | 0.7538 | 0.0000 |
| LOCAL_PROXY_ONLY | 0.0875 | 0.0179 | 0.1250 | 40.1598 | 0.7894 | 0.5000 |
| Locked Stage28 LLM/Student | 0.0875 | 0.0180 | 0.1250 | 40.1763 | 0.7875 | 0.6000 |
| Stage27 fixed diagnostic | 0.1000 | 0.0181 | 0.1250 | 40.1819 | 0.7874 | 0.6000 |
| Confidence top-p | 0.0750 | 0.0180 | 0.1250 | 40.1599 | 0.7882 | 0.6000 |
| Random pruning | 0.0900 | 0.0172 | 0.1250 | 39.9382 | 0.7828 | 0.6000 |
