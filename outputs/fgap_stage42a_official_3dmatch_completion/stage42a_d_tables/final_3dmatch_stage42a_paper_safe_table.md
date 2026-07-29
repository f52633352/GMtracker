3DMatch official route was not completed. CPU-smoke rows are supplemental only.

| Method | Route | PIR | PIR_proxy | FMR | IR | RR | RRE | RTE | Candidate Reduction | Runtime/FPS | Status / Caveat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GeoTransformer official-route baseline | BLOCKED_MISSING_DATA | NOT_RUN | NA | NA | NA | NA | NA | NA | NA | NA | official route blocked; no official metrics generated |
| FAPMatcher official-route retained | BLOCKED_MISSING_DATA | NOT_RUN | NA | NA | NA | NA | NA | NA | NA | NA | official GeoTransformer outputs unavailable |
| GeoTransformer CPU-smoke baseline | CPU-smoke supplemental reference | UNAVAILABLE_EXACT_LABELS_NOT_FOUND | 0.01723592887066461 | 0.0875 | 0.01723592887066461 | 0.125 | 36.12678312393387 | 0.7538280309532174 | 0.0 | NOT_RECORDED | CPU-smoke only; not official 3DMatch/GeoTransformer |
| LOCAL_PROXY_ONLY | CPU-smoke supplemental reference | UNAVAILABLE_EXACT_LABELS_NOT_FOUND | 0.017899961829385594 | 0.0875 | 0.017899961829385594 | 0.125 | 40.15979180148134 | 0.7893939254897491 | 0.5000054952372347 | NOT_RECORDED | CPU-smoke only; not official 3DMatch/GeoTransformer |
| LLM_STUDENT_LOCKED_STAGE28 | CPU-smoke supplemental reference | UNAVAILABLE_EXACT_LABELS_NOT_FOUND | 0.01798226546052337 | 0.0875 | 0.01798226546052337 | 0.125 | 40.176295778496694 | 0.787467209166634 | 0.5999977627442525 | NOT_RECORDED | CPU-smoke only; not official 3DMatch/GeoTransformer |
| LLM_STUDENT_STAGE27_FIXED_DIAGNOSTIC | CPU-smoke supplemental reference | UNAVAILABLE_EXACT_LABELS_NOT_FOUND | 0.01806211860553156 | 0.1 | 0.01806211860553156 | 0.125 | 40.181907537104955 | 0.7874382665737836 | 0.5999977627442525 | NOT_RECORDED | CPU-smoke only; not official 3DMatch/GeoTransformer |
| confidence_top_p | CPU-smoke supplemental reference | UNAVAILABLE_EXACT_LABELS_NOT_FOUND | 0.017972005431135748 | 0.075 | 0.017972005431135748 | 0.125 | 40.159908678656585 | 0.7882304935932567 | 0.5999977627442525 | NOT_RECORDED | CPU-smoke only; not official 3DMatch/GeoTransformer |
| random_pruning | CPU-smoke supplemental reference | UNAVAILABLE_EXACT_LABELS_NOT_FOUND | 0.01717962383564966 | 0.09 | 0.01717962383564966 | 0.125 | 39.938200497680356 | 0.7827706172509921 | 0.5999977627442525 | NOT_RECORDED | CPU-smoke only; not official 3DMatch/GeoTransformer |
