"""TrackEval/HOTA adapter status for Stage 33A.

The controlled MOT evaluator available in this repo emits motmetrics-style
core metrics. It does not emit HOTA/DetA/AssA/LocA/MT/ML, so Stage 33A records
these as unavailable instead of fabricating them.
"""

MISSING_TRACK_EVAL_METRICS = {
    "HOTA": "TOOL_UNAVAILABLE",
    "DetA": "TOOL_UNAVAILABLE",
    "AssA": "TOOL_UNAVAILABLE",
    "LocA": "TOOL_UNAVAILABLE",
    "MT": "NOT_EMITTED_BY_CONTROLLED_EVAL",
    "ML": "NOT_EMITTED_BY_CONTROLLED_EVAL",
}
