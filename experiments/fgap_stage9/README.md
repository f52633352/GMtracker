# Stage 9 Reproduction Anchor Audit

Stage 9 is a read-only reproduction-anchor audit. It does not tune FAPMatcher,
does not edit Overleaf, does not call LLM APIs, and does not modify protected
GMTracker source files.

The audit separates:

- official reproduction,
- controlled subset reproduction,
- adapter-based proxy,
- method-fidelity smoke,
- paper-table unsafe outputs.

The main purpose is to decide whether previous outputs can support original
paper reproduction claims, and to explain the ScanNet performance gap before
further optimization work.
