# Stage 24: 3DMatch CPU-Smoke LLM/Student Fidelity Upgrade

This stage upgrades the GeoTransformer CPU-smoke FAPMatcher experiment with
3DMatch-specific LLM Teacher labels and a small Student importance model when
an approved API key is available.

The runner validates Stage 22 compact graph-summary prompts before any API
call. It stops with `API_BLOCKED` if no API key is available and does not
fabricate teacher labels or proxy student targets.

