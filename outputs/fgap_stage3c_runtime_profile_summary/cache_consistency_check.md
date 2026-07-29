# Cache Consistency Check

Compared exact MOT17-04 5-frame outputs:

- No-cache: `outputs/fgap_stage3c_runtime_profile/results/fgap_profile/MOT17-04.txt`
- Cached: `outputs/fgap_stage3c_runtime_profile_cached_5f/results/fgap_profile/MOT17-04.txt`

Both files have the same SHA256 hash:

`D5399DE1F129C762DE1D31C46B7C9CB15A4AA2B0D6D4F0A360FC7CA12BDA9F81`

Conclusion: model/checkpoint caching did not change the exact 5-frame tracking output in this consistency check.
