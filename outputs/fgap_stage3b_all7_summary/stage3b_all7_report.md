# Stage 3B All-Seven Attempted Summary

This report aggregates the completed Stage 2H four-sequence run with the completed Stage 3B MOT17-11 and MOT17-13 runs. MOT17-04 was attempted but is runtime-blocked, so the OVERALL row is a completed-six aggregate, not a complete seven-sequence result.

This is a controlled internal MOT-style evaluation using labeled GT feature files and the experimental tracker path. It is not an official MOTChallenge benchmark result.

## Source Folders

- Previous four-sequence results: `outputs/fgap_stage2h_motion_switch_control/`
- New MOT17-11 results: `outputs/fgap_stage3b_remaining_sequences_MOT17-11/`
- New MOT17-13 results: `outputs/fgap_stage3b_remaining_sequences_MOT17-13/`
- MOT17-04: runtime-blocked after combined, 50-frame, 30-frame, and 10-frame attempts.

## Per-Sequence Deltas

| sequence | dMOTA | dIDF1 | dSwitches | dMisses | dFP | interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| MOT17-02 | -0.0026041667 | -0.0010075567 | 3.0 | 0.0 | 0.0 | switches_increased |
| MOT17-04 | NA | NA | NA | NA | NA | runtime_blocked_no_metrics |
| MOT17-05 | 0.0000000000 | 0.0000000000 | 0.0 | 0.0 | 0.0 | approximately_tied |
| MOT17-09 | 0.0000000000 | 0.0000000000 | 0.0 | 0.0 | 0.0 | approximately_tied |
| MOT17-10 | 0.0039721946 | -0.0031796502 | -4.0 | 0.0 | 0.0 | mixed |
| MOT17-11 | -0.0052287582 | 0.0535211268 | 4.0 | 0.0 | 0.0 | switches_increased |
| MOT17-13 | -0.0099277978 | -0.0357142857 | 11.0 | 0.0 | 0.0 | regressed_IDF1 |
| OVERALL | -0.0022980880 | 0.0022699390 | 14.0 | 0.0 | 0.0 | completed_six_aggregate;MOT17-04_runtime_blocked |

## Pruning Summary

| sequence | candidate_reduction | component_cost_reduction | invariant_pass_rate | repair_rate | fallback_rate | NaN_count | Inf_count | baseline_agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MOT17-02 | 0.5497027552170104 | 0.0 | 1.0 | 0.0 | 0.0 | 0 | 0 | 0.996 |
| MOT17-04 | NA | NA | NA | NA | NA | NA | NA | NA |
| MOT17-05 | 0.04929917800453515 | 0.0 | 1.0 | 0.0 | 0.0 | 0 | 0 | 1.0 |
| MOT17-09 | 0.12439909297052154 | 0.0 | 1.0 | 0.0 | 0.0 | 0 | 0 | 1.0 |
| MOT17-10 | 0.596919999948271 | 0.0 | 1.0 | 0.0 | 0.0 | 0 | 0 | 0.9674777853725222 |
| MOT17-11 | 0.46642489801864806 | 0.0 | 1.0 | 0.0 | 0.0 | 0 | 0 | 0.9898412698412699 |
| MOT17-13 | 0.6330102376476324 | 0.0 | 1.0 | 0.0 | 0.0 | 0 | 0 | 0.953286956521739 |
| OVERALL | 0.4032926936 | 0.0000000000 | 1.0000000000 | 0.0000000000 | 0.0000000000 | 0.0 | 0.0 | 0.9844343353 |

## Overall Completed-Six Result

| sequence | dMOTA | dIDF1 | dSwitches | dMisses | dFP | interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| OVERALL | -0.0022980880 | 0.0022699390 | 14.0 | 0.0 | 0.0 | completed_six_aggregate;MOT17-04_runtime_blocked |

## Conclusion

`adaptive_k_affinity_motion_union` remains numerically safe on the completed sequences: invariants pass, repair/fallback rates stay at zero, and NaN/Inf counts are zero. The metric behavior is mixed after adding MOT17-11 and MOT17-13: MOT17-11 improves IDF1, while MOT17-13 shows a notable switch and IDF1 regression. Because MOT17-04 is runtime-blocked and MOT17-13 regresses, the final paper claim should not be upgraded to a complete seven-sequence stability claim.

Recommended wording: FGAP preserves controlled MOT-style metrics on the original four-sequence validation subset while reducing candidate space, and additional completed sequences show clean invariants but mixed tracking metric behavior. These results remain controlled internal results, not official MOTChallenge benchmark results.
