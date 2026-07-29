# Method Fidelity / Ablation Table

| method | LLM Teacher | Student | diffusion | edge forgetting | measured sensitivity | partition | claim status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ScanNet FAPMatcher-LoFTR | adapter/no new API | yes | yes | yes | yes | yes | supported external-baseline |
| 3DMatch locked LLM/Student CPU-smoke | yes, Stage24 reused | yes | yes | yes | yes | yes | mixed CPU-smoke |
| MOT controlled FGAP | not active in final result | not active | partial | partial | controlled | controlled | weak controlled-subset |
