# Qwen response teacher routed support audit

Unique response validation prompts: 500
Teacher-student pairs: 1500 (3 student seeds)
Training-matched JSD temperature: 0.9
Teacher mass uses the raw pre-temperature teacher distribution.

| Support | Tool coverage | Teacher mass | Tool descent | Downward rate |
|---|---:|---:|---:|---:|
| K=32 | 0.4% | 0.999900 | -0.00000243 | 0.4% |
| K=64 | 4.6% | 0.999959 | -0.00172593 | 4.6% |
| K=128 | 22.6% | 0.999978 | -0.00915900 | 22.6% |
| K=256 | 52.2% | 0.999987 | -0.02179439 | 52.2% |
| Teacher/student union (K=32) | 100.0% | 0.999911 | -0.04074822 | 100.0% |
| K=32+tool | 100.0% | -- | -0.04075591 | 100.0% |
| Full vocabulary | 100.0% | 1.000000 | -0.04070778 | 100.0% |


Union mean support size: 38.46

Union/full descent ratio: 100.1%

## Strict competition rank of the teacher tool token

| Min | P50 | P90 | P95 | P99 | Max |
|---:|---:|---:|---:|---:|---:|
| 25 | 236.5 | 614.1 | 781.9 | 1086.0 | 1243 |

Conclusion: **Response-teacher top-32 omits the tool-entry correction despite near-complete mass; teacher/student union restores the coordinate and closely matches full-vocabulary descent.**

Teacher coverage, raw pre-temperature mass, and strict competition rank use unique prompts; student-dependent descents and union metrics pool matched student seeds.
