# Qwen tool_call teacher routed support audit

Unique tool_call validation prompts: 500
Teacher-student pairs: 1500 (3 student seeds)
Training-matched JSD temperature: 0.9
Teacher mass uses the raw pre-temperature teacher distribution.

| Support | Tool coverage | Teacher mass | Tool descent | Upward rate |
|---|---:|---:|---:|---:|
| K=32 | 100.0% | 1.000000 | 0.00116676 | 100.0% |
| K=64 | 100.0% | 1.000000 | 0.00388167 | 100.0% |
| K=128 | 100.0% | 1.000000 | 0.00617478 | 100.0% |
| K=256 | 100.0% | 1.000000 | 0.00898201 | 100.0% |
| Teacher/student union (K=32) | 100.0% | 1.000000 | 0.02006464 | 100.0% |
| K=32+tool | 100.0% | -- | 0.00116676 | 100.0% |
| Full vocabulary | 100.0% | 1.000000 | 0.02017409 | 100.0% |


Union mean support size: 58.16

Union/full descent ratio: 99.5%

## Strict competition rank of the teacher tool token

| Min | P50 | P90 | P95 | P99 | Max |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.0 | 1.0 | 1.0 | 1.0 | 1 |

Conclusion: **Tool-teacher top-32 always exposes the rank-1 tool entry and provides an upward update; together with the response route, this establishes routed support asymmetry.**

Teacher coverage, raw pre-temperature mass, and strict competition rank use unique prompts; student-dependent descents and union metrics pool matched student seeds.
