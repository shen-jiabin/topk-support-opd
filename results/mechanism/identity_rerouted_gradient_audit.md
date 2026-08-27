# Identity-rerouted logit-gradient frozen audit

Pairs: 1500 (3 seeds; 500 unique prompts)
Eligible tool-omitted pairs: 1494
Primary overestimated/descent pairs: 1267

| Check | Maximum error | Tolerance |
|---|---:|---:|
| Forward JSD loss | 0.000e+00 | 1.0e-07 |
| Support-gradient coefficient vector | 0.000e+00 | 1.0e-07 |
| Rerouted direct tool gradient | 0.000e+00 | 1.0e-12 |
| Exact direct candidate gradient | 0.000e+00 | 1.0e-12 |
| Exact unexpected gradient | 0.000e+00 | 1.0e-12 |
| Rerouted unexpected gradient | 0.000e+00 | 1.0e-12 |
| Logit-gradient L1 relative error | 2.301e-07 | 1.0e-06 |
| Logit-gradient L2 relative error | 1.189e-07 | 1.0e-06 |

## Gate

- Eligible pass rate: 100.0% (required 100%)
- Primary pass rate: 100.0% (required 100%)
- Per-seed eligible pass rate: 42=100.0%, 44=100.0%, 60=100.0%
- **Gate: PASS**

## Parameter-interface boundary

The selected output-row gradient norm is preserved exactly, but the hidden-state contribution changes from `g*W_tool` to `g*W_candidate`. Across eligible pairs, the weight-norm ratio has median 1.1525, and the row cosine has median -0.0172. Input/output embeddings are untied in these checkpoints. This is a logit-gradient control, not a full-parameter-gradient match.

Conclusion: **The identity-rerouted construction passes exact frozen logit-gradient equivalence; it is eligible for a seed-42 pilot as a synthetic diagnostic control.**
