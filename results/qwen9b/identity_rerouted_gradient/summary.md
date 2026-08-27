# Identity-rerouted gradient diagnostic: final three-seed evaluation

Date: 2026-08-27

## Completion and provenance

- Seeds: 42, 44, and 60.
- Checkpoints: final one-epoch `checkpoint-319` from
  `gkd-identity-rerouted-gradient/v0-20260826-135026`,
  `v1-20260826-135843`, and `v2-20260826-140535`, respectively.
- Single-turn inference completed on all expected datasets.
- BFCL multi-turn: 800 tasks and 3,136 observed user turns per seed.
- E1: 4,000 test examples per seed; each score file has exactly 4,000 rows
  and a matching `count=4000`, `split=test` metadata record.
- The evaluation manager completed without a retry, OOM, traceback, request
  failure, or failed marker. `ALL_INFERENCE_DONE` was written after BFCL
  correctness finalization.

All uncertainty below is sample standard deviation across the three matched
training seeds.

## Frozen-control contract

The preceding frozen audit evaluated 1,500 prompt--student pairs, including
1,494 eligible pairs. The identity-rerouted construction exactly matches the
forward JSD and the selected sparse logit-gradient coefficient vector of exact
`<tool_call>` insertion; its L1/L2 logit-gradient norm relative errors are at
most `2.30e-7` and `1.19e-7`. It routes that selected backward coefficient to
a teacher-probability-matched legal non-tool output row.

This is not a full-parameter-gradient match. The selected output-row gradient
norm is preserved, but the hidden-state contribution changes from
`g*W_tool` to `g*W_candidate`; the median candidate/tool row-norm ratio is
1.1525 and the median row cosine is -0.0172. Input and output embeddings are
untied in these checkpoints.

## Final results

| Metric | Vanilla | Probability placebo | Exact all-position restoration | Identity rerouting |
|---|---:|---:|---:|---:|
| E1 response-entry error (%) | 14.47 +/- 1.53 | 13.37 +/- 1.10 | 3.63 +/- 0.24 | 9.25 +/- 3.43 |
| E1 call-entry recall (%) | 91.72 +/- 1.22 | 91.30 +/- 1.00 | 81.30 +/- 0.51 | 85.83 +/- 2.92 |
| E1 boundary AUC | 0.9692 +/- 0.0023 | 0.9695 +/- 0.0036 | 0.9725 +/- 0.0010 | 0.9609 +/- 0.0082 |
| APIGen over-calling (%) | 14.20 +/- 2.08 | 13.25 +/- 1.96 | 3.73 +/- 0.51 | 11.65 +/- 2.88 |
| APIGen call recall (%) | 91.45 +/- 1.68 | 90.37 +/- 2.31 | 79.07 +/- 1.73 | 86.93 +/- 3.31 |
| APIGen decision accuracy (%) | 88.63 +/- 0.28 | 88.56 +/- 0.57 | 87.67 +/- 0.94 | 87.64 +/- 0.22 |
| BFCL single-turn overall (%) | 78.98 +/- 1.72 | 78.95 +/- 0.44 | 78.10 +/- 1.56 | 76.76 +/- 1.04 |
| When2Call MCQ (%) | 65.57 +/- 1.07 | 68.53 +/- 0.92 | 67.73 +/- 1.27 | 26.70 +/- 22.32 |
| BFCL calls/turn | 1.515 +/- 0.122 | 1.346 +/- 0.021 | 0.975 +/- 0.045 | 1.464 +/- 0.481 |
| BFCL Loop@3 (%) | 15.08 +/- 3.01 | 12.44 +/- 1.41 | 6.82 +/- 0.22 | 15.78 +/- 9.97 |
| BFCL required-turn call (%) | 92.90 +/- 0.33 | 86.64 +/- 4.06 | 73.24 +/- 4.62 | 83.43 +/- 7.84 |
| BFCL dialogue exact (%) | 7.04 +/- 0.31 | 4.92 +/- 0.40 | 3.38 +/- 0.50 | 5.21 +/- 0.44 |

## Pre-specified comparison with exact restoration

Identity rerouting does not reproduce exact all-position restoration. The
paired identity-minus-exact differences are directionally consistent across
all three seeds:

| Metric | Seed 42 | Seed 44 | Seed 60 | Mean +/- sample std |
|---|---:|---:|---:|---:|
| E1 response-entry error (pp) | +2.65 | +5.20 | +9.00 | +5.62 +/- 3.20 |
| APIGen over-calling (pp) | +8.25 | +4.90 | +10.60 | +7.92 +/- 2.86 |
| APIGen call recall (pp) | +7.35 | +3.10 | +13.15 | +7.87 +/- 5.04 |
| BFCL calls/turn | +0.263 | +0.210 | +0.993 | +0.489 +/- 0.437 |
| BFCL required-turn call (pp) | +10.10 | +7.01 | +13.47 | +10.19 +/- 3.23 |
| BFCL dialogue exact (pp) | +2.75 | +1.38 | +1.38 | +1.83 +/- 0.79 |

The comparison therefore supports coordinate identity as one contributor to
the exact-restoration effect: matching the forward value and sparse selected
logit-gradient magnitude while moving the update to another output coordinate
does not recover the same learned operating point.

## Interpretation boundary

Identity rerouting is not a zero-effect placebo. Relative to vanilla it lowers
mean E1 response-entry error by 5.22 points and mean APIGen over-calling by
2.55 points, but the APIGen shift is heterogeneous across seeds. It also
reduces BFCL single-turn overall by 2.22 points and When2Call MCQ by 38.87
points on average; BFCL loop metrics have large between-seed variance. These
collateral effects are consistent with the unmatched output-row direction and
hidden-state parameter gradient.

The defensible claim is consequently narrower than full causal isolation:
the control strengthens evidence that the identity of the omitted coordinate,
not teacher mass or selected logit-gradient magnitude alone, matters for the
exact-restoration behavior. It does not establish full-parameter-gradient
equivalence, a harmless placebo, or a generally useful training intervention.
