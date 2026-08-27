# Aggregate results

This directory contains only aggregate, paper-facing artifacts. It excludes
prompts, generations, rollouts, checkpoints, task-level records, and runtime
logs.

## Qwen3.5-9B

- `qwen9b/topk_union/`: per-seed and aggregate results for the student-aware
  support-union baseline/intervention.
- `qwen9b/causal_controls/` (historical path name): exact all-position
  diagnostic restoration, its matched non-tool causal placebo, and the
  logit-penalty comparator.
- `qwen9b/support_scope/`: matched first-position and all-position
  support-restoration summaries.
- `qwen9b/identity_rerouted_gradient/`: frozen-contract-linked three-seed
  single-turn, E1, and BFCL interaction aggregates for the identity-rerouted
  diagnostic control.

## Llama-3.1-8B-Instruct

`llama31/` contains aggregate SFT, vanilla GKD, Soft Clamp, support-union, and
frozen response-teacher support-audit summaries.

## Mechanism and figures

`mechanism/` contains aggregate token-concentration, frozen-replay,
temperature-matched routed-support, support-sensitivity, and identity-rerouted
equivalence audits. `operating_points/` contains validation-matched decoding
and cost-sensitive summaries. `figures/` contains the rendered paper figures
and the compact CSV files used to generate them.

The numerical JSON and CSV files are canonical. The paper may round displayed
percentages for readability.
