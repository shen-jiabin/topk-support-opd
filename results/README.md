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

## Paper-to-artifact map

The following paths provide direct entry points from the main paper to the
aggregate supplementary evidence. JSON files retain nested metric definitions
and per-seed values; CSV files are convenient compact views of the displayed
rows or plotted points.

| Paper item | Primary supplementary file(s) |
|---|---|
| Main Table 5: Vanilla, Hard Clip, Global Reweight, and Soft Clamp | `mechanism/multiseed_mechanism_summary.csv` |
| Main Table 5: student-aware support union | `qwen9b/topk_union/aggregate.csv`, `qwen9b/topk_union/per_seed.csv` |
| First-position versus all-position restoration | `qwen9b/support_scope/multiseed_summary.json` |
| Exact all-position restoration and probability-matched placebo | `qwen9b/causal_controls/aggregate.csv`, `qwen9b/causal_controls/matched_delta.csv`, `qwen9b/causal_controls/summary.json` |
| Identity-rerouted output-logit-gradient control | `mechanism/identity_rerouted_gradient_audit.json`, `qwen9b/identity_rerouted_gradient/` |
| Main Figure 1: decision-support evidence chain | `figures/decision_support_evidence_chain_plot_data.csv`, `figures/decision_support_evidence_chain.pdf` |
| Main Figure 2: E1 intervention-layer operating points | `figures/e1_intervention_layer_points.csv`, `figures/e1_tool_entry_pareto.pdf` |
| Main Figure 3 and Llama behavior results | `figures/cross_family_behavior_points.csv`, `llama31/soft_clamp_union_summary.json`, `figures/cross_family_replication.pdf` |
| Llama native-JSON support audit | `llama31/support_audit_summary.json`, `figures/cross_family_support_points.csv` |
| Validation-matched decoding and cost-sensitive comparisons | `operating_points/summary.json`, `operating_points/matched_operating_points_summary.csv`, `operating_points/apigen_cost_risk_summary.csv`, `operating_points/e1_cost_risk_summary.csv` |
