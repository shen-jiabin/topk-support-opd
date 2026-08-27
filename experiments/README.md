# Experiment templates

The templates are organized by model family.

```text
qwen/
  gkd_vanilla.sh
  gkd_soft_clamp.sh
  gkd_topk_union.sh
  causal_controls/  # historical path name; roles are distinguished below
    gkd_all_position_support.sh
    gkd_probability_matched_placebo.sh
    gkd_identity_rerouted_gradient.sh
llama31/
  gkd_vanilla.sh
  gkd_soft_clamp.sh
  gkd_topk_union.sh
```

Set `BASE_MODEL`, `TOOLCALL_TRAIN_DATA`, `RESPONSE_TRAIN_DATA`,
`TOOLCALL_TEACHER_URL`, `RESPONSE_TEACHER_URL`, `OUTPUT_DIR`, and GPU
parallelism variables for your environment. Set `SEED` and optionally
`DATA_SEED` to reproduce the matched seeds used in multi-seed comparisons.

All GKD comparisons use the same teacher-top-K objective and core optimization
settings unless the filename names an intervention. The all-position run is a
diagnostic restoration of the decision token, whereas the probability-matched
placebo and identity-rerouted gradient run are matched diagnostic controls.
Identity rerouting preserves exact restoration's selected forward logit value
and output-logit-gradient coefficients but routes the selected update to a
probability-matched legal non-tool coordinate; it is not a deployment method
or a full-parameter-gradient match. The teacher/student union run serves as a
student-aware support baseline/intervention evaluated across both model
families. These roles are distinct even though the historical directory name
`causal_controls/` is retained for path compatibility.

## Reproducing the support-scope comparison

The reported first-position and all-position restoration runs share the same
Qwen data, teachers, optimization settings, seeds, and exact response-teacher
probe. Start from
`qwen/causal_controls/gkd_all_position_support.sh` and select exactly one of
the following mutually exclusive flags:

```text
First-position restoration:
--gkd_response_entry_tool_support_injection true

All-position restoration:
--gkd_response_all_position_tool_support_injection true
```

For first-position restoration, remove the all-position flag, add the
first-position flag, and use a distinct `OUTPUT_DIR`. Run `SEED=42`, `44`, and
`60` with `DATA_SEED` matched to `SEED` to reproduce the three-seed comparison
in `results/qwen9b/support_scope/multiseed_summary.json`.

## Reproducing the loss baselines

Hard Clip and Global Reweight use the Qwen vanilla template with only the loss
modifier changed. The fixed settings reported in the paper are:

```text
Hard Clip:
--gkd_jsd_hard_clip 0.5

Global Reweight:
--gkd_jsd_global_reweight true
--gkd_jsd_global_reweight_alpha 0.3
--gkd_jsd_global_reweight_zmax 3.0
--gkd_jsd_global_reweight_min 0.25
--gkd_jsd_global_reweight_max 2.0
```

Apply one recipe at a time to `qwen/gkd_vanilla.sh`, use a distinct
`OUTPUT_DIR`, and run the same seeds 42, 44, and 60. Hard Clip, Global
Reweight, and Soft Clamp (`--gkd_jsd_clamp_factor 3.0`) are mutually exclusive;
do not combine their flags in one run.
