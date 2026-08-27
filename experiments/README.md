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
