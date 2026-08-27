# Analysis

These scripts consume local diagnostics or aggregate evaluation files and
produce the statistics and figures reported in the paper.

Important entry points include:

- `topk_support_sensitivity.py`: decision-token coverage versus K;
- `summarize_topk_union.py`: matched multi-seed results for the student-aware
  support baseline;
- `summarize_support_controls.py`: exact-restoration diagnostics, the matched
  probability placebo, and the logit-penalty comparator;
- `gradient_matched_placebo_audit.py`: frozen search for legal non-tool tokens
  matching teacher probability, student probability, and direct descent;
- `identity_rerouted_gradient_audit.py`: frozen equivalence audit for the
  straight-through identity-rerouted output-logit-gradient control;
- `mode_mismatch_replay.py`: frozen replay utilities and shared audit I/O;
- `e1_boundary_calibration.py`: threshold-free entry-boundary analysis;
- `analyze_matched_operating_points.py`: validation-selected decoding
  operating points and cost-sensitive risk;
- `plots/`: scripts for the released paper figures.

Internal checkpoint launchers and path-bearing run configurations are not
included. Provide local paths through command-line arguments or construct a
configuration from the schemas expected by each script.

The identity-rerouted audit reports equality only in selected output-logit
space. It deliberately does not claim equality of output rows, hidden-state
contributions, or full parameter gradients.
