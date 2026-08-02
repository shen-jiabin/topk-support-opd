# Analysis

These scripts consume local diagnostics or aggregate evaluation files and
produce the statistics and figures reported in the paper.

Important entry points include:

- `topk_support_sensitivity.py`: decision-token coverage versus K;
- `summarize_topk_union.py`: matched multi-seed results for the student-aware
  support baseline;
- `summarize_support_controls.py`: exact-restoration diagnostics, the matched
  probability placebo, and the logit-penalty comparator;
- `e1_boundary_calibration.py`: threshold-free entry-boundary analysis;
- `analyze_matched_operating_points.py`: validation-selected decoding
  operating points and cost-sensitive risk;
- `plots/`: scripts for the released paper figures.

Internal checkpoint launchers and path-bearing run configurations are not
included. Provide local paths through command-line arguments or construct a
configuration from the schemas expected by each script.
