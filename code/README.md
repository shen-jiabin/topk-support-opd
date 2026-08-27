# Code overlay

This directory contains the project-local changes used with ms-swift 4.1.1.

`swift/` mirrors upstream package paths. Apply these files to a clean
ms-swift 4.1.1 checkout before running the experiment templates:

```bash
python code/apply_overlay.py /path/to/ms-swift
```

The main changes are:

- multi-teacher GKD routing and diagnostics;
- preservation of `teacher_tag` through dataset preprocessing;
- the `last_response` loss-scale strategy used by OPD;
- step-profiling helpers imported by the Megatron GKD trainer;
- exact support-restoration diagnostics and the probability-matched placebo
  control;
- the identity-rerouted output-logit-gradient diagnostic control;
- the teacher/student top-K support-union baseline;
- loss-level calibration baselines;
- preservation of explicit tool-call loss masks.

`teacher_server/hf_teacher_server.py` serves top-K teacher log probabilities
and optional per-position probes and probability-matched non-tool candidate
IDs. Existing teacher-top-K requests remain compatible when the optional
probe fields are absent.

`protocols/` contains the Llama-3.1 native JSON tool serialization used by
the cross-family experiments.

Run the public regression tests after installing the matching dependencies:

```bash
PYTHONPATH=/path/to/ms-swift pytest -q tests
```
