# When Top-K Misses the Decision

Code, evaluation utilities, and aggregate artifacts for **“When Top-K Misses
the Decision: Tool-Call Drift in Multi-Teacher On-Policy Distillation.”**

Teacher-only top-K logits can retain almost all teacher probability mass while
omitting a low-probability token that is important for correcting a student's
behavior boundary. This repository contains the implementation and aggregate
evidence used to study that failure mode in multi-teacher tool-use
distillation.

Paper: https://arxiv.org/abs/2607.07050

Repository: https://github.com/shen-jiabin/decision-support-opd

## Contents

```text
code/                  # Project-local ms-swift overlay and teacher server
tests/                 # Regression tests for modified training semantics
data/preprocess/       # Dataset conversion; no dataset examples are redistributed
experiments/
  qwen/                # Qwen GKD templates and mechanism tests
  llama31/             # Llama-3.1 cross-family templates
evaluation/
  single_turn/         # Inference and single-turn metrics
  bfcl_multiturn/      # BFCL-style interactive evaluation
  llama31/             # Llama-native JSON evaluation
analysis/              # Aggregate analyses and paper-figure scripts
results/               # Aggregate metrics, figure data, and rendered figures
```

The release intentionally excludes checkpoints, training logs, full datasets,
prompt-level generations, raw rollouts, task records, private service
endpoints, and internal research or review notes.

## Code base

The files under `code/swift/` are the project-local overlay used with
**ms-swift 4.1.1**. They are not a second standalone copy of ms-swift. Install
the matching upstream version, then apply the overlay while preserving the
same relative paths. See [code/README.md](code/README.md).

The teacher endpoint is
`code/teacher_server/hf_teacher_server.py`. It supports the legacy
teacher-top-K response as well as position probes used by probability-matched
placebos, identity-rerouted gradient diagnostics, and the teacher/student
support union.

## Data

The experiments use public APIGen-MT, BFCL v4, and When2Call data. This
repository provides conversion and validation scripts but does not
redistribute the datasets. Obtain each dataset from its upstream source and
check its license before use. See [data/README.md](data/README.md).

## Experiments

Sanitized templates reproduce the main reference, diagnostic, and comparison
conditions:

- teacher-only top-K vanilla GKD;
- exact all-position decision-token restoration as a diagnostic intervention;
- a probability-matched non-tool placebo as the matched causal control;
- an identity-rerouted output-logit-gradient control that preserves the
  selected forward value and logit-gradient coefficients while changing the
  output coordinate;
- a student-aware support baseline formed by teacher/student top-K union;
- representative loss-level calibration with Soft Clamp;

Every template uses environment variables for model, data, output, and teacher
endpoint locations. No internal paths or service URLs are required. See
[experiments/README.md](experiments/README.md).

## Evaluation and results

Evaluation scripts cover APIGen-style call/response decisions, BFCL
single-turn and interactive diagnostics, When2Call, and Llama's native JSON
tool protocol. Public results are aggregate only; no dataset examples or model
responses are included.

- [Evaluation guide](evaluation/README.md)
- [Analysis guide](analysis/README.md)
- [Released result inventory](results/README.md)

## License

Project code is released under Apache-2.0, consistent with the included
ms-swift-derived files. Dataset and model licenses remain controlled by their
respective upstream providers.
