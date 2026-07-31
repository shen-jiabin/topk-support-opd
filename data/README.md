# Data preparation

No dataset examples are redistributed in this repository. The scripts under
`preprocess/` convert separately obtained upstream datasets into the
conversation and evaluation formats used by the experiments.

The study uses:

- APIGen-MT for tool-call versus direct-response training and evaluation;
- BFCL v4 for single-turn and interactive tool-use diagnostics;
- When2Call for an additional call-decision evaluation.

For Llama-3.1, tool calls are rendered into native JSON text before assigning
the final training role expected by the OPD pipeline. The validation scripts
check role structure, non-empty supervised spans, and final serialization.

Use local input and output paths shown by each script's `--help`. Verify the
license and terms of every upstream dataset before downloading or processing
it.

