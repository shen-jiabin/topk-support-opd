# Evaluation

`single_turn/` contains the common inference client and metrics for
APIGen-style decisions, BFCL single-turn accuracy, and When2Call.

`bfcl_multiturn/` contains the interactive harness and aggregate loop,
required-call, no-call, and strict task metrics. It does not contain BFCL
examples or model rollouts.

`llama31/` uses the Llama-native JSON protocol and normalizes its outputs
into the same aggregate schema used by the Qwen experiments.

Inference launch scripts are templates. Set local model, input, output, port,
and GPU parameters explicitly. Aggregate results can be regenerated from local
model outputs; prompt-level outputs are intentionally not part of this public
artifact.

