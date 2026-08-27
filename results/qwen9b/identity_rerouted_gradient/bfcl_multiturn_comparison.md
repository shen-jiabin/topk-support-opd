# BFCL Multi-Turn Loop Metric Comparison

| run | task_count | turn_count | avg_tool_calls_per_task | avg_tool_calls_per_turn | loop_rate@3 | loop_rate@5 | max_step_hit_rate | repeat_same_tool_call_rate | invalid_tool_call_rate | final_answer_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| gkd_identity_rerouted_seed42_full | 800 | 3136 | 4.8175 | 1.2290 | 0.0985 | 0.0475 | 0.0472 | 0.1181 | 0.0118 | 0.8868 |
| gkd_identity_rerouted_seed44_full | 800 | 3136 | 4.4912 | 1.1457 | 0.1020 | 0.0430 | 0.0430 | 0.0891 | 0.0071 | 0.9037 |
| gkd_identity_rerouted_seed60_full | 800 | 3136 | 7.9075 | 2.0172 | 0.2730 | 0.2248 | 0.2248 | 0.3062 | 0.0200 | 0.6747 |
