# Experiment 3: system-level evaluation

- `cache/live/`: retained online API workloads, configurations, event and round records, requests, usage, and classification decisions.
- `cache/feedback_replay/`: complete feedback-workload conditions retained for access-sequence sensitivity analysis using fixed predictions.
- `cache/feedback_stress_6000/`: the corresponding complete feedback-workload conditions at reduced filter capacity.
- `cache/query_streams/`: actual query orders for the retained conditions.
- `cache/fixed_prediction_inputs/`: the predictions frozen when these cache experiments were run. They are replay inputs and must not be replaced with the later adopted classification results from Experiment 2.
- `resources/`: recorded timing protocol, measurement environment, LLM request timings and usage, CNN per-sample timings, and CBF operation measurements.
- `figure_values/`: numerical values behind the final manuscript's repeat-query, feedback, and resource figures.

Replay and stress exports retain the complete feedback group, rather than selecting conditions by their outcome. Additional repeat-rate replay extensions outside the final manuscript discussion are not included. Replay seeds describe query access, not new model inference runs. Resource measurements use their original timing batches; deepBF resource measurements use a separate trained instance from the reported classification instance. LLM measurements exclude crawling and LLM-S extraction.
