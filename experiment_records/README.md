# Final-manuscript experiment records

`experiment_1/` contains validation and training-example selection records. `experiment_2/` contains the adopted classification, transfer, and original paired-statistical records. `experiment_3/` contains the retained cache workloads, feedback replay, reduced-capacity feedback stress, and decision-resource measurements. The figure-value tables are placed with their corresponding experiment.

These folders contain final-manuscript records and the calculation dependencies needed to interpret them. Historical MWA/Kaggle experiments, unrelated trials, administrative logs, and response-only supplementary figure exports are excluded.

Run `python verify_records.py` from the repository root to check retained predictions, summaries, the original Holm adjustment, validation membership, and selected cache events. This does not call models or rerun experiments. The frozen statistical population and cache replay inputs retain their own experimental roles; later final predictions must not overwrite them.

The adopted classification register does not contain the per-run predictions needed to establish means over independent repeated model runs. Some validation settings have summary scores without per-sample records in the adopted directories. No source record establishing the new-dataset representation-length ratio has been identified in this export. These evidence boundaries are retained; missing experiments are not manufactured.
