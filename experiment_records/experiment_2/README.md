# Experiment 2: classification and cross-dataset generalization

This folder contains the adopted final result records for Experiment 2 of the SA-MUD manuscript. Dataset inputs and method code are supplied in the main repository.

## Files

- `metrics_summary.csv`: one row per dataset, distribution, method, and classification model. This is the entry point for finding each prediction file.
- `predictions/`: standardized final per-sample predictions. The fields are `id`, `url`, `true`, and `pred`; label `1` means malicious and `0` means benign. These files contain valid predictions. Coverage and dropped inputs are stated in the summary.
- `original_records/`: the adopted final predictions in their retained original format, including original label formats and available batch-origin markers.
- `configurations/`: available configuration and configuration-selection records associated with adopted final results.
- `final_unresolved_input.json`: the actual recorded error for the final unresolved input, with the full prompt payload removed.
- `statistics/`: original paired inputs, protocol, pointwise intervals, raw p values, and the complete original Holm correction family. The additional family entries are dependencies of the displayed adjusted p values. These statistical inputs retain their original analysis population and must not be replaced with later rescued predictions.
- `figure_values/`: numerical tables behind the Experiment 2 figures. The filenames retain existing asset identifiers; `file_index.csv` gives the final manuscript figure mapping.
- `file_index.csv`: file meanings, final-manuscript locations, source-record references, and hashes. Source references identify historical record locations; they are not required relative paths in this folder.

## Field conventions

In `metrics_summary.csv`, `dataset`, `subset`, `scheme`, and `llm` identify the condition. `k` is the few-shot example count where applicable. `n_target`, `evaluated`, and `dropped` describe target coverage. `tp`, `tn`, `fp`, and `fn` are confusion counts. Fields ending in `_pct` are percentages; `predictions_file` is relative to this directory.

In statistical tables, fields such as `sa_metric`, `baseline_metric`, `delta`, `ci_low`, and `ci_high` use proportions; fields ending in `_pp` use percentage points. P values are probabilities. Preserve the original `pair_id` identifiers when joining the statistical tables; method display labels use Prompt-URL.

Final classification predictions include the adopted rescued outcomes where applicable. Fixed inputs of the original statistical family are kept separately so that the reported correction can be traced.

This export contains retained final records. It does not establish an average over independent repeated model runs: per-run prediction sets supporting that interpretation have not been identified in the current adopted register. No model calls or experiment reruns were performed to create this export.
