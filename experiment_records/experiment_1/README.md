# Experiment 1: few-shot configuration and example selection

The distribution directories contain recorded source-validation search summaries, available clustered-example predictions, random-example predictions, and retained training-example identities. `random_summary/` contains the recorded selection configuration and summaries. `figure_values/` contains the values behind the final manuscript's selection figure.

These records concern validation data. Random-example seeds describe example selection, not independent repetitions of a fixed test configuration. Some candidate settings have recorded summary scores but no per-sample prediction file in the adopted search directories; their absence is retained and reported by `verify_records.py`.
