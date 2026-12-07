# Figures

Experiment-result figures of the revised manuscript and the response letter. These files are the exact artifacts referenced by the LaTeX sources: they are typeset outputs, not raw data. The numerical values behind each panel are retained under `experiment_records/`.

Only figures that report measured results are included. Diagrams that illustrate the method or the flow of operations — the system architecture, the CBF query, insertion and deletion schematics, and the prompt-construction schematics — are not experiment results and are not part of this directory.

## Manuscript experiment figures

| File | Figure in manuscript | Content |
|---|---|---|
| `manuscript/fig08_selection_strategy.pdf` | Fig. 6 | Demonstration-selection strategy, validation scores per metric |
| `manuscript/fig10_phreshphish_classification.pdf` | Fig. 7 | Classification results on PhreshPhish |
| `manuscript/fig11_paired_f1_statistics.pdf` | Fig. 8 | Paired F1 differences with bootstrap intervals |
| `manuscript/fig12_classification_backbones.pdf` | Fig. 9 | Alternative classification backbones |
| `manuscript/fig13_cross_dataset_transfer.pdf` | Fig. 10 | Transfer to CompPhish |
| `manuscript/fig15_repeat_rate_sensitivity.pdf` | Fig. 11 | Repeat-rate sensitivity of calls and tokens |
| `manuscript/fig16_cache_feedback.pdf` | Fig. 12 | Decision cache and feedback |
| `manuscript/fig17_latency_and_resources.pdf` | Fig. 13 | Decision latency and resource use |

File-name numbers follow the internal plotting order and differ from the manuscript numbering because figures for the superseded MWA and Kaggle datasets were removed during revision.

## Response-only experiment figure

| File | Content |
|---|---|
| `response_only/supp_query_stream_replay.pdf` | Fixed-prediction query-stream replay over five seeds; the manuscript has no replay appendix |

## Not included

- Method and flow schematics: `fig01_architecture.png`, `fig02_cbf_query.png`, `fig03_prompt_updated.png`, `fig04_cbf_insert.png`, `fig05_cbf_delete.png`, `fig_prompt_schematic.png`. These illustrate the design rather than report measurements.
- Superseded datasets: `fig06_mwa_k.pdf`, `fig07_kaggle_k.pdf`, `fig09_mwa_kaggle_classification.pdf`. MWA and Kaggle are not part of the revised evaluation.
- `fig14_filter_cooperation.pdf`: referenced by neither the manuscript nor the response letter.
