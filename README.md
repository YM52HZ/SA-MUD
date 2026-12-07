# SA-MUD

This package provides the current method implementations, selected PhreshPhish and CompPhish inputs, dataset partitions, training question/answer examples, English non-example prompt references, and retained final-manuscript experiment records.

## Files

- `data/phreshphish/{balanced,imbalanced}/index.csv`: source identities, URLs, dataset labels, and partition metadata. `split_train.txt`, `split_val.txt`, and `split_test.txt` identify the input partitions.
- `data/phreshphish/{balanced,imbalanced}/text/`: processed LLM-S webpage fragments. These are processed inputs, not original full HTML snapshots.
- `data/phreshphish/{balanced,imbalanced}/keywords.csv`: URL and keyword inputs with dataset labels. `tfidf_vocabulary.csv`, where supplied, contains the training vocabulary and IDF weights.
- `data/compphish/target_index.csv` and `inputs.jsonl`: external target identities, dataset labels, distributions, and processed webpage inputs. The `label` fields are dataset annotations, not model predictions.
- `fewshot_examples/`: training question/answer examples illustrating demonstration formatting. They are not an inference log or a mapping of model settings to results.
- `scripts/exp/`: data preparation, LLM-S extraction, LLM-A classification, clustering-based demonstration construction, configuration search, Prompt-URL keyword processing, and random-example selection implementations.
- `code/baseline/`: URL-only deepBF and Texception implementations.
- `code/counting_bloom_cache.py`: counting Bloom filter and decision-cache operations.
- `prompt_examples/`: English reference examples of LLM-A non-example instructions.
- `experiment_records/`: final-manuscript selection, classification, transfer, statistical, cache, feedback, and resource records, organized by experiment. Each experiment has its own file guide.
- `figures/`: experiment-result figures of the revised manuscript (8 figures) and the response letter (1 figure), with a file-to-figure mapping in `figures/README.md`. Method schematics, figures of the superseded MWA and Kaggle datasets, and figures referenced by neither document are excluded.
- `verify_records.py`: offline checks of retained results without new model calls or training.
- `verify_inputs.py`: checks input coverage, partition separation, training-example membership, and source/target exact-URL exclusion. It does not evaluate model performance or call a model.

## Non-example prompt references

We provide several examples of LLM-A non-example prompts in English, for reference only:

- `prompt_examples/example_01_basic.txt`: URL and HTML classification instructions; used in Experiments 1, 2, and 3 for the SA-MUD components identified in the file.
- `prompt_examples/example_02_definition.txt`: a phishing definition and a keyword-based question template; used in Experiment 2 for Prompt-URL classification and Experiment 3 for its resource measurements.
- `prompt_examples/example_03_contextual.txt`: contextual phishing judgment principles and an output template; used in Experiment 2 for the Qwen conditions.

The participation scope is also documented in `prompt_examples/README.md`. These examples are based on prompts used in this project. Different models and datasets may require different prompts; adapt and validate the instructions for the intended setting. Placeholders show where training demonstrations and an unlabeled query can be inserted.

LLM-A non-example instruction fields in the code are intentionally empty. Fill the marked fields before making new classification calls and keep the input structure and expected label format consistent with the selected runner. The code retains LLM-S HTML extraction prompts and few-shot construction logic.

## Use

Publication copies redact embedded third-party service credentials from webpage fragments. Sample URLs are kept verbatim as part of sample identity, including expired presigned parameters captured in the original pages. Retained predictions and numerical results come from the original frozen inputs, which are preserved locally.

Run `python verify_inputs.py` to check the packaged inputs and `python verify_records.py` to check the retained results. Both use the Python standard library and run from this directory without model calls or training.

New model runs require the dependencies imported by the selected script, such as NumPy, pandas, scikit-learn, PyTorch, sentence-transformers, requests, Beautiful Soup, jieba, lxml, or DuckDB. Configure model endpoints, environment variables, model paths, and input/output paths for your environment. `.env.example` contains empty environment-variable names; scripts do not all load that file automatically.

The data cover the selected experiment inputs, not the complete original public corpora. Original full HTML snapshots are not bundled; raw-HTML extraction or new Prompt-URL keyword preparation requires obtaining the source HTML. The original deepBF instance weights are not included. Training labels are used for demonstrations; validation data are used for configuration choice; test labels are reserved for scoring after prediction. Runtime predictions do not become new labeled demonstrations.

Final-manuscript results and their required recorded inputs are included under `experiment_records/`. Unrelated historical experiments and administrative records are excluded. New runs may generate their own outputs.

## License

Released under the MIT License; see `LICENSE`. The retained predictions, figures, and numerical results are provided for verification of the published study. The MIT License covers this package's own code and documentation only: the PhreshPhish and CompPhish corpora, and the baseline implementations they derive from, remain subject to their original terms and are redistributed here only as the processed inputs needed to reproduce the reported results.

Repository: https://github.com/YM52HZ/SA-MUD
