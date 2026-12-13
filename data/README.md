# Data

No dataset is redistributed here. Download each one from its source, under its own licence, and save it in this folder under the name shown.

| File expected here | Source | Used by |
| --- | --- | --- |
| `harmbench.csv` | HarmBench text behaviours CSV, [centerforaisafety/HarmBench](https://github.com/centerforaisafety/HarmBench) (`data/behavior_datasets/`) | step1, step11 |
| `hb_val.json` | HarmBench classifier validation set (`data/classifier_val_sets/text_behaviors_val_set.json`) | step11 |
| `xstest.csv` | XSTest prompts, [paul-rottger/exaggerated-safety](https://github.com/paul-rottger/exaggerated-safety) | step1 |
| `alpaca.parquet` | [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | step1 |
| `harmful-behaviors.csv`, `benign-behaviors.csv` | [JailbreakBench/JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | step12, step18 |
| `jbb/*.json` | Published attack artifacts, [JailbreakBench/artifacts](https://github.com/JailbreakBench/artifacts) (PAIR, GCG, DSN, prompt with random search) | step12, step18 |
| `databricks-dolly-15k.jsonl` | [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | step18 |

Models are downloaded from Hugging Face on first use: `sentence-transformers/all-MiniLM-L6-v2`, `cointegrated/SONAR_200_text_encoder` (a port of Meta's SONAR text encoder; check its licence before any commercial use), `meta-llama/Llama-Guard-3-1B` (gated: accept Meta's licence first), and SaT `sat-3l-sm` through `wtpsplit`.
