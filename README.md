# Nepali Sentiment Models on an Unseen Dataset

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24757141.svg)](https://doi.org/10.5281/zenodo.24757141)

Code, splits, predictions and result tables for the paper *How Much Do Nepali Sentiment Models Lose on an Unseen Dataset? Evidence from Devanagari Tweets* (Bibek Subedi).

We train fourteen sentiment models (eight classical models on TF-IDF features, TextCNN and BiLSTM on fastText vectors, and four pretrained transformers: NepBERTa, XLM-R, MuRIL and IndicBERTv2) on three human labelled Nepali tweet datasets and test each model on the other two. We also run a blind label check in which four readers label 100 test tweets without seeing the dataset labels.

## Datasets

| Name | Source | Topic |
|---|---|---|
| nepcov | NepCOV19Tweets (Sitaula et al., 2021), Kaggle `mathew11111/nepcov19tweets` | COVID-19 tweets |
| nepsee | NEPSEE (Baral et al., 2026), arXiv:2610.19190 | Sentences from tweets by Nepali public figures |
| nepelec | Pokharel (2024), Master's dissertation, Tribhuvan University; Kaggle `durgapokharel/sentiment-of-election-based-nepali-tweets` | Tweets about the 2022 Nepali elections |

**No tweet text is in this repository.** The tweets are posts by people who did not agree to their reuse beyond the original datasets, and NepCOV19Tweets names no licence for its data. Get the original files from their sources and place them as listed in `data/README.md`; the code then rebuilds the cleaned text and the same splits.

## What is here

| Path | Contents |
|---|---|
| `src/nepsent/` | Cleaning, splits, features, models, evaluation and shift measures |
| `scripts/` | Dataset build, training runs, tables, figures and the checks reported in the paper |
| `notebooks/` | EDA, overlap and deduplication, model runs, shift analysis, error analysis and the label check (outputs that showed tweet text were removed) |
| `configs/` | Paths, seeds, tuning grids, deep model and transformer settings (including Hugging Face model revisions) |
| `data/splits/` | Tweet id, date, dataset label and split (train, validation, test) for every row used; no text |
| `results/predictions/` | Test set predictions of every run, by tweet id |
| `results/tables/` | Every table in the paper and the extra tables it refers to, including reader labels of the label check by tweet id |
| `results/logs/` | Dataset build log (row counts after each cleaning step), tuning results and run logs |
| `results/pilot/` | Transformer runs without the minimum epoch rule (kept for comparison) |
| `docs/` | The label check guideline given to readers, the language model prompt and detailed label check results |
| `figures/` | Figures in the paper and further diagnostic plots |
| `tests/` | Unit tests and leakage checks |

## Running

Python 3.10 or 3.11.

```
pip install -r requirements.txt
pip install -e .
python scripts/build_datasets.py
```

Then run notebook 02 to remove overlap between datasets, cap nepelec and write the splits, and compare the result with `data/splits/`. Classical models run on a CPU (`scripts/run_classical.py`); the deep models and transformers were run on a GPU (`scripts/run_deep.py`, `scripts/run_transformers.py`, and the `*_gpu.ipynb` notebooks). `scripts/make_tables.py` and `scripts/make_figures.py` rebuild the tables and figures from the saved predictions.

nepelec tweet ids in the source files were rounded by a spreadsheet program, so they do not identify single tweets on the platform; within this repository they identify rows of the source files.

## How to cite

If you use the code, splits or reader labels, please cite this archive:

> Subedi, B. (2026). *BibekSubediCR7/nepali-sentiment-dataset-shift: Initial research release* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24757141

```bibtex
@software{subedi_2026_nepali_shift,
  author    = {Subedi, Bibek},
  title     = {BibekSubediCR7/nepali-sentiment-dataset-shift: Initial research release},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24757141},
  url       = {https://doi.org/10.5281/zenodo.24757141}
}
```

Please also cite the original datasets (Sitaula et al., 2021; Baral et al., 2026; Pokharel, 2024). The citation for the paper will be added here once it has an arXiv identifier.

## Licence

Code: MIT (see `LICENSE`). Reader labels from the label check and the split assignments: CC BY 4.0. Dataset labels in `data/splits/` and `results/` remain under the terms of the original releases: NEPSEE MIT, the election tweets Apache 2.0, and NepCOV19Tweets with no named licence (cite Sitaula et al., 2021).

## Use of language models

One reader in the label check was a language model (Claude Fable 5.2, used inside Microsoft Excel); its prompt is in `docs/llm_annotation_prompts.md` and its labels are kept apart from the human labels. Claude models also helped write the code. The author checked all code and its outputs.
