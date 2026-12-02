# Data

The raw files are not included. Download them from their sources and put them here:

| Name | Source | Licence | Path |
|---|---|---|---|
| nepcov | NepCOV19Tweets (Sitaula et al., 2021), Kaggle `mathew11111/nepcov19tweets`, version 1 | No licence named; the release asks for a citation of the paper | `data/raw/nepcov/covid19_tweeter_dataset.csv` |
| nepsee | NEPSEE (Baral et al., 2026), Nyvora-Vision-Labs on GitHub and Kaggle `itzgauurab/nepsee-nepali-sentiment-analysis-benchmark` | MIT | `data/raw/nepsee/nepsee_sentiment.csv` |
| nepelec | Pokharel (2024), Kaggle `durgapokharel/sentiment-of-election-based-nepali-tweets`, version 2 | Apache 2.0 | `data/raw/nepelec/Label/*.xlsx` and `data/raw/nepelec/unique_tweets.xlsx` |

Only the tweet id, text, label, date, language and retweet fields are read. `unique_tweets.xlsx` also holds user names, bios and locations; the code never reads them.

`python scripts/build_datasets.py` writes the cleaned datasets to `data/interim/`, and notebook 02 removes overlap between datasets, caps nepelec and writes `data/splits/`.

`data/splits/` here holds, for every row used, the tweet id, date, dataset label, split and number of tokens after cleaning, without text. Dataset labels are as mapped to negative, neutral and positive (nepcov −1/0/1; nepelec 2/0/1, label 3 dropped; nepsee as named). The `id` column is the dataset name followed by the tweet id (nepelec), the tweet id and sentence number (nepsee), or the row number in the source file (nepcov).
