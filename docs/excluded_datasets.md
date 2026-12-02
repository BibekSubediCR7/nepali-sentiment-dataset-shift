# Datasets not used

Other Devanagari Nepali sentiment datasets were considered and left out:

| Dataset | Reason |
|---|---|
| Nepali Sentiment Analysis, Kaggle `aayamoza/nepali-sentiment-analysis` (Oza, 2023) | Built by combining Kaggle datasets, mostly NepCOV19Tweets, so it overlaps with nepcov. |
| NAET (Rauniyar et al., 2023) | The public release has tweet ids only, no text. |
| NepSA (Singh et al., 2020) | Aspect level labels; class 0 is "positive or neutral"; separate mild and extreme codes for profanity and violence; low reported agreement; lemmatized text. |
| Sentiment Analysis Nepali Dataset, Kaggle `sameerwagle/sentimentanalysisnepalidataset` (Wagle, 2025) | Labels assigned by a language model; the source of the texts is not documented. |
| NepEMO (Sitoula et al., 2025) | Most posts are in English. |

Romanized Nepali and Nepali English mixed datasets, and sets merged from existing ones, were also left out, since all three datasets used here are in Devanagari.
