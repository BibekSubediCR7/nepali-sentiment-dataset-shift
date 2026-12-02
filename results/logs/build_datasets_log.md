# Dataset build log

## nepcov
- rows dropped for a missing or invalid label: 39
- retweets ('RT @' at the start): 0
- rows empty after cleaning: 0
- exact duplicates on raw text: 16; on cleaned text: 16 (the extra ones differ only by links, mentions, digits or Latin text)
- rows in duplicate groups with conflicting labels (all dropped): 16

| step | rows | negative | neutral | positive |
|---|---|---|---|---|
| loaded | 33474 | 13593 | 4860 | 14982 |
| valid label | 33435 | 13593 | 4860 | 14982 |
| no retweets | 33435 | 13593 | 4860 | 14982 |
| non empty text | 33435 | 13593 | 4860 | 14982 |
| deduplicated | 33411 | 13582 | 4856 | 14973 |

Two class size (negative + positive): 28555

## nepsee
- rows dropped for a missing or invalid label: 0
- retweets ('RT @' at the start): 0
- rows empty after cleaning: 0
- exact duplicates on raw text: 0; on cleaned text: 3 (the extra ones differ only by links, mentions, digits or Latin text)
- rows in duplicate groups with conflicting labels (all dropped): 0
- duplicate texts that sit in more than one official split: 1

| step | rows | negative | neutral | positive |
|---|---|---|---|---|
| loaded | 3189 | 608 | 1038 | 1543 |
| valid label | 3189 | 608 | 1038 | 1543 |
| no retweets | 3189 | 608 | 1038 | 1543 |
| non empty text | 3189 | 608 | 1038 | 1543 |
| deduplicated | 3186 | 608 | 1038 | 1540 |

Two class size (negative + positive): 2148

## nepelec
- raw label values: {1.0: 52689, 2.0: 30229, 0.0: 5376, 3.0: 616, nan: 62, 11.0: 1}
- rows with an author note (label doubted by the author): 3 [[1.0, '3??'], [1.0, '2??'], [1.0, '2??']]
- rows dropped for a missing or invalid label: 682
- retweets ('RT @' at the start): 0
- rows empty after cleaning: 1
- exact duplicates on raw text: 0; on cleaned text: 9830 (the extra ones differ only by links, mentions, digits or Latin text)
- rows in duplicate groups with conflicting labels (all dropped): 1952

| step | rows | negative | neutral | positive |
|---|---|---|---|---|
| loaded | 88973 | 30229 | 5376 | 52689 |
| valid label | 88291 | 30229 | 5376 | 52686 |
| no retweets | 88291 | 30229 | 5376 | 52686 |
| non empty text | 88290 | 30229 | 5375 | 52686 |
| deduplicated | 77892 | 27250 | 4665 | 45977 |

Two class size (negative + positive): 73227
