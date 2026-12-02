# Main label check on raw text: detailed results

100 two class test tweets (50 nepcov, 50 nepelec, seed 2), shown as written with links removed. Gold labels are positive or negative only; readers could also choose neutral. Readers worked blind, each in their own order:

- **LLM**: Claude Fable 5.2 in Excel
- **Reader 1**: the first author
- **Reader 2**: a Nepali speaker outside the project
- **Reader 3**: also a Nepali speaker outside the project. This reader was added after sections 1 to 6 below were written and is reported in section 7; the pass mark verdict uses the first three readers, as planned.

Source: `results/tables/rawcheck_*.csv` and `rawcheck_key.csv`; notebook 07, section 8.

"Opposite" means the reader chose positive where gold is negative, or the reverse. "Neutral" means the reader saw no sentiment in a tweet the dataset labels polar.

## 1. Each reader against the gold label

| Reader | Dataset | Agrees with gold | Neutral | Opposite |
|---|---|---|---|---|
| LLM | nepcov | 33 (66%) | 11 (22%) | 6 (12%) |
| LLM | nepelec | 28 (56%) | 11 (22%) | 11 (22%) |
| LLM | both | 61 | 22 | 17 |
| Reader 1 | nepcov | **44 (88%)** | 2 (4%) | 4 (8%) |
| Reader 1 | nepelec | 27 (54%) | 11 (22%) | 12 (24%) |
| Reader 1 | both | **71** | 13 | 16 |
| Reader 2 | nepcov | 42 (84%) | 3 (6%) | 5 (10%) |
| Reader 2 | nepelec | 25 (50%) | 9 (18%) | 16 (32%) |
| Reader 2 | both | 67 | 12 | 21 |

- **Agrees with gold most often:** Reader 1 (71 of 100), then Reader 2 (67), then the LLM (61).
- **Calls neutral most often:** the LLM (22 tweets, against 12 and 13 for the humans). Most of the LLM's lower agreement comes from this: it calls 11 nepcov tweets neutral that the humans mostly see as positive.
- **Most opposite labels:** Reader 2 on nepelec (16 of 50).
- **All three readers** agree with gold far less on nepelec (50 to 56%) than on nepcov (66 to 88%).

## 2. Where each reader's labels go (rows: gold, columns: reader)

**nepcov**

| Gold | LLM neg / neu / pos | Reader 1 neg / neu / pos | Reader 2 neg / neu / pos |
|---|---|---|---|
| negative (24) | 23 / 0 / 1 | 22 / 1 / 1 | 22 / 0 / 2 |
| positive (26) | 5 / **11** / 10 | 3 / 1 / 22 | 3 / 3 / 20 |

**nepelec**

| Gold | LLM neg / neu / pos | Reader 1 neg / neu / pos | Reader 2 neg / neu / pos |
|---|---|---|---|
| negative (18) | 14 / 3 / 1 | 12 / 4 / 2 | 13 / 2 / 3 |
| positive (32) | **10** / 8 / 14 | **10** / 7 / 15 | **13** / 7 / 12 |

- **Gold negatives hold up well.** Every reader agrees on 22 to 23 of the 24 nepcov negatives and 12 to 14 of the 18 nepelec negatives.
- **nepelec gold positives are the problem.** Of its 32 gold positives, the readers agree on only 12 to 15. They call 10 to 13 of them negative and 7 to 8 neutral.

## 3. Kappa (agreement between readers, corrected for chance)

| Pair | Same label (of 100) | Cohen's kappa | nepcov | nepelec |
|---|---|---|---|---|
| Reader 1 vs Reader 2 | 77 | **0.61** | 0.67 | 0.56 |
| LLM vs Reader 1 | 71 | 0.53 | 0.54 | 0.53 |
| LLM vs Reader 2 | 68 | 0.48 | 0.51 | 0.45 |
| **All three (Fleiss)** | 58 all agree | **0.54** | 0.56 | 0.51 |

- **The two humans agree with each other more** than either agrees with the LLM.
- **Pass mark:** Fleiss 0.54 is in the 0.4 to 0.6 band, so the check is usable, with a caveat.

**What the disagreements are**

| Pair | Both polar but opposite | One neutral, the other polar | Both neutral |
|---|---|---|---|
| Reader 1 vs Reader 2 | 10 | 13 | 6 |
| LLM vs Reader 1 | 6 | 23 | 6 |
| LLM vs Reader 2 | 12 | 20 | 7 |

- **The LLM disagrees with the humans mostly about neutral.** Of the 22 tweets the LLM calls neutral, Reader 1 calls 13 positive and Reader 2 calls 12 positive.
- **The two humans disagree less about neutral** (13 tweets) but flip polarity on 10.

**Odd one out** (the other two agree, this reader differs): LLM 19 times, Reader 1 10 times, Reader 2 13 times.

## 4. The label at least two readers chose (reference label)

No tweet got three different labels, so every tweet has a reference label: 49 negative, 38 positive, 13 neutral.

| Dataset | Agrees with gold | Neutral | Opposite | Pass mark |
|---|---|---|---|---|
| nepcov | 43 | 4 (8%) | 3 (6%, CI 2 to 16%) | Fine (under 10%) |
| nepelec | 30 | 9 (18%) | 11 (22%, CI 13 to 35%) | **Over 20%: low agreement** |

- **10 of nepelec's 11 opposite tweets** are gold positive read as negative.

## 5. How many readers give the gold label

| Readers giving gold | nepcov | nepelec | Total |
|---|---|---|---|
| All 3 | 29 | 15 | 44 |
| 2 | 14 | 15 | 29 |
| 1 | 4 | 5 | 9 |
| None | 3 | **15** | 18 |

- **All three readers give the same label on 58 tweets:**
  - 44 of these match gold
  - 11 are opposite to gold (2 nepcov, 9 nepelec)
  - 3 are neutral
- **When all three readers agree with each other** and still differ from gold, the label is the likely problem. This happens for 9 nepelec tweets and 2 nepcov tweets.
- **Both humans label 12 tweets opposite to gold** (2 nepcov, 10 nepelec). The LLM agrees with them on 11.

## 6. Summary

- The readers are consistent enough for the check to count (Fleiss 0.54). The humans agree with each other best (0.61).
- nepcov's labels hold up: the humans agree with gold on 84 to 88%, and only 6% of the reference labels are opposite.
- nepelec's labels do not: 22% of the reference labels are opposite, almost all of them gold positives that readers see as negative. For 15 of its 50 tweets, no reader gives the gold label.
- The LLM differs from the humans mainly by calling more tweets neutral, not by flipping polarity.

## 7. Fourth reader (Reader 3, added after the verdict)

**Against the gold label**

| Dataset | Agrees with gold | Neutral | Opposite |
|---|---|---|---|
| nepcov | 39 (78%) | 6 | 5 (10%) |
| nepelec | 34 (68%) | 6 | 10 (20%) |
| both | 73 | 12 | 15 |

| Gold | nepcov neg / neu / pos | nepelec neg / neu / pos |
|---|---|---|
| negative | 20 / 2 / 2 | 14 / 1 / 3 |
| positive | 3 / 4 / 19 | 7 / 5 / 20 |

- Reader 3 agrees with the nepelec gold label more often than the other readers (34 of 50, against 25 to 28). This reader still reads 7 of its 32 gold positives as negative.

**Agreement with the others**

| Pair | Same label | Cohen's kappa | Opposite polarity |
|---|---|---|---|
| Reader 3 vs LLM | 75 | **0.60** | 7 |
| Reader 3 vs Reader 1 | 73 | 0.55 | 8 |
| Reader 3 vs Reader 2 | 72 | 0.53 | 12 |

| Fleiss kappa | All | nepcov | nepelec |
|---|---|---|---|
| Three readers (pass mark) | 0.54 | 0.56 | 0.51 |
| Four readers | 0.55 | 0.58 | 0.52 |
| Three humans | 0.57 | 0.66 | 0.48 |

- Reader 3 agrees most with the LLM, so "the humans agree more with each other than with the LLM" holds only for Readers 1 and 2.
- Four of this reader's notes say "sarcasm" on tweets this reader labelled positive. On two of them the others also chose positive; on the other two they chose negative or neutral. The rules say sarcasm is labelled by what the writer means. These labels are used as given.

**Label at least 3 of 4 readers chose**

| Dataset | Agrees with gold | Neutral | Opposite | 2 to 2 tie |
|---|---|---|---|---|
| nepcov | 38 | 2 | 2 (4%, CI 1 to 13%) | 8 |
| nepelec | 26 | 4 | 10 (20%, CI 11 to 33%) | 10 |

- **All four readers give the same label to 53 tweets.** For 9 of them (7 nepelec, 2 nepcov) that shared label is opposite to gold.

**What changes:** nothing in the verdict. nepcov stays fine (4 to 6% opposite). nepelec sits at about the 20% mark (20% with four readers, 22% with the planned three, 24% with the three humans), and almost all of it is gold positives read as negative.


## 8. All four readers compared: humans, the LLM, and each reader against the rest

Readers: LLM, Reader 1 (first author), Reader 2, Reader 3 (added after the verdict).

**How often each reader uses each label**

| Label | LLM | Reader 1 | Reader 2 | Reader 3 | Gold |
|---|---|---|---|---|---|
| negative | 52 | 47 | 51 | 44 | 42 |
| neutral | **22** | 13 | 12 | 12 | 0 |
| positive | 26 | 40 | 37 | 44 | 58 |

Every reader uses positive far less than the gold labels do (26 to 44 against 58). The LLM uses it least, and uses neutral almost twice as often as any human.

**Cohen's kappa for every pair**

| Pair | All | nepcov | nepelec | Same label |
|---|---|---|---|---|
| Reader 1 vs Reader 2 | **0.61** | 0.67 | 0.56 | 77 |
| LLM vs Reader 3 | 0.60 | 0.52 | **0.69** | 75 |
| Reader 1 vs Reader 3 | 0.55 | 0.58 | 0.53 | 73 |
| LLM vs Reader 1 | 0.53 | 0.54 | 0.53 | 71 |
| Reader 2 vs Reader 3 | 0.53 | **0.72** | **0.36** | 72 |
| LLM vs Reader 2 | 0.48 | 0.51 | 0.45 | 68 |
| **Mean, human vs human** | **0.57** | | | |
| **Mean, LLM vs human** | **0.54** | | | |

- The LLM is almost as close to the humans (0.54) as the humans are to each other (0.57).
- Reader 2 and Reader 3 agree very well on nepcov (0.72) but poorly on nepelec (0.36). nepelec is where people differ most.

**Fleiss kappa for groups of readers**

| Group | All | nepcov | nepelec |
|---|---|---|---|
| All four | 0.55 | 0.58 | 0.52 |
| Three humans, no LLM | **0.57** | **0.66** | 0.48 |
| LLM, Reader 1, Reader 2 (the planned check) | 0.54 | 0.56 | 0.51 |
| LLM, Reader 1, Reader 3 | 0.56 | 0.54 | **0.58** |
| LLM, Reader 2, Reader 3 | 0.54 | 0.58 | 0.50 |

- Every group falls between 0.54 and 0.57, so the result does not depend on which readers are counted.
- Without the LLM, the humans agree better on nepcov (0.66) but worse on nepelec (0.48).

**Each reader against the majority of the other three**

| Reader | Others have a majority on | Reader matches it | Kappa | Opposite polarity |
|---|---|---|---|---|
| Reader 1 | 95 | 75 (79%) | **0.64** | 6 |
| Reader 3 | 100 | 77 (77%) | 0.62 | 8 |
| Reader 2 | 97 | 74 (76%) | 0.60 | **11** |
| LLM | 98 | 73 (74%) | 0.59 | 7 |

- All four readers sit close together (74 to 79%). The LLM is the furthest from the group, but only slightly.
- Reader 2 flips polarity against the group most often (11 times).

**How the LLM differs from the humans**

| Compared with | One says neutral, the other polar | LLM neutral, human polar | Human neutral, LLM polar | Opposite polarity |
|---|---|---|---|---|
| Reader 1 | 23 | 16 | 7 | 6 |
| Reader 2 | 20 | 15 | 5 | 12 |
| Reader 3 | 18 | 14 | 4 | 7 |

| Between humans | One says neutral, the other polar | Opposite polarity |
|---|---|---|
| Reader 1 vs Reader 2 | 13 | 10 |
| Reader 1 vs Reader 3 | 19 | 8 |
| Reader 2 vs Reader 3 | 16 | 12 |

- **The LLM's difference is neutral, not polarity.** It calls a tweet neutral where a human gives a polarity 14 to 16 times per human, but the reverse happens only 4 to 7 times.
- **On polarity, the LLM flips against the humans about as often as the humans flip against each other** (6 to 12 against 8 to 12).
- **All three humans agree, and the LLM differs, on 9 tweets.** In 8 of them the humans said positive and the LLM said neutral; in 1 the LLM said negative.
- **One reader alone against the other three:** Reader 1 on 7 tweets, Reader 2 on 8, Reader 3 on 5. Section 5 has the LLM alone on 9.

**LLM against the human majority (at least 2 of 3 humans)**

| LLM label | Human majority negative | Human majority neutral | Human majority positive |
|---|---|---|---|
| negative | 44 | 2 | 5 |
| neutral | 2 | 6 | **13** |
| positive | 2 | 1 | 23 |

A human majority exists on 98 tweets. The LLM matches it on 73 (kappa 0.59). Of its 25 misses, 13 are tweets the humans call positive and the LLM calls neutral.

**Opposite to gold, by reader set**

| Reader set | nepcov opposite | nepelec opposite | nepcov agree | nepelec agree |
|---|---|---|---|---|
| LLM alone | 6 (12%) | 11 (22%) | 33 | 28 |
| Reader 1 alone | 4 (8%) | 12 (24%) | **44** | 27 |
| Reader 2 alone | 5 (10%) | 16 (32%) | 42 | 25 |
| Reader 3 alone | 5 (10%) | 10 (20%) | 39 | **34** |
| Three humans, 2 of 3 | 3 (6%) | 12 (24%) | 44 | 30 |
| Planned three, 2 of 3 | 3 (6%) | 11 (22%) | 43 | 30 |
| All four, 3 of 4 | 2 (4%) | 10 (20%) | 38 | 26 |

- **nepelec is 20 to 32% opposite whichever reader or group is used,** and **nepcov 4 to 12%**. The conclusion does not depend on the LLM: the humans alone give 24% for nepelec.
- **Combining readers lowers the nepcov rate** (4 to 6%) **but not the nepelec rate** (20 to 24%). The nepelec errors are tweets most readers agree on, not one reader's noise.

**Summary**
- The humans and the LLM agree about equally well; the humans agree slightly more among themselves (0.57 against 0.54).
- The LLM's one clear difference is neutral. It calls about 10 more tweets neutral than any human, mostly tweets the humans read as positive. On polarity it is no worse than a human.
- Each human has a style: Reader 1 is closest to the group, Reader 2 flips polarity most, and Reader 3 agrees most with the nepelec gold label.
- The finding about nepelec (about a fifth of its labels opposite, almost all of them gold positives) holds for every reader and every combination, with or without the LLM.
