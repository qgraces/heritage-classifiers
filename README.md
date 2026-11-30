# Classifier use in two Mandarin–English heritage children and a monolingual child

Data and code for "Classifier Use in Two Mandarin–English Heritage Children and a Monolingual Child: A Longitudinal
Descriptive Case Study". The recordings are in CHILDES (Child Heritage Chinese Corpus: Avia, Luna; Zhou3 Corpus:
XueXue).

## Files

- `analysis.R`: Tables 1–3 and the other numbers in the text
- `mlu_analysis.R`: MLU by year of age, 个 share by MLU band, and MLU-matched comparisons (Table 4)
- `figures.R`: Figures 1 and 2, saved to `figures/`
- `data/children_tokens.csv`: 3,289 classifier tokens from Avia (1,016), Luna (1,228) and XueXue (1,045)
- `data/mothers_tokens.csv`: 909 classifier tokens from their mothers (234, 71 and 604)
- `data/mlu_by_month.csv`: mean length of utterance in morphemes for each child and month (CLAN MLU on the %mor tier).
  It is blank for Avia at 45 months, a month with no classifier tokens.
- `data/nouns_in_paper.csv`: nouns used with both 个 and a specific classifier (`use` = `alternation`), and the nouns
  Avia used with 只, 本 and 条 (`use` = `specific_classifier_pairing`), compiled from the transcripts

## Running the code

Written in R 4.6.1. Install the packages once:

```r
install.packages(c("dplyr", "tidyr", "stringr", "ggplot2"))
```

Set the working directory to this folder. In RStudio, run the scripts line by line or with
`source("analysis.R", echo = TRUE, max.deparse.length = Inf)`. Results print to the console. Each script sets a random
seed, so running a whole script from the top gives the same bootstrap intervals each time.

## Token data columns

| Column | Meaning |
|---|---|
| `speaker` | Child or mother |
| `session` | Transcript file; the unit resampled in the bootstrap |
| `age_months` | Child's age in months at the session (2;6 = 30) |
| `utterance` | Utterance as transcribed (CHAT conventions) |
| `classifier` | The classifier produced |
| `classifier_type` | `general` (个) or `specific` (any other classifier) |
| `misselection` | `yes` or `no` for specific classifiers (unsuitable for the noun or not); blank for 个 |
| `noun_status` | `overt` or `omitted` |
| `construction` | `DEM+CL`, `NUM+CL`, `CL+N`, `DEM+NUM+CL` or `Other` (fillers, quantifier phrases, unclassified) |
| `note` | Labels on individual tokens (misselections, a self-correction) |

## Numbers that are not computed from these files

- Omitted classifiers leave no token, so their counts come from a search of numeral and demonstrative contexts in the
  transcripts.
