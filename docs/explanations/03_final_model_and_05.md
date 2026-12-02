# Notebook 03 (Genre Identification) and Notebook 05: explained from scratch

These are defence notes, not part of the report. They walk through notebook 03 in order and explain every idea from zero.
All numbers are the ones the notebooks print, or the ones in their markdown results tables.

---

## Notebook 03

### 0. The task

Each song has one genre (`country`, `misc`, `pop`, `rap`, `rb`, `rock`), and we predict it from the lyrics alone.
Artist, year and views are deliberately not used, because the brief asks for genre "from the lyrics".

The metric is **macro F1**:
- F1 for one genre is the harmonic mean of its precision (of the songs we called rap, how many are rap) and its recall
  (of the real rap songs, how many we found).
- Macro F1 is the plain average of the six per-genre F1 scores.
- Every genre therefore counts the same, so country (2.6% of the songs) counts as much as pop (41%). Accuracy would
  mostly reward getting pop right.

### 1. Data preparation (Section 1)

The notebook starts from notebook 02's cleaned lyrics (`clean` column):
- lowercased;
- section tags such as `[Chorus]` turned into tokens such as `sec_chorus`;
- other punctuation and digits removed.

It also builds six **structural features**, each measured on the lyrics only:
- `log_words`: log of the word count. Rap songs are about twice as long.
- `log_lines`: log of the line count.
- `ttr` (type-token ratio): unique words divided by all words. A repetitive song has a low TTR.
- `short_song`: 1 if the song has fewer than 50 words.
- `has_sections`: 1 if it has any section token.
- `log_section_tokens`: log of the number of section tokens.

### 2. Validation (Section 2)

The labelled songs are split three ways:
1. **Holdout (20%).** Put aside at the start and used **once**, at the very end. It is the honest estimate of performance
   on new songs.
2. **Development set (80%).** Everything else.
3. **Screening sample.** 40,000 songs from the development set. Comparisons are run here with 3-fold CV because it is
   fast, and promising results are then confirmed with 5-fold CV on the full development set.

**Stratified** means every split keeps the same genre proportions. **K-fold CV** means: split into k parts, train on
k−1 parts, test on the remaining one, repeat k times and average. The standard deviation (SD) across the folds shows how
much the score moves just from which songs land in which fold.

**Pipelines and leakage.** The TF-IDF vectorizer and the scaler sit *inside* a scikit-learn `Pipeline`. In every fold,
the vocabulary, the IDF weights and the min/max scaling are learned from that fold's training part only. Fitting them on
all the data first would let the validation songs influence the features, which is leakage.

**The decision rule** (added on 2 Dec):
- Options of equal complexity, such as different values of `C`, are compared by mean macro F1.
- A change that **adds** something (a preprocessing step, extra features, extra hyperparameters) is adopted only if, on
  the screening sample, its gain is larger than the fold SD of the configuration it would replace. Full-development CV
  then confirms the direction.

It is a deliberately conservative rule of thumb, not a formal test. Its purpose is to keep the model simple unless a
change clearly helps.

### 3. Feature pipelines (Section 3)

**TF-IDF.** Each song becomes a long vector with one entry per word or two-word phrase (bigram) in the vocabulary.
- *TF* (term frequency): how often the term occurs in this song.
- *IDF* (inverse document frequency): scikit-learn uses idf = ln((1 + n) / (1 + df)) + 1, where n is the number of
  songs and df the number of songs containing the term. Words that appear in almost every song get the smallest
  weight (1).
- Each song's vector is scaled to length 1 (L2 normalisation), so long songs don't automatically get bigger values.
- `min_df=10` drops terms that appear in fewer than 10 songs.
- On the full development set this gives about 250,000 word features.

**Token pattern** `\b\w+\b`: a token is a run of letters, digits or `_`. The apostrophe is not included, so *can't*
becomes `can` + `t`. The bigram `can t` still keeps the pair together.

**Structural features** are scaled to [0, 1] with `MinMaxScaler` and placed next to the TF-IDF columns.

### 4. First screening (Section 4)

**Dummy baseline**, which always predicts pop: macro F1 0.097. Any real model must beat this.

| Model | Macro F1 |
|---|---:|
| Multinomial Naive Bayes (word counts) | 0.4525 |
| Linear SVM (TF-IDF) | 0.4477 |
| Logistic Regression (TF-IDF) | 0.4186 |

### 5. Class imbalance (Section 5)

`class_weight="balanced"` makes a mistake on a rare genre cost more during training. The weight for each genre is
n_samples / (n_genres × n_songs_in_that_genre).

| Model | Unweighted | Balanced |
|---|---:|---:|
| Logistic Regression | 0.4185 | 0.4924 |
| Linear SVM | 0.4477 | 0.4837 |

- Country F1 goes from 0.017 to 0.274 and rb from 0.090 to 0.275.
- Pop drops from 0.699 to 0.559.
- Accuracy falls but macro F1 rises. That is the intended trade-off for this metric.

### 6. Extra preprocessing (Section 6)

The first three rows use the balanced Logistic Regression reference (0.4924). The stemming row uses the final SVM on
the full development set, and the contraction row uses the final SVM on the screening sample.

| Change | Effect | Decision |
|---|---|---|
| Remove English stopwords | 0.4924 → 0.4775 | Keep stopwords: function words (*I, you, my*) carry style |
| Remove section tokens | 0.4924 → 0.4837 | Keep them: they carry genre signal (see Section 12) |
| Verb lemmatisation (WordNet) | 0.4924 → 0.4921 | Not adopted |
| Porter stemming | Full development: 0.5528 → 0.5532 (+0.0004) | Not adopted: the gain is within noise |
| Contractions as one token (`\b[\w']+\b`) | 0.5359 → 0.5328 | Not adopted |

### 7. Feature selection (Section 7)

**Chi-square** measures how unevenly a term is spread across genres compared with what you would expect if it had
nothing to do with genre. `SelectKBest` keeps the k terms with the highest score. It was tested twice:
- with the early reference model;
- with the final configuration (screening: k=10k 0.5188, 25k 0.5292, 50k 0.5345, all 0.5359).

More features were always better, so there is no chi-square selection. Terms with weak individual association still
help in combination.

### 8. Better representations (Section 8)

- **Sublinear TF:** use 1 + log(tf) instead of the raw count. A chorus repeated 8 times then counts about 3 times, not
  8. This was the biggest representation gain: Logistic Regression 0.4924 → 0.5174.
- **Structural features:** checked with the final SVM. Screening 0.5307 → 0.5359 (+0.0052), against an SD of 0.0036
  without them, so they pass the rule. Full development confirms the direction (0.5487 → 0.5528).
- **max_df:** values from 0.90 to 1.00 made no difference, so 1.00 was kept.
- **Chorus and verse as separate columns:** worse (0.5359 → 0.5268). In the screening sample only 35% of songs have
  extracted chorus text and 39% verse text.
- **Character n-grams** (3–5-letter pieces inside words): a full-weight block did not help.
- **Character n-grams at weight 0.5:**
  - screening +0.0025 against an SD of 0.0059, so the rule rejects them;
  - full development +0.0047 (0.5528 → 0.5575), which is about one SD and **the closest call in the notebook**;
  - they would add up to 250,000 extra features.
- **FastText, Doc2Vec, LSA** (dense or compressed representations): all clearly worse (best 0.4788, 0.4044 and 0.5033).
  Averaging or compressing loses the specific words that separate genres.
- **Trigrams or min_df=5:** slightly worse.

### 9–10. Tuning and confirmation

`C` is the inverse regularisation strength. A small C keeps the weights small (a simpler model); a large C fits the
training data harder.
- Grid on screening: SVM best at C=0.10 (0.5353), Logistic Regression best at C=2.0 (0.5298).
- Full-development 5-fold: SVM 0.5522 against LR 0.5472, so the SVM is chosen.
- A finer grid gives C=0.15 (0.5528). The curve is flat around there: 0.10 and 0.20 are about 0.001 lower.

**Custom class weights** (balanced × 1.10, 1.15 or 1.20 for country, rb and rock):
- the best was +15%, at +0.0023 on screening against an SD of 0.0059;
- on the full development set it was +0.0020 (0.5528 → 0.5548);
- the rule rejects it, because it adds three hand-tuned numbers for a gain below the threshold.

**Linear SVM in one paragraph.** For each genre it learns one weight per feature. A song's score for that genre is the
weighted sum of its features; the genre with the highest score wins (one-vs-rest). Training balances two goals:
- small weights;
- a margin, i.e. the right genre should score clearly above the wrong ones.

`LinearSVC` penalises violations with the *squared* hinge loss. See Annex A in notebook 05.

### 11. Final holdout evaluation

The final model is trained on the development set and evaluated once on the holdout:

| | Value |
|---|---:|
| Macro F1 | **0.5584** (5-fold CV said 0.5528) |
| Accuracy | 0.6718 |

| Genre | F1 |
|---|---:|
| rap | 0.881 |
| pop | 0.675 |
| misc | 0.624 |
| rock | 0.472 |
| country | 0.372 |
| rb | 0.327 |

**Precision against recall.** For country and rb, recall is higher than precision: country recall 0.417 against
precision 0.335. Balanced weights make the model predict these genres more often than they occur, so it finds more of
them at the cost of more false alarms.

**Error analysis** (8,847 misclassified holdout songs):
- **Pop ↔ rock** in both directions is 47% of all errors: rock → pop 2,301 songs, pop → rock 1,877.
- **40% of errors are songs predicted as pop.** Country is predicted as pop as often as it is classified correctly
  (0.42 each). For rb, 36% go to pop and 22% go to rap.
- **Why:** pop is the largest genre and has no vocabulary of its own (notebook 01), so songs without strong genre
  markers end up there.

### 12. What the model learned

The largest SVM weights per genre are its strongest clues:
- **country:** *old, whiskey, truck, town*;
- **rb:** *baby, ooh, babe, girl*;
- **rap:** `sec_hook`, swearing, song length.

**The catch: annotation artefacts.** Many strong features are not sung words:
- **Section labels** such as `sec_solo` (rock), `sec_drop` and `sec_prechorus` (pop) are added by the people who
  transcribe the lyrics.
- **Plain words** *verse* and *hook* come mostly (about 70% of the time) from labels written without square
  brackets, like `(Hook)`. The word *verse*
  appears in 15.2% of rap songs and at most 2.9% outside rap and rb.
- **Spelling:** *cant, aint, wont* written without an apostrophe appear almost only in misc. (*wont* is sometimes the
  archaic word, as in *was wont to*.)

So part of the signal is how each genre's lyrics are *written down*, which would not transfer to another lyrics source.
The measured effect is modest: in the Section 6 test (Logistic Regression, screening sample), removing section tokens
cost about 0.009 macro F1.

### 13. Final model and Kaggle

- The same configuration is refitted on **all** 134,789 training songs. The holdout has done its job, so using it adds
  25% more data. The refitted model then predicts the 33,742 test songs.
- The submission is checked against `sample_submission.csv`: same ids, same order, six valid labels. It is written as
  `Group15_Version03.csv` (public macro F1 **0.5728**).

**Leaderboard noise:**
- The public leaderboard uses about 11,810 songs (35% of the test set).
- Resampling that many holdout songs 1,000 times, the final model's macro F1 has an SD of **0.0066**.
- Two similar models scored on the same songs are less noisy: the class-weight variant's difference from the final
  model had an SD of **0.0018**.
- The public gap of V05 (−0.0017) is therefore about one SD, consistent with chance. V06 (−0.0014) was not checked
  this way.

**Be honest in the defence:** at the time, those lower public scores were read as evidence against V05 and V06. The
notebook now says so. It then explains that the leaderboard cannot decide this, and that the CV rule gives the same
decision.

### Likely defence questions

- *Why macro F1 and not accuracy?* Every genre counts equally; accuracy is dominated by pop and rap.
- *Why balanced class weights?* Without them the model nearly ignores country and rb (country F1 0.017).
- *How do you avoid leakage?* Vectorizer and scaler inside the pipeline, fitted per fold; holdout untouched until the
  end; duplicates removed before splitting.
- *Why Linear SVM?* After tuning C it had the best mean CV macro F1 among models of equal complexity (0.5522 vs 0.5472
  for Logistic Regression).
- *Why not character n-grams? They scored higher in CV.* +0.0047 is about one fold SD, the extra block adds up to
  250,000 features, and the screening gain was well below the threshold. It is the closest decision; say so.
- *Did you use the leaderboard to choose?* At the time it influenced the reading. The gaps are inside its noise, and the
  CV rule gives the same decision. The notebook states both.
- *Why does country do badly when its vocabulary is distinctive?* Many country songs do not use the distinctive words,
  there is little country data, and most country errors go to pop.
- *Is the model reading lyrics or formatting?* Partly formatting: see Section 12. The effect is modest (about 0.009 in
  the Section 6 test).
- *Why is the holdout score above CV?* Two reasons. It is within normal variation: the holdout is one 20% sample, and
  the CV SD is about 0.005. Also, the holdout model is trained on all 107,831 development songs, while each CV fold
  trains on about 86,000.

---

## Notebook 05

It adds no new analysis.
- **Genre numbers** are quoted from notebook 03's printed outputs.
- **Sentiment numbers** are read from `results/sentiment_findings.csv`, which notebook 04 writes.
- **Conclusion structure:** summary → expectations against results → limitations → future work.
- **Limitations** now include annotation artefacts in the genre signal.

**Annexes** contain the theory for methods we treat as outside the classes:
- linear SVM with class weights;
- Kruskal–Wallis and ε²;
- Mann–Whitney and Cliff's delta;
- Holm;
- Wilcoxon signed-rank;
- bootstrap and Spearman;
- Cohen's kappa.

Worked sentiment examples are in `docs/explanations/04_sentiment_analysis.md`.

**Likely questions on the conclusion**
- *Which hypothesis failed?* Country is not easy to recognise (F1 0.372) despite its distinctive vocabulary.
- *Main limitation?* No human-labelled sentiment data, so we know VADER is consistent and where it is biased, but not how
  accurate it is on lyrics. For genre: part of the signal is annotation, not lyrics.
- *What would you do next?*
  - human sentiment labels for a few hundred lines;
  - a lexicon adapted to lyrics;
  - emotion categories;
  - richer lyrics-only features (rhyme, repetition) for the hard genres.
