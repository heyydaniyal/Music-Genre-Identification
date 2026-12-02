# Decision log

One row per decision. IDs match the project roadmap (§9.3).

| ID | Date | Decision | Evidence / reason |
|---|---|---|---|
| D1 | 2026-10-04, changed 2026-11 | ~~Metadata allowed, Track M final~~ → **Lyrics only.** Artist, year, views, features and title are not used as model features | The brief asks to predict genre "from its lyrics"; decision by Dani in Nov 2026 |
| D2 | 2026-10-04 | One notebook per phase (01–05) plus a shared `src/` package; notebook markdown is the report | Answers to Q4, Q7 |
| D3 | 2026-11, changed 2026-11-30 | Validation: stratified 20% holdout kept untouched until the final evaluation; a 40,000-song stratified screening sample (3-fold CV) for comparisons; 5-fold CV on the full development set to confirm | Notebook 03, Section 2 (Pedro's rebuild, PRs #2–#5) |
| D4 | 2026-10-04 | No transformers, no pretrained embeddings or models | Answer to Q6 ("no pretrained") |
| D5 | 2026-11, changed 2026-11-30 | Cleaning frozen as in notebook 02 (lowercase, section tags as tokens, stopwords kept). Final model: sublinear word (1,2) TF-IDF (min_df=10) + 6 lyrics-derived structural features, balanced LinearSVC C=0.15 (replaces the earlier word + char_wb model, C=0.1) | Notebook 03: 5-fold CV macro F1 0.5528, holdout 0.5584, Kaggle public 0.5728 (`Group15_Version03.csv`) |
| D6 | 2026-11-04 | Sentiment questions: SQ1 genre, SQ2 profanity, SQ3 decades, SQ4 popularity (within year), SQ5 chorus vs verse | Brief questions (a)–(c) + hypotheses in notebook 01 |
| D8 | 2026-10-04 | Deliver by Sat 12 Dec (latest Sun 13 Dec 17:59) for the full +1 early bonus | Answer to Q2 |
| D9 | 2026-10-04 | Claude drafts and explains the code; Dani reviews, runs and defends every cell | Answer to Q10 |
| D10 | 2026-11-04 | misc excluded from the sentiment analysis | Notebook 01: misc is mostly literature, scripts and tables, not music |
| D11 | 2026-11-04 | VADER (main, scored per line) + TextBlob (cross-check). No other lexicons | Both taught in the sentiment practical class (slides "07_Sentiment_Analysis") |
| D12 | 2026-11-05 | Sentiment on **all** songs of the five music genres, no sampling (an earlier 10,000-per-genre sample was dropped) | Dani: runtime is not a constraint; results then describe the whole training set |
| D13 | 2026-11-04 | Drop songs with < 5 lines or mean line length > 150 characters from the sentiment analysis | Reading the extremes showed lyrics without line breaks saturating at ±1 |
| D14 | 2026-11-04 | No human-labelled sentiment validation; method checked with test lines, whole-song comparison, TextBlob agreement and reading extremes | Dani's decision; stated as the main limitation in notebook 05 |
| D15 | 2026-11-05 | Final Kaggle model refit on 100% of the training songs (same settings as the holdout evaluation) | Dani: memory is not a constraint. With the word-only model this fits comfortably in 8 GB |
| D16 | 2026-12-02 | Decision rule for notebook 03: equally complex options → best mean CV macro F1; a change that adds complexity is adopted only if its screening gain exceeds the fold SD of the configuration it replaces; full-development CV confirms the direction. The public leaderboard is reported but does not decide | Audit fix C2. Under this rule custom class weights (V05) and weighted char n-grams (V06) are rejected on CV; the leaderboard gaps (0.0014–0.0017) are within its noise (paired SD ≈ 0.0018, measured for V05; V06 not checked) |
| D17 | 2026-12-02 | `Group15_Version03.csv` stays the final model; later checks (contraction tokens, chi-square on the final configuration) are reported as experiments only | Dani; both checks were worse than the final model anyway |
| D18 | 2026-12-02 | Audit fixes to Pedro's notebook 03 are minimal: correct wrong claims, add missing results and checks, keep his code structure and formatting | Dani |
| D19 | 2026-12-02 | `src/features.py`, `src/evaluation.py`, `src/submission.py` and `results/experiment_log.csv` removed: no notebook uses them after the notebook 03 rebuild | Rule: `src/` keeps only code the notebooks use |
