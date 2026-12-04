# Delivery checklist — Group 15

**Deadline for the full +1 bonus:** Sun 13 Dec 2026, 17:59. The bonus is 0.15 points per day early, capped at 1, and
this date is 7 days before the earlier possible deadline (20 Dec). Delivering earlier gives no extra points.

Branch with the final changes: `fix/audit-dec4`, based on `fix/audit-dec2`. **`main` is behind both branches**: it still
has older notebooks (notebook 03 there has 105 cells, against 123 on the branch).

## 1. Merge
- [ ] Read the diff of `fix/audit-dec4`. It changes markdown only, plus the README and `scripts/make_delivery_zip.py`.
- [ ] Merge `fix/audit-dec2` and then `fix/audit-dec4` into `main`.
- [ ] Tell the teammates what changed in the markdown (Introduction hypotheses, Limitations, softened SQ2/SQ4 wording),
      because they can be asked about it in the defense.

## 2. Clean run on a second machine (ideally a teammate's, ideally a different OS)
- [ ] Fresh clone of `main`, create the environment from `requirements.txt`, put the three CSVs in `data/raw/`.
- [ ] `python scripts/run_all.py --fresh` → every notebook prints `OK`; total about 20 minutes.
- [ ] Check that the key numbers did not change:
  - 02: `train after removing duplicate lyrics: (134789, 15)`
  - 03: holdout Macro F1 **0.5584**, accuracy **0.6718**; 8,847 misclassified holdout songs
  - 04: findings table (rap median −0.020, country 0.054, ε² 0.065, Cliff's delta −0.304 → −0.076)
  - 05: `Sentiment findings loaded: 21`
- [ ] Compare `sha256sum submissions/Group15_Version03.csv` with the Version03 file downloaded from the Kaggle
      submissions page. They must match (the final submission must be reproduced by the notebook).
- [ ] Commit the re-run notebooks (with outputs) so every saved output comes from this one run.

## 3. Kaggle
- [ ] Check the submissions page against the table in notebook 03, Section 13. `results/submission_log.csv` says
      Version02 (word + char TF-IDF, `C=0.1`) scored 0.551, while the notebook says Version01 scored 0.5510 and does
      not list Versions 02 and 04. Fix whichever is wrong, and add 02 and 04 to the table if they were submitted.
- [ ] Select **Version03** as the single final submission. Take a screenshot.

## 4. Separate experiments form (brief, parting note 8)
- [ ] List everything that was tested but is not in the notebooks, with its code: Version02, Version04, and anything
      else submitted from the group's Kaggle account.

## 5. Build and check the zip
- [ ] `python scripts/make_delivery_zip.py` (stops with a message if a notebook has an error or unrun cells).
- [ ] Check the Moodle page for a required file name; pass it with `--name`.
- [ ] Unzip into an empty folder and check: notebooks open with their outputs, `src/` and `_setup.py` are there,
      no data and no `docs/`.

## 6. Deliver
- [ ] Upload to Moodle by Sun 13 Dec, 17:59, and keep the confirmation.
- [ ] Tag the repository: `git tag v1.0-submitted && git push origin v1.0-submitted`.

## 7. Defense preparation
- [ ] Every member reads all five notebooks, not only their own part.
- [ ] Prepare answers for the hardest questions: why the down-weighted character model (CV 0.5575) was rejected for
      the simpler one (0.5528); whether Logistic Regression was fully tuned (`C = 2.00` is the edge of the grid); why
      the Kaggle score (0.5728) is higher than the holdout score (0.5584); what the SQ2 profanity analysis can and
      cannot show.
