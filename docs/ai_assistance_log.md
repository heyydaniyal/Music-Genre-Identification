# AI assistance log

What Claude drafted, what Dani reviewed or changed, and how it was verified. Dani fills in the "reviewed/changed" column.

| Date | Phase | What Claude drafted | What Dani reviewed / changed | Verified how |
|---|---|---|---|---|
| 2026-11-04 | src | `config`, `data`, `features`, `sentiment`, `stats`, `submission`, `evaluation`, `viz`; tests in `tests/`; removed unused stubs | | `python -m pytest -q` (20 passed) |
| 2026-11-04 | 03 | Section 11 (refit on all songs, two sanity checks, submission + logging); memory fixes (load 3 columns, `del` unused matrices, `src/features.hstack_csr`); commented stopword/section-token check; header fixes | | Run on the real data under a 6 GB memory limit in a Python 3.11 env pinned to `requirements.txt`; holdout numbers identical to the teammates' outputs |
| 2026-11-04/05 | 04 | Whole notebook on all 129,169 music songs: method checks, SQ1–SQ5, findings file | | Run on the real data; numbers in markdown checked against printed outputs |
| 2026-11-04 | 05 | Conclusion, references (existence checked), annexes | | Run after 03 and 04 |
| 2026-11-04 | 01/02 | Abstract rewritten with final results; notebook numbering and paths | | Full `run_all.py --fresh` |
| 2026-11-30 | 01/03/05 | — (notebook 03 rebuilt, abstract and 05 conclusion rewritten by Pedro, PRs #2–#5) | Dani/Pedro: record here whether AI tools were used for this work | Pedro's run on his machine |
| 2026-12-02 | audit | Audit of the merged repo (`fix/audit-dec2` branch): gensim import fix; CV decision rule and honest leaderboard wording; missing class-weight results; leaderboard-noise, error-analysis and annotation-artefact cells; contraction and chi-square checks; abstract shortened; stale `src` modules, logs and docs removed or updated | | Each fix run on the real data and checked by a separate reviewer agent before commit |

