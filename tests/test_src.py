"""Checks for the src package. Run from the repo root with:  python -m pytest -q"""
import itertools

import numpy as np
import pandas as pd
import pytest

from src import config, data, sentiment, stats


# ---------------- stats ----------------
def test_cliffs_delta_matches_brute_force():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 5, 40), rng.integers(1, 6, 30)       # integers -> many ties
    brute = np.mean([np.sign(x - y) for x, y in itertools.product(a, b)])
    assert stats.cliffs_delta(a, b) == pytest.approx(brute)


def test_cliffs_delta_extremes():
    assert stats.cliffs_delta([5, 6, 7], [1, 2]) == pytest.approx(1.0)
    assert stats.cliffs_delta([1, 2], [5, 6, 7]) == pytest.approx(-1.0)
    assert stats.delta_size(0.1) == "negligible" and stats.delta_size(-0.5) == "large"


def test_holm_known_values():
    # sorted p = .01, .02, .04 with m=3 -> 0.03, 0.04, 0.04 (monotone)
    assert stats.holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert stats.holm([0.9, 0.8]).max() <= 1.0


def test_kruskal_epsilon2_range():
    rng = np.random.default_rng(1)
    same = stats.kruskal_epsilon2({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    diff = stats.kruskal_epsilon2({"a": rng.normal(size=500), "b": rng.normal(3, size=500)})
    assert 0 <= same["epsilon2"] < 0.02 < diff["epsilon2"] <= 1


def test_bootstrap_and_spearman_ci():
    x = np.arange(200)
    low, high = stats.bootstrap_ci(x, np.median, n_boot=200)
    assert low <= np.median(x) <= high
    r = stats.spearman_ci(x, x * 2 + 1, n_boot=50)
    assert r["rho"] == pytest.approx(1.0) and r["ci_low"] == pytest.approx(1.0)


# ---------------- sentiment ----------------
def test_lyric_lines_cleans_invisible_characters():
    text = "I don’t ​care\n\n  \nYeah yeah  \n"
    assert sentiment.lyric_lines(text) == ["I don't care", "Yeah yeah"]
    assert sentiment.lyric_lines("") == []


def test_dropping_words_only_affects_that_analyzer():
    full = sentiment.vader_analyzer()
    clean = sentiment.vader_analyzer(drop_words=["shit"])
    assert full.polarity_scores("shit")["compound"] < 0
    assert clean.polarity_scores("shit")["compound"] == 0
    assert full.polarity_scores("shit")["compound"] < 0          # first analyzer unchanged


def test_vader_song_scores_and_cache():
    analyzer, cache = sentiment.vader_analyzer(), {}
    texts = pd.Series(["I love you\nI love you\nI hate this", "", "la la la"], index=[10, 11, 12])
    out = sentiment.vader_song_scores(texts, analyzer, cache)
    assert list(out.index) == [10, 11, 12]
    assert out.loc[10, "n_lines"] == 3 and out.loc[10, "pos_share"] == pytest.approx(2 / 3)
    assert np.isnan(out.loc[11, "vader_mean"]) and out.loc[11, "n_lines"] == 0
    assert out.loc[12, "vader_mean"] == 0 and out.loc[12, "mean_line_chars"] == 8
    assert out.loc[11, "mean_line_chars"] == 0
    uniq = sentiment.vader_song_scores(texts, analyzer, cache, unique_lines=True)
    assert uniq.loc[10, "n_lines"] == 2
    assert set(cache) == {"I love you", "I hate this", "la la la"}


def test_profanity_regex_whole_words_only():
    assert sentiment.PROFANITY_RE.search("What the HELL")
    assert not sentiment.PROFANITY_RE.search("hello shell class")


def test_profane_line_share():
    out = sentiment.profane_line_share(pd.Series(["oh shit\nhello\nno way\nDamn!", ""]))
    assert out.iloc[0] == pytest.approx(0.5) and np.isnan(out.iloc[1])


def test_textblob_scores_shape():
    out = sentiment.textblob_song_scores(pd.Series(["The food was great!", ""]))
    assert out.loc[0, "tb_polarity"] > 0 and out.loc[1, "tb_polarity"] == 0


# ---------------- data ----------------
def test_load_processed_missing_file_explains(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="02_preprocessing"):
        data.load_processed("does_not_exist")
