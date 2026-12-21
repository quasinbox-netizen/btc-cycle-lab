"""The live trial: it must not be able to award itself a past.

The challenger rule was chosen on history, so the single thing that makes its
record worth anything is that the record starts after the choice. These tests
exist to make backdating it fail loudly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.trial import (
    CHALLENGER_LABEL,
    TRIAL_CAPITAL,
    TRIAL_START,
    WINDOW,
    direction,
    payload,
    provenance,
    run_trial,
)


def _close(n: int = 500, end: str = "2027-06-30") -> pd.Series:
    index = pd.date_range(end=end, periods=n, freq="D")
    rng = np.random.default_rng(11)
    path = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.025, n)))
    return pd.Series(path, index=index, name="close")


def _flat_size(close: pd.Series, value: float = 1.0) -> pd.Series:
    return pd.Series(value, index=close.index, name="size")


def test_the_start_date_is_pinned():
    """If this changes, someone has moved the goalposts - make them notice."""
    assert TRIAL_START == pd.Timestamp("2026-12-21")
    assert WINDOW == 50
    assert CHALLENGER_LABEL == "price above its 50-day average"


def test_nothing_before_the_start_is_ever_valued():
    close = _close()
    trial = run_trial(close, _flat_size(close), cost_rate=0.0025)
    assert trial.run.equity.index[0] >= TRIAL_START
    assert trial.days == int((close.index >= TRIAL_START).sum())


def test_the_trial_starts_at_its_stated_capital():
    """Day one must not already be ahead or behind."""
    close = _close()
    trial = run_trial(close, _flat_size(close, 0.0), cost_rate=0.0)
    # Holding nothing, charged nothing: the curve cannot move.
    assert trial.equity == pytest.approx(TRIAL_CAPITAL)


def test_an_empty_trial_says_so_instead_of_printing_a_number():
    """Before the start date there is no record, and the page must admit it."""
    close = _close(end="2026-12-01")
    trial = run_trial(close, _flat_size(close), cost_rate=0.0025)
    assert trial.days == 0
    assert trial.equity == TRIAL_CAPITAL
    assert "nothing to show yet" in trial.headline()


def test_a_short_trial_is_labelled_too_early():
    close = _close(end="2027-01-31")
    trial = run_trial(close, _flat_size(close), cost_rate=0.0025)
    assert 0 < trial.days < 180
    assert trial.too_early_to_read()
    assert "too short to mean anything yet" in trial.headline()


def test_a_losing_trial_is_reported_as_losing():
    """The record must survive going the wrong way - that is the whole test."""
    index = pd.date_range("2026-12-01", "2027-10-01", freq="D")
    # A price that only rises. The rule cannot beat holding here and must not
    # pretend otherwise: it spends the first weeks waiting for its 50-day
    # average to exist, and holding is invested throughout. Deterministic, so
    # the test cannot pass or fail on the draw of a random seed.
    close = pd.Series(
        100.0 * (1.004 ** np.arange(len(index))), index=index, name="close"
    )
    trial = run_trial(close, _flat_size(close), cost_rate=0.0025)
    assert trial.days > 180
    assert trial.versus_holding < 0
    assert "behind simply holding" in trial.headline()
    assert "too short" not in trial.headline()


def test_provenance_names_the_date_and_refuses_the_backtest():
    text = provenance()
    assert str(TRIAL_START.date()) in text
    assert "chosen by searching past data" in text
    assert "not shown" in text


def test_payload_carries_the_provenance_with_the_number():
    close = _close()
    trial = run_trial(close, _flat_size(close), cost_rate=0.0025)
    data = payload(trial)
    assert data["start"] == str(TRIAL_START.date())
    assert data["provenance"] == provenance()
    assert "equity" in data and "holding" in data
    # Trade dates must be strings, or the JSON written for the site breaks.
    assert all(isinstance(row["date"], str) for row in data["trades"])


def test_the_direction_rule_is_the_one_the_search_chose():
    close = _close()
    signal = direction(close)
    average = close.rolling(WINDOW).mean()
    expected = (close > average).astype(float)
    expected[average.isna()] = 0.0
    pd.testing.assert_series_equal(signal, expected)


def test_direction_never_looks_forward():
    close = _close()
    tampered = close.copy()
    tampered.iloc[-30:] *= 5.0
    pd.testing.assert_series_equal(
        direction(close).iloc[:-30], direction(tampered).iloc[:-30]
    )
