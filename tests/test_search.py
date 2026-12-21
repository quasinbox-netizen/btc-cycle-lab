"""The rule search: can it cheat, and does it admit a miss?

A search that reports its own winner is the easiest place in this project to
fool yourself, so these tests attack the two ways it could lie: by letting the
sealed half influence the choice, and by dressing a failure up as a find.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.engine import BacktestConfig
from backtest.search import (
    MIN_ROUND_TRIPS,
    SearchResult,
    Score,
    _above_average,
    _breakout,
    _crossover,
    _mean_reversion,
    _momentum,
    candidates,
    search,
    table,
)


def _days(n: int, start: str = "2015-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D")


def _wavy(n: int = 2600, seed: int = 7) -> pd.Series:
    """A series with real ups and downs, so rules actually change position."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0005, 0.03, n)
    return pd.Series(100.0 * np.exp(np.cumsum(steps)), index=_days(n), name="close")


def _free() -> BacktestConfig:
    return BacktestConfig(fee_bps=0.0, slippage_bps=0.0)


# -- the signals themselves --------------------------------------------------

def test_no_signal_uses_a_future_bar():
    """Changing the future must never change a past day's signal.

    This is the test that would catch a stray `shift(-1)` or a centred
    rolling window anywhere in the families.
    """
    close = _wavy(900)
    tampered = close.copy()
    tampered.iloc[-50:] *= 3.0  # rewrite only the last 50 days

    builders = [
        lambda c: _crossover(c, 50, 200),
        lambda c: _above_average(c, 50),
        lambda c: _momentum(c, 90),
        lambda c: _breakout(c, 50),
        lambda c: _mean_reversion(c, 50, 0.2),
    ]
    for build in builders:
        before = build(close).iloc[:-50]
        after = build(tampered).iloc[:-50]
        pd.testing.assert_series_equal(before, after)


def test_breakout_holds_its_position_instead_of_firing_for_one_day():
    """A breakout that re-tests its own entry every day is not a rule."""
    n = 400
    index = _days(n)
    close = pd.Series(100.0, index=index, name="close")
    close.iloc[200:] = 200.0  # one step up, then flat forever

    signal = _breakout(close, 50)
    # It cannot be in before the step, and it must still be in well after it,
    # even though no new high is being made.
    assert signal.iloc[150] == 0.0
    assert signal.iloc[-1] == 1.0


def test_breakout_does_not_compare_the_day_against_itself():
    """On a series that only rises, the day's own close must not count.

    Without the shift the rolling max includes today, so `close > highest` is
    never true and the rule would never enter - the bug hides as silence.
    """
    close = pd.Series(
        100.0 * (1.01 ** np.arange(400)), index=_days(400), name="close"
    )
    assert _breakout(close, 50).iloc[-1] == 1.0


# -- the search --------------------------------------------------------------

def test_the_sealed_half_cannot_change_the_winner():
    """Rewrite the test half completely; the chosen rule must not change.

    If the search ever scored candidates on the whole series, a different
    rule would win here - which is the failure this guards.
    """
    close = _wavy()
    tampered = close.copy()
    cut = int(len(close) * 0.65)
    rng = np.random.default_rng(99)
    # A different future entirely: same length, new path.
    tampered.iloc[cut:] = tampered.iloc[cut - 1] * np.exp(
        np.cumsum(rng.normal(0.004, 0.05, len(close) - cut))
    )

    first = search(close, config=_free(), n_permutations=50)
    second = search(tampered, config=_free(), n_permutations=50)
    assert first.winner.label == second.winner.label
    assert first.winner.final == pytest.approx(second.winner.final)
    # The judgement, of course, must differ - the future did.
    assert first.judged.final != pytest.approx(second.judged.final)


def test_a_rule_that_only_wins_on_the_training_half_is_reported_as_a_miss():
    """Build a series whose first half rewards a rule and whose second punishes it."""
    n = 2600
    cut = int(n * 0.65)
    rng = np.random.default_rng(3)
    # Trending first half (trend rules thrive), choppy sideways second half.
    first = np.exp(np.cumsum(rng.normal(0.004, 0.02, cut)))
    second = np.exp(np.cumsum(rng.normal(-0.0015, 0.045, n - cut)))
    path = np.concatenate([first, second * first[-1]])
    close = pd.Series(100.0 * path, index=_days(n), name="close")

    result = search(close, config=_free(), n_permutations=200)
    # It looked good when it was chosen - the selection runs on risk-adjusted
    # return, so that is where "good" has to be read. On a one-way trending
    # fixture buy-and-hold still wins the money, which is the point: a high
    # Sharpe on the training half is not a reason to believe anything.
    assert result.winner.sharpe > 1.0
    assert not result.found_something
    assert "found nothing" in result.verdict()
    # And the holdout must be the thing that says so.
    assert result.judged.sharpe < result.winner.sharpe


def test_a_short_history_is_refused():
    with pytest.raises(ValueError, match="not enough to split"):
        search(_wavy(700), config=_free(), n_permutations=50)


def test_candidates_cover_every_family_and_are_distinct():
    pairs = candidates()
    families = {family for family, _, _ in pairs}
    assert families == {
        "crossover", "above_average", "momentum",
        "breakout", "mean_reversion", "calm",
    }
    labels = [label for _, label, _ in pairs]
    assert len(labels) == len(set(labels))


def test_rarely_trading_candidates_are_dropped_not_ranked():
    """A rule with three trades can show any Sharpe at all; it must not win."""
    close = _wavy()
    result = search(close, config=_free(), n_permutations=50)
    assert result.winner.round_trips >= MIN_ROUND_TRIPS


def test_the_gap_measures_what_did_not_survive():
    result = SearchResult(
        split_date=pd.Timestamp("2023-09-14"),
        train_days=2219, test_days=1195, n_candidates=38,
        winner=Score("x", "crossover", 200.0, 100.0, 1.2, 50, 0.5),
        judged=Score("x", "crossover", 110.0, 100.0, 0.3, 30, 0.5),
        p_value=0.4, hold_test_final=100.0,
    )
    assert result.winner.versus_holding == pytest.approx(1.0)
    assert result.judged.versus_holding == pytest.approx(0.1)
    assert result.gap == pytest.approx(0.9)
    assert not result.found_something


def test_a_find_is_still_described_as_provisional():
    result = SearchResult(
        split_date=pd.Timestamp("2023-09-14"),
        train_days=2219, test_days=1195, n_candidates=38,
        winner=Score("x", "above_average", 200.0, 100.0, 1.2, 50, 0.5),
        judged=Score("x", "above_average", 175.0, 100.0, 0.9, 35, 0.5),
        p_value=0.03, hold_test_final=100.0,
    )
    assert result.found_something
    text = result.verdict()
    assert "not a position" in text
    assert "another holdout" in text


def test_table_reports_both_halves_in_plain_words():
    close = _wavy()
    frame = table(search(close, config=_free(), n_permutations=50))
    assert list(frame["half"]) == ["chosen on (older)", "judged on (sealed)"]
    assert "rule minus holding" in frame.columns
