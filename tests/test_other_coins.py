"""The out-of-sample coin test: does it measure what it says it measures?

These tests use made-up price series, not downloaded ones. The point is not
to check what XRP did - that changes daily - but to check that the scoring
cannot flatter itself: no peeking at tomorrow, no silent scoring of a series
too short to carry a 200-day average, and a verdict whose words match its
numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.other_coins import (
    MIN_DAYS,
    OUT_OF_SAMPLE,
    CoinResult,
    score_all,
    score_coin,
    summary,
    table,
)
from backtest.engine import BacktestConfig
from backtest.strategies import trend_following


def _days(n: int, start: str = "2019-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D")


def _trending(n: int = 900, daily: float = 0.002) -> pd.Series:
    """A series that only goes up, so a trend rule should be in it almost always."""
    index = _days(n)
    return pd.Series(100.0 * (1.0 + daily) ** np.arange(n), index=index, name="close")


def _free_config() -> BacktestConfig:
    """No costs, so a test measures the rule rather than the fee schedule."""
    return BacktestConfig(fee_bps=0.0, slippage_bps=0.0)


def test_too_short_a_history_is_refused_not_scored():
    short = _trending(MIN_DAYS - 1)
    with pytest.raises(ValueError, match="days of history"):
        score_coin("XRPUSD", short, n_permutations=50)


def test_rule_cannot_trade_on_the_day_it_learns():
    """The scored equity must match a hand-computed run that lags by one day.

    This is the test that matters. The failure it guards against is subtle:
    scoring the signal on the same day it is produced hands the rule a return
    it could not have earned, and the result looks like skill. So the module's
    own number is compared against both versions - it must equal the lagged
    one and must NOT equal the same-day one.
    """
    close = _trending()
    config = _free_config()
    result = score_coin("XRPUSD", close, config=config, n_permutations=50)

    signal = trend_following(close, fast=50, slow=200)
    returns = close.pct_change().fillna(0.0)

    def walk(positions: pd.Series) -> float:
        net = positions * returns - positions.diff().abs().fillna(
            positions.abs()
        ) * config.cost_rate
        return float(config.initial_equity * (1.0 + net).cumprod().iloc[-1])

    lagged = walk(signal.shift(1).fillna(0.0))
    same_day = walk(signal)

    assert result.rule_final == pytest.approx(lagged, rel=1e-9)
    assert result.rule_final != pytest.approx(same_day, rel=1e-9)
    # Peeking is worth money on a rising series - which is exactly why it is
    # not allowed.
    assert same_day > lagged


def test_a_rule_that_is_in_the_market_tracks_holding_when_trading_is_free():
    """On a series that only rises, the crossover is long nearly all the time.

    With no costs it should land close to buy-and-hold - not above it, because
    the 200 days it spends waiting for the average to form are days it missed.
    """
    close = _trending()
    result = score_coin("XLMUSD", close, config=_free_config(), n_permutations=50)

    assert result.days_in_market > 0.6
    assert result.rule_final < result.hold_final
    assert not result.beat_holding


def test_costs_make_the_rule_worse_never_better():
    close = _trending()
    free = score_coin("XLMUSD", close, config=_free_config(), n_permutations=50)
    charged = score_coin(
        "XLMUSD", close, config=BacktestConfig(fee_bps=10.0, slippage_bps=15.0),
        n_permutations=50,
    )
    assert charged.rule_final <= free.rule_final


def test_verdict_words_agree_with_the_numbers():
    losing = CoinResult(
        symbol="XRPUSD", name="XRP",
        first_day=pd.Timestamp("2018-05-04"), last_day=pd.Timestamp("2026-12-20"),
        days=3153, rule_final=1981.0, hold_final=8849.0,
        rule_return=-0.80, hold_return=-0.11, round_trips=12,
        days_in_market=0.43, p_value=0.63,
        observed_sharpe=0.1, random_sharpe=0.2,
    )
    assert not losing.beat_holding
    assert not losing.beat_random
    assert "lost to holding" in losing.verdict()
    assert "no better than random timing" in losing.verdict()
    # 1981 / 8849 - 1 = -77.6%, which rounds to -78%.
    assert losing.shortfall == pytest.approx(-0.776, abs=0.002)


def test_a_winning_coin_is_described_as_winning():
    winner = CoinResult(
        symbol="HBARUSD", name="Hedera (HBAR)",
        first_day=pd.Timestamp("2019-09-29"), last_day=pd.Timestamp("2026-12-20"),
        days=2640, rule_final=20_000.0, hold_final=10_000.0,
        rule_return=1.0, hold_return=0.0, round_trips=8,
        days_in_market=0.4, p_value=0.01,
        observed_sharpe=1.0, random_sharpe=0.1,
    )
    assert winner.beat_holding and winner.beat_random
    assert "beat holding" in winner.verdict()
    assert "beat its own random timings" in winner.verdict()


def test_summary_only_generalises_from_coins_without_a_halving():
    """Bitcoin is the benchmark row, not evidence about halvings travelling."""
    closes = {"BTCUSD": _trending()}
    results = score_all(closes, config=_free_config(), n_permutations=50)
    text = summary(results)
    assert "nothing to generalise" in text


def test_summary_states_the_finding_when_every_coin_fails():
    closes = {symbol: _trending() for symbol in OUT_OF_SAMPLE}
    results = score_all(closes, config=_free_config(), n_permutations=50)
    text = summary(results)
    assert "never reading the halving" in text
    assert f"all {len(OUT_OF_SAMPLE)} coins" in text


def test_bitcoin_is_listed_first_whatever_order_it_arrives_in():
    closes = {"HBARUSD": _trending(), "BTCUSD": _trending(), "XRPUSD": _trending()}
    results = score_all(closes, config=_free_config(), n_permutations=50)
    assert [r.symbol for r in results][0] == "BTCUSD"


def test_table_columns_are_readable_words():
    closes = {"XRPUSD": _trending()}
    frame = table(score_all(closes, config=_free_config(), n_permutations=50))
    assert list(frame.columns) == [
        "coin", "from", "days", "rule", "holding", "rule minus holding",
        "in the market", "round trips", "beat random timing", "p",
    ]
    assert "_" not in "".join(frame.columns)
