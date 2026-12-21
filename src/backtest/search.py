"""Looking for a rule that works, in a way that cannot flatter itself.

The honest way to search is not to try fewer things. It is to decide, before
looking at the answer, which part of history is allowed to choose and which
part is allowed to judge - and then to never let the second one choose.

So the price history is cut in two at a date fixed in advance:

    TRAIN   the older stretch. Every candidate rule is scored here, and the
            winner is picked here. Overfitting this is expected and harmless,
            because nothing from this half is reported as a result.
    TEST    the newer stretch. The winner - one rule, already chosen - is run
            here once. That single number is the finding.

Why that matters more than the search itself: with enough candidates something
always wins on the training half. That is not evidence, it is arithmetic. The
test half is the only place where a win costs something to produce, so the
honest summary of any search is the pair (how it did when chosen, how it did
when judged) and the gap between them.

WHAT IS SEARCHED

Six families, chosen to work by genuinely different mechanisms rather than to
be variations of one idea. Tuning 50/200 into 40/180 is not a search; it is
the same rule wearing a different hat, and the specification work in this
project already covers why that produces hits.

    crossover       fast average above slow average - the incumbent
    above_average   price above one average, no second line
    momentum        the last N days were up overall
    breakout        price above the highest close of the last N days
    mean_reversion  price far BELOW its average - the contrarian bet
    calm            in the market only while volatility is below its own median

All are long-or-flat: no shorting, no leverage. Costs and the one-day
execution lag come from the backtest engine.

WHAT WOULD COUNT AS A FIND

Three things at once, and this is set out here so it cannot be relaxed later:

1. the rule beats buy-and-hold on the test half;
2. it beats its own randomly shifted timings there (p < 0.05);
3. it traded enough times for that to mean anything.

Anything less is reported as a miss. A rule that wins on the training half and
loses on the test half has told us something true - about the search, not
about the market.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtest.edge import edge_test
from backtest.engine import BacktestConfig, run_backtest
from backtest.strategies import buy_and_hold

# A rule that trades a handful of times has no sample behind it, however good
# its curve looks. Below this it is not scored as a candidate at all.
MIN_ROUND_TRIPS = 5

# The fraction of history that is allowed to choose the winner. The rest is
# sealed. Two thirds leaves a test half long enough to contain more than one
# market mood, which a shorter one would not.
TRAIN_FRACTION = 0.65


# --------------------------------------------------------------------------
# The families. Each returns a 0/1 series indexed like `close`, meaning "hold
# the coin that day". None of them may look at a future bar: every rolling
# window ends at the day it is computed for, and the engine lags by one more.
# --------------------------------------------------------------------------

def _crossover(close: pd.Series, fast: int, slow: int) -> pd.Series:
    fast_ma = close.rolling(fast).mean()
    slow_ma = close.rolling(slow).mean()
    signal = (fast_ma > slow_ma).astype(float)
    signal[slow_ma.isna()] = 0.0
    return signal


def _above_average(close: pd.Series, window: int) -> pd.Series:
    average = close.rolling(window).mean()
    signal = (close > average).astype(float)
    signal[average.isna()] = 0.0
    return signal


def _momentum(close: pd.Series, window: int) -> pd.Series:
    change = close.pct_change(window)
    signal = (change > 0).astype(float)
    signal[change.isna()] = 0.0
    return signal


def _breakout(close: pd.Series, window: int) -> pd.Series:
    # `shift(1)` so the day's own close is not part of the high it must beat;
    # without it the rule compares a number against itself and is always true
    # on new highs for free.
    highest = close.rolling(window).max().shift(1)
    signal = (close > highest).astype(float)
    signal[highest.isna()] = 0.0
    # A breakout is an entry, not a position: stay in until the price closes
    # back below the same band, otherwise the rule holds for exactly one day.
    lowest = close.rolling(window).min().shift(1)
    exit_signal = close < lowest
    state = np.zeros(len(close))
    holding = False
    for i, (enter, leave) in enumerate(zip(signal.to_numpy() > 0, exit_signal.to_numpy())):
        if holding and leave:
            holding = False
        elif not holding and enter:
            holding = True
        state[i] = 1.0 if holding else 0.0
    return pd.Series(state, index=close.index)


def _mean_reversion(close: pd.Series, window: int, drop: float) -> pd.Series:
    average = close.rolling(window).mean()
    signal = (close < average * (1.0 - drop)).astype(float)
    signal[average.isna()] = 0.0
    return signal


def _calm(close: pd.Series, window: int, lookback: int) -> pd.Series:
    volatility = close.pct_change().rolling(window).std()
    median = volatility.rolling(lookback).median()
    signal = (volatility < median).astype(float)
    signal[median.isna() | volatility.isna()] = 0.0
    return signal


def candidates() -> list[tuple[str, str, callable]]:
    """Every (family, label, signal function) pair the search will try.

    The grids are deliberately coarse. A fine grid does not find more truth,
    it only raises the count of things that can win by luck.
    """
    out: list[tuple[str, str, callable]] = []

    for fast in (10, 20, 50, 100):
        for slow in (50, 100, 200, 300):
            if fast >= slow:
                continue
            out.append((
                "crossover", f"crossover {fast}/{slow}",
                lambda c, f=fast, s=slow: _crossover(c, f, s),
            ))

    for window in (20, 50, 100, 200, 300):
        out.append((
            "above_average", f"above the {window}-day average",
            lambda c, w=window: _above_average(c, w),
        ))

    for window in (20, 50, 90, 180, 365):
        out.append((
            "momentum", f"up over {window} days",
            lambda c, w=window: _momentum(c, w),
        ))

    for window in (20, 50, 100, 200):
        out.append((
            "breakout", f"breaks the {window}-day high",
            lambda c, w=window: _breakout(c, w),
        ))

    for window in (20, 50, 100):
        for drop in (0.10, 0.20, 0.30):
            out.append((
                "mean_reversion", f"{drop:.0%} below the {window}-day average",
                lambda c, w=window, d=drop: _mean_reversion(c, w, d),
            ))

    for window in (20, 30):
        for lookback in (180, 365):
            out.append((
                "calm", f"{window}-day volatility below its {lookback}-day median",
                lambda c, w=window, lb=lookback: _calm(c, w, lb),
            ))

    return out


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Score:
    """One rule on one stretch of history."""

    label: str
    family: str
    final: float
    hold_final: float
    sharpe: float
    round_trips: int
    exposure: float

    @property
    def versus_holding(self) -> float:
        if self.hold_final <= 0:
            return 0.0
        return self.final / self.hold_final - 1.0


@dataclass
class SearchResult:
    """What the search found, and what it cost to find it."""

    split_date: pd.Timestamp
    train_days: int
    test_days: int
    n_candidates: int
    winner: Score                 # as it looked when it was chosen (train)
    judged: Score                 # the same rule on the sealed half (test)
    p_value: float                # on the test half only
    hold_test_final: float
    runners_up: list[Score] = field(default_factory=list)

    @property
    def gap(self) -> float:
        """How much of the winner's advantage did not survive the holdout."""
        return self.winner.versus_holding - self.judged.versus_holding

    @property
    def found_something(self) -> bool:
        return (
            self.judged.final > self.hold_test_final
            and self.p_value < 0.05
            and self.judged.round_trips >= MIN_ROUND_TRIPS
        )

    def verdict(self) -> str:
        if self.found_something:
            return (
                f"{self.winner.label} beat holding on the sealed half by "
                f"{self.judged.versus_holding:+.0%} and beat its own random "
                f"timings (p={self.p_value:.3f}). That is worth a second look, "
                "not a position: one survivor out of "
                f"{self.n_candidates} candidates is roughly what chance "
                "produces, so the next step is another holdout, not a trade."
            )
        reasons = []
        if self.judged.final <= self.hold_test_final:
            reasons.append(
                f"it lost to holding by {abs(self.judged.versus_holding):.0%}"
            )
        if self.p_value >= 0.05:
            reasons.append(f"it was no better than random timing (p={self.p_value:.2f})")
        if self.judged.round_trips < MIN_ROUND_TRIPS:
            reasons.append(f"it only traded {self.judged.round_trips} times")
        return (
            f"The best of {self.n_candidates} candidates was {self.winner.label}, "
            f"which beat holding by {self.winner.versus_holding:+.0%} on the half "
            f"it was chosen on. On the sealed half "
            + ", and ".join(reasons)
            + ". The search found nothing."
        )


def _score(
    label: str, family: str, signal: pd.Series, close: pd.Series,
    config: BacktestConfig,
) -> Score:
    result = run_backtest(close, signal, config, name=label)
    hold = run_backtest(close, buy_and_hold(close.index), config, name="hold")
    positions = result.positions
    entries = int(((positions > 0) & (positions.shift(1).fillna(0.0) <= 0)).sum())
    return Score(
        label=label,
        family=family,
        final=float(result.equity.iloc[-1]),
        hold_final=float(hold.equity.iloc[-1]),
        sharpe=float(result.metrics.get("sharpe", float("nan"))),
        round_trips=entries,
        exposure=float((positions > 0).mean()),
    )


def search(
    close: pd.Series,
    *,
    config: BacktestConfig | None = None,
    train_fraction: float = TRAIN_FRACTION,
    n_permutations: int = 2000,
    seed: int = 20261221,
) -> SearchResult:
    """Choose on the older half, judge once on the newer half.

    The signal for every candidate is built from the WHOLE series and then
    cut, rather than rebuilt on each half. That is deliberate: a 200-day
    average needs 200 days of run-up, and restarting it at the split would
    hand the test half a different rule from the one that was chosen. No
    future data reaches a past day either way - every window looks backwards.
    """
    config = config or BacktestConfig()
    close = close.astype(float).sort_index()
    close = close[~close.index.duplicated(keep="last")]

    cut = int(len(close) * train_fraction)
    if cut < 400 or len(close) - cut < 400:
        raise ValueError(
            f"{len(close)} days is not enough to split into two halves that "
            "can each carry a 200-day average"
        )
    split_date = close.index[cut]
    train_close = close.iloc[:cut]
    test_close = close.iloc[cut:]

    all_candidates = candidates()
    scored: list[tuple[Score, callable]] = []
    for family, label, make in all_candidates:
        signal = make(close)
        train_score = _score(label, family, signal.iloc[:cut], train_close, config)
        if train_score.round_trips < MIN_ROUND_TRIPS:
            continue
        scored.append((train_score, make))

    if not scored:
        raise ValueError("no candidate traded often enough to be scored")

    # Chosen on the training half by risk-adjusted return, not by final
    # equity: picking the biggest number favours whichever rule happened to
    # be holding during the one move that made the decade.
    scored.sort(key=lambda pair: pair[0].sharpe, reverse=True)
    winner_score, winner_make = scored[0]

    # The sealed half, touched once.
    winner_signal = winner_make(close).iloc[cut:]
    judged = _score(
        winner_score.label, winner_score.family, winner_signal, test_close, config
    )
    judged_run = run_backtest(test_close, winner_signal, config, name=winner_score.label)
    edge = edge_test(
        judged_run.positions,
        test_close.pct_change().fillna(0.0),
        cost_rate=config.cost_rate,
        n_permutations=n_permutations,
        seed=seed,
        periods_per_year=config.periods_per_year,
    )

    return SearchResult(
        split_date=split_date,
        train_days=len(train_close),
        test_days=len(test_close),
        n_candidates=len(scored),
        winner=winner_score,
        judged=judged,
        p_value=float(edge.p_value),
        hold_test_final=judged.hold_final,
        runners_up=[score for score, _ in scored[1:6]],
    )


def table(result: SearchResult) -> pd.DataFrame:
    """Chosen-versus-judged, the only table worth printing."""
    return pd.DataFrame([
        {
            "half": "chosen on (older)",
            "days": result.train_days,
            "rule": round(result.winner.final, 2),
            "holding": round(result.winner.hold_final, 2),
            "rule minus holding": f"{result.winner.versus_holding:+.0%}",
            "round trips": result.winner.round_trips,
        },
        {
            "half": "judged on (sealed)",
            "days": result.test_days,
            "rule": round(result.judged.final, 2),
            "holding": round(result.hold_test_final, 2),
            "rule minus holding": f"{result.judged.versus_holding:+.0%}",
            "round trips": result.judged.round_trips,
        },
    ])
