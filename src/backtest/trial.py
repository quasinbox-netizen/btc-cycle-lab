"""A challenger rule, put on trial in public from a fixed date.

The published portfolio follows the 50/200 crossover, and it loses to simply
holding. A search over six families of rules (see `backtest.search`) turned up
a better-looking one: hold while the price is above its own 50-day average.
On the sealed half of history it beat holding by about three quarters, and it
beat its own randomly shifted timings.

That is not a reason to publish it as a result, and this module exists to make
sure it is not published as one. The rule was CHOSEN by looking at the past.
Any number computed over that past is contaminated by the choice, however the
split was arranged, because the families, the grid and the split itself were
all picked by someone who had already seen the decade.

So the only number this module will produce is a forward one. The trial starts
on a date written into the code, the portfolio holds nothing before it, and
every day that passes adds evidence that could not have been fitted. If the
rule is real, it will show here. If it was the shape of one drawdown, that
will show here too.

THREE RULES THIS MODULE ENFORCES

1. Nothing before the start date. `run_trial` refuses to value a day earlier
   than TRIAL_START, so no backfilled curve can appear by accident.
2. The provenance travels with the number. `provenance()` returns the sentence
   that has to appear anywhere the trial's equity is shown.
3. The incumbent is not replaced. The trial runs alongside, on its own
   capital, and the published claim of the project does not change until the
   forward record says something.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backtest.paper import PaperRun, run_paper, target_weights
from backtest.search import _above_average

# The day the challenger started earning its record. Changing this backdates a
# live trial, which is the one thing it exists not to do, so it is a constant
# and a test pins it.
TRIAL_START = pd.Timestamp("2026-12-21")

# The rule, and the one parameter it has.
WINDOW = 50
CHALLENGER_LABEL = "price above its 50-day average"

# What the trial starts with. The incumbent portfolio began with the same
# amount, so the two can be read side by side once enough time has passed.
TRIAL_CAPITAL = 10_000.0


def provenance() -> str:
    """The sentence that must accompany any figure from this trial."""
    return (
        f"On trial since {TRIAL_START.date()}. This rule was chosen by "
        "searching past data, so its record before that date would mean "
        "nothing and is not shown. Only the days since count."
    )


@dataclass(frozen=True)
class Trial:
    """The challenger's forward record, and nothing else."""

    run: PaperRun
    start: pd.Timestamp
    label: str

    @property
    def days(self) -> int:
        return int(len(self.run.equity))

    @property
    def equity(self) -> float:
        return float(self.run.equity.iloc[-1]) if self.days else TRIAL_CAPITAL

    @property
    def hold(self) -> float:
        return float(self.run.hold.iloc[-1]) if self.days else TRIAL_CAPITAL

    @property
    def versus_holding(self) -> float:
        return self.equity / self.hold - 1.0 if self.hold > 0 else 0.0

    def too_early_to_read(self, *, needed: int = 180) -> bool:
        """A few weeks of a trial is a weather report, not a record."""
        return self.days < needed

    def headline(self) -> str:
        if self.days == 0:
            return (
                f"The trial of '{self.label}' starts on {self.start.date()}. "
                "There is nothing to show yet, which is the point."
            )
        standing = (
            f"ahead of simply holding by {self.versus_holding:.0%}"
            if self.versus_holding > 0
            else f"behind simply holding by {abs(self.versus_holding):.0%}"
        )
        line = (
            f"{self.days} days into the trial, '{self.label}' is {standing} "
            f"(${self.equity:,.0f} against ${self.hold:,.0f})."
        )
        if self.too_early_to_read():
            line += (
                " That is too short to mean anything yet - it is printed so "
                "that it cannot be quietly dropped if it goes the wrong way."
            )
        return line


def direction(close: pd.Series) -> pd.Series:
    """Hold while the price is above its 50-day average, otherwise stand aside."""
    return _above_average(close, WINDOW)


def run_trial(
    close: pd.Series,
    size: pd.Series,
    *,
    cost_rate: float,
    capital: float = TRIAL_CAPITAL,
    start: pd.Timestamp | None = None,
) -> Trial:
    """The challenger's portfolio, valued only from the trial's start onwards.

    `size` is the same volatility-based position sizing the published
    portfolio uses: the two differ in direction and in nothing else, so a
    difference between them cannot be put down to one being sized better.
    """
    start = pd.Timestamp(start or TRIAL_START)
    close = close.astype(float).sort_index()
    close = close[~close.index.duplicated(keep="last")]

    # The signal is built from the whole series - a 50-day average needs its
    # run-up - but no day before the start is ever valued.
    weights = target_weights(direction(close), size)
    run = run_paper(
        close, weights, capital=capital, cost_rate=cost_rate, start=start
    )
    if len(run.equity) and run.equity.index[0] < start:
        raise AssertionError(
            "the trial valued a day before it started; that would backdate it"
        )
    return Trial(run=run, start=start, label=CHALLENGER_LABEL)


def payload(trial: Trial) -> dict:
    """What the site is allowed to publish about the trial."""
    trades = trial.run.trades
    if not trades.empty:
        trades = trades.assign(date=trades["date"].dt.strftime("%Y-%m-%d"))
    return {
        "label": trial.label,
        "start": trial.start.date().isoformat(),
        "days": trial.days,
        "equity": round(trial.equity, 2),
        "holding": round(trial.hold, 2),
        "versus_holding": round(trial.versus_holding, 4),
        "too_early": trial.too_early_to_read(),
        "headline": trial.headline(),
        "provenance": provenance(),
        "trades": trades.to_dict("records"),
    }
