"""The timing rule, tried on three coins that have no halving.

Everything else in this project asks one question about one asset: does the
Bitcoin halving cycle, or any of the popular ideas built on it, beat guessing?
The answer so far is no. That answer has a weakness, and this module exists to
attack it: it was measured on a single price history. A rule can fail on one
asset by bad luck as easily as it can succeed on one by bad luck.

So the same rule is run somewhere it was never designed to work. XRP, XLM and
HBAR were not chosen for their stories - they were chosen because none of them
has a halving. All three released their supply up front, so if the 50/200
crossover is really reading a halving cycle, it should behave differently
here. If instead it behaves exactly the same - losing to simply holding, and
no better than random timing - then what it was measuring was never the
halving in the first place.

That is the whole claim this module can support. It is NOT a recommendation to
buy or avoid any of these coins, and it is not a prediction. It is a check on
whether a negative result travels.

What is measured, per coin:

* the rule - a 50/200 moving-average crossover, long or flat, the same one
  scored on Bitcoin, at full weight. Full weight on purpose: the volatility
  sizing used by the published portfolio is a separate component with its own
  (real) skill, and mixing it in here would blur the question. This asks about
  DIRECTION only.
* buy and hold - the thing the rule has to beat to be worth anything.
* random timing - the rule's own position series, circularly shifted a few
  thousand times. A rule that cannot beat its own shuffled self is reading
  noise, whatever its return looks like.

Costs are charged, and the execution lag comes from the backtest engine, which
applies it itself. Nothing here shifts a signal by hand.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backtest.edge import DEFAULT_PERMUTATIONS, edge_test
from backtest.engine import BacktestConfig, run_backtest
from backtest.strategies import buy_and_hold, trend_following

# Plain names, so a table does not have to be decoded. The reason each coin is
# here is the same: no halving, no scheduled supply shock to read a cycle off.
COIN_NAMES = {
    "BTCUSD": "Bitcoin",
    "XRPUSD": "XRP",
    "XLMUSD": "Stellar (XLM)",
    "HBARUSD": "Hedera (HBAR)",
}

# Bitcoin is in the comparison as the benchmark, not as a subject: it is the
# asset the rule was built and scored on, so it shows what "the usual result"
# looks like when the same code runs on the same day.
OUT_OF_SAMPLE = ("XRPUSD", "XLMUSD", "HBARUSD")

# A 200-day average needs 200 days before it says anything, and a handful of
# crossings is not a sample. Below this a coin is reported as too young rather
# than scored.
MIN_DAYS = 400


@dataclass(frozen=True)
class CoinResult:
    """One coin, one rule, scored against holding and against random timing."""

    symbol: str
    name: str
    first_day: pd.Timestamp
    last_day: pd.Timestamp
    days: int
    rule_final: float
    hold_final: float
    rule_return: float          # total, as a fraction of the starting capital
    hold_return: float
    round_trips: int
    days_in_market: float       # fraction of days the rule held the coin
    p_value: float              # rule vs its own random timings, one-sided
    observed_sharpe: float
    random_sharpe: float        # mean of the shuffled versions

    @property
    def beat_holding(self) -> bool:
        return self.rule_final > self.hold_final

    @property
    def beat_random(self) -> bool:
        """Better than its own shuffled self at the 5% level."""
        return self.p_value < 0.05

    @property
    def shortfall(self) -> float:
        """How much the rule gave up against holding, as a fraction."""
        if self.hold_final <= 0:
            return 0.0
        return self.rule_final / self.hold_final - 1.0

    def verdict(self) -> str:
        """One sentence, in words, with no room to read it as advice."""
        against_hold = (
            f"beat holding by {self.shortfall:.0%}" if self.beat_holding
            else f"lost to holding by {abs(self.shortfall):.0%}"
        )
        against_random = (
            "and beat its own random timings"
            if self.beat_random
            else "and was no better than random timing"
        )
        return f"{self.name}: the rule {against_hold} {against_random}."


def score_coin(
    symbol: str,
    close: pd.Series,
    *,
    fast: int = 50,
    slow: int = 200,
    config: BacktestConfig | None = None,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 20261220,
) -> CoinResult:
    """Run the crossover on one coin and score it two ways.

    `close` is a daily close series indexed by date. The rule is long when the
    fast average is above the slow one and flat otherwise, which is exactly
    what `trend_following` produces; the engine lags it by a day before any
    money moves.
    """
    config = config or BacktestConfig()
    close = close.astype(float).sort_index()
    close = close[~close.index.duplicated(keep="last")]
    if len(close) < MIN_DAYS:
        raise ValueError(
            f"{symbol} has {len(close)} days of history; "
            f"{MIN_DAYS} are needed before a {slow}-day average means anything"
        )

    signal = trend_following(close, fast=fast, slow=slow)
    rule = run_backtest(close, signal, config, name=f"trend_{fast}_{slow}")
    hold = run_backtest(close, buy_and_hold(close.index), config, name="buy_and_hold")

    returns = close.pct_change().fillna(0.0)
    edge = edge_test(
        rule.positions,
        returns,
        cost_rate=config.cost_rate,
        n_permutations=n_permutations,
        seed=seed,
        periods_per_year=config.periods_per_year,
    )

    return CoinResult(
        symbol=symbol,
        name=COIN_NAMES.get(symbol, symbol),
        first_day=close.index[0],
        last_day=close.index[-1],
        days=len(close),
        rule_final=float(rule.equity.iloc[-1]),
        hold_final=float(hold.equity.iloc[-1]),
        rule_return=float(rule.equity.iloc[-1] / config.initial_equity - 1.0),
        hold_return=float(hold.equity.iloc[-1] / config.initial_equity - 1.0),
        round_trips=int(edge.n_trades),
        days_in_market=float(edge.exposure),
        p_value=float(edge.p_value),
        observed_sharpe=float(edge.observed),
        random_sharpe=float(edge.null_mean),
    )


def score_all(
    closes: dict[str, pd.Series],
    **kwargs,
) -> list[CoinResult]:
    """Score every coin handed in, Bitcoin first if it is among them."""
    order = [s for s in ("BTCUSD", *OUT_OF_SAMPLE) if s in closes]
    order += [s for s in closes if s not in order]
    return [score_coin(symbol, closes[symbol], **kwargs) for symbol in order]


def table(results: list[CoinResult]) -> pd.DataFrame:
    """The comparison as a frame, with column names a reader can parse."""
    return pd.DataFrame(
        [
            {
                "coin": r.name,
                "from": r.first_day.date().isoformat(),
                "days": r.days,
                "rule": round(r.rule_final, 2),
                "holding": round(r.hold_final, 2),
                "rule minus holding": f"{r.shortfall:+.0%}",
                "in the market": f"{r.days_in_market:.0%}",
                "round trips": r.round_trips,
                "beat random timing": "yes" if r.beat_random else "no",
                "p": round(r.p_value, 3),
            }
            for r in results
        ]
    )


def summary(results: list[CoinResult]) -> str:
    """What the set of coins says together - the only claim worth publishing.

    A single coin proves nothing either way. The finding, if there is one, is
    in whether the result repeats.
    """
    tried = [r for r in results if r.symbol in OUT_OF_SAMPLE]
    if not tried:
        return "No coin outside Bitcoin was scored, so there is nothing to generalise."

    beat_hold = [r.name for r in tried if r.beat_holding]
    beat_random = [r.name for r in tried if r.beat_random]
    lines = [r.verdict() for r in results]

    if not beat_hold and not beat_random:
        lines.append(
            f"On all {len(tried)} coins without a halving the rule did the same "
            "thing it does on Bitcoin: it lost to holding and it was no better "
            "than shuffling its own trades. A rule that fails identically on "
            "assets with no halving was never reading the halving."
        )
    elif beat_random:
        lines.append(
            "Careful: the rule beat its own random timings on "
            + ", ".join(beat_random)
            + ". One result at the 5% level across a handful of coins is what "
            "chance produces anyway, so this is a reason to look again, not a "
            "finding."
        )
    else:
        lines.append(
            "The rule beat holding on "
            + ", ".join(beat_hold)
            + " without beating random timing, which means it got the market's "
            "direction for free rather than from the rule."
        )
    return "\n".join(lines)
