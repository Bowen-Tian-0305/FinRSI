"""Long-only, isolated cash sleeves. Each supplied row represents one trading session."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from math import sqrt
from statistics import fmean, stdev

from .pit_guard import code, day, number

ZERO = Decimal(0)
LOT = 100


def _decimal(value):
    return Decimal(str(number(value)))


def _price(value):
    try:
        price = _decimal(value)
    except (ValueError, OverflowError):
        return None
    return price if price > 0 else None


@dataclass(frozen=True)
class Costs:
    commission: float = .0003
    minimum: float = 5
    stamp_tax: float = .0005
    slippage: float = .0001

    def __post_init__(self):
        if (_decimal(self.minimum) < 0
                or any(not 0 <= _decimal(x) < 1 for x in (self.commission, self.stamp_tax, self.slippage))):
            raise ValueError("invalid cost")

    def charges(self, gross, side):
        return dict(commission=max(_decimal(self.minimum), gross * _decimal(self.commission)),
                    stamp_tax=gross * _decimal(self.stamp_tax) if side == "sell" else ZERO,
                    slippage=gross * _decimal(self.slippage))


def _size(cash, price, costs):
    """Max lots satisfying BOTH the minimum and proportional commission constraints."""
    slip = _decimal(costs.slippage)
    gross = min((cash - _decimal(costs.minimum)) / (1 + slip),
                cash / (1 + slip + _decimal(costs.commission)))
    return max(0, int(gross // (price * LOT))) * LOT


def performance(nav, sessions_per_year=252):
    """Initial NAV followed by each session close. Zero risk-free rate."""
    if type(sessions_per_year) is not int or sessions_per_year <= 0:
        raise ValueError("invalid annualization")
    # Ratios of decimal marks preserve zero volatility for constant growth.
    nav = list(map(_decimal, nav))
    if not nav or any(v <= 0 for v in nav):
        raise ValueError("expected positive NAV")
    changes = [float(b / a - 1) for a, b in zip(nav, nav[1:])]
    peak, drawdown = nav[0], ZERO
    for v in nav:
        peak = max(peak, v)
        drawdown = max(drawdown, 1 - v / peak)
    ratio = nav[-1] / nav[0]
    vol = stdev(changes) * sqrt(sessions_per_year) if len(changes) >= 2 else None
    return dict(cumulative_return=float(ratio - 1), max_drawdown=float(drawdown),
                annualized_return=float(ratio) ** (sessions_per_year / len(changes)) - 1 if changes else None,
                annualized_volatility=vol,
                sharpe=fmean(changes) * sessions_per_year / vol if vol else None)


@dataclass
class _Slot:
    cash: Decimal
    symbol: str = ""
    shares: int = 0
    mark: Decimal = ZERO
    due: int = 0
    decision_date: str = ""
    pending: bool = False

    def clear(self):
        self.symbol = ""
        self.shares = 0
        self.pending = False


def _blocked(bar, side, price):
    if bar.get("suspended"):
        return "suspended"
    if side == "buy" and bar.get("limit_up"):
        return "limit_up"
    if side == "sell" and bar.get("limit_down"):
        return "limit_down"
    if price is None:
        return "missing_open" if side == "buy" else "missing_close"


def backtest(sessions, *, initial_cash=100000, slots=5, costs=Costs(), sessions_per_year=252):
    """Size at t close, fill at t+1 open, sell at t+h close or first tradable close after it.

    Input: sorted {date, bars: {symbol: {open, close, suspended, limit_up, limit_down}},
    signals: [{symbol, horizon_sessions}]}. Signal order is the precommitted priority.
    """
    capital = _decimal(initial_cash)
    if type(slots) is not int or slots <= 0 or capital <= 0:
        raise ValueError("invalid capital or slot count")
    part = (capital / slots).quantize(Decimal(".01"), rounding=ROUND_DOWN)
    if not part:
        raise ValueError("insufficient capital")
    book = [_Slot(part) for _ in range(slots)]
    book[-1].cash += capital - part * slots
    trades, blocked, bad, curve = [], [], [], []
    totals = dict(commission=ZERO, stamp_tax=ZERO, slippage=ZERO)
    turnover = ZERO
    previous = None

    def execute(slot, index, bar, side, price):
        nonlocal turnover
        order = dict(date=date, decision_date=slot.decision_date, symbol=slot.symbol,
                     side=side, slot=index, shares=slot.shares)
        reason = _blocked(bar, side, price)
        if not reason:
            gross = price * slot.shares
            fees = costs.charges(gross, side)
            delta = (gross if side == "sell" else -gross) - sum(fees.values())
            if slot.cash + delta < 0:
                reason = "insufficient_cash"
        if reason:
            blocked.append(dict(order, reason=reason))
            if reason.startswith("missing"):
                bad.append(blocked[-1])
            return False
        slot.cash += delta
        turnover += gross
        for k, v in fees.items():
            totals[k] += v
        trades.append(dict(order, price=float(price), gross=float(gross),
                           cash_after=float(slot.cash), **{k: float(v) for k, v in fees.items()}))
        return True

    for t, session in enumerate(sessions):
        date = session["date"]
        current = day(date)
        if previous is not None and current <= previous:
            raise ValueError("sessions must be strictly chronological")
        previous = current
        bars = session["bars"]
        for index, slot in enumerate(book):
            if not slot.symbol:
                continue
            bar = bars.get(slot.symbol) or {}
            if slot.pending:
                open_next = _price(bar.get("open"))
                if not execute(slot, index, bar, "buy", open_next):
                    slot.clear()  # A missed entry never migrates to a later open.
                    continue
                slot.pending = False
                slot.mark = open_next
            close = _price(bar.get("close"))
            if not bar.get("suspended"):
                if close is not None:
                    slot.mark = close
                elif t < slot.due:
                    bad.append(dict(date=date, symbol=slot.symbol, slot=index, reason="missing_close"))
            if t >= slot.due and execute(slot, index, bar, "sell", close):
                slot.clear()

        cash = sum(s.cash for s in book)
        equity = cash + sum(s.shares * s.mark for s in book)
        curve.append(dict(date=date, cash=float(cash), equity=float(equity), nav=float(equity / capital)))

        # The first free sleeve owns the entire order until cancellation or liquidation.
        for signal in session.get("signals", []):
            symbol = code(signal["symbol"])
            horizon = signal.get("horizon_sessions", 5)
            if type(horizon) is not int or horizon not in (5, 20):
                raise ValueError("invalid holding period")
            bar = bars.get(symbol) or {}
            price = _price(bar.get("close"))
            slot = next((s for s in book if not s.symbol), None)
            reason = None
            if bar.get("suspended"):
                reason = "suspended"
            elif not price:
                reason = "missing_decision_close"
            elif slot is None:
                reason = "no_free_slot"
            else:
                shares = _size(slot.cash, price, costs)
                if not shares:
                    reason = "below_one_lot"
            if reason:
                blocked.append(dict(date=date, symbol=symbol, side="buy", reason=reason))
                if reason == "missing_decision_close":
                    bad.append(blocked[-1])
                continue
            slot.decision_date, slot.symbol = date, symbol
            slot.shares, slot.due, slot.pending = shares, t + horizon, True

    positions = []
    for index, slot in enumerate(book):
        if slot.symbol:
            record = dict(slot=index, symbol=slot.symbol, decision_date=slot.decision_date,
                          shares=slot.shares)
            if slot.pending:
                bad.append(dict(record, reason="missing_next_session"))
            else:
                positions.append(dict(record, mark=float(slot.mark)))
    nav = [1.0] + [row["nav"] for row in curve]
    return dict(initial_cash=float(capital), nav=nav, curve=curve, trades=trades,
                trade_count=len(trades), total_turnover=float(turnover / capital),
                costs={k: float(v) for k, v in totals.items()}, blocked_orders=blocked,
                bad_samples=bad, open_positions=positions, **performance(nav, sessions_per_year))
