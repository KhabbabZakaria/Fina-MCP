"""Short-term behaviour analysis for a single ticker, built on yfinance.

Same principle as FinanceAiAgent: every figure is computed here with
pandas/numpy, never estimated by a language model. The result is an
`Analysis` -- the formatted text, with the numbers behind it in `.facts`, so a
caller (an MCP client, a critic pass) can reason over exact values instead of
re-parsing prose.

Moves are judged against the stock's own normal volatility rather than fixed
percentage thresholds: a 3% week is noise for a volatile name and news for a
utility. Working on trading-day rows means weekends and holidays need no
calendar walk-back.
"""
import math

import numpy as np
import pandas as pd
import yfinance as yf

HISTORY_PERIOD = "1y"       # context for the 50-day average and the volatility baseline
BASELINE_DAYS = 60          # sessions before the window that define "normal" for this stock
MIN_BASELINE_DAYS = 20      # below this, fall back to fixed thresholds
VOLUME_BASELINE_DAYS = 20
RSI_PERIOD = 14
TRADING_DAYS_PER_YEAR = 252
MIN_DAYS, MAX_DAYS = 3, 60  # fewer than 3 returns gives no meaningful dispersion

CURRENCY_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹", "JPY": "¥"}


class Analysis(str):
    """The formatted analysis, with the figures behind it attached as `.facts`.

    Subclasses str so callers can treat it as plain text; `.facts` lets a
    downstream step reason over exact numbers without re-parsing the prose.
    """

    def __new__(cls, text: str, facts: dict):
        obj = super().__new__(cls, text)
        obj.facts = facts
        return obj


def get_stock_data(ticker: str, period: str = HISTORY_PERIOD) -> pd.DataFrame:
    """Daily OHLCV bars for `ticker`, oldest first; empty if the symbol is unknown.

    Prices are split- and dividend-adjusted so returns are comparable across the
    window. Currency, name and today's regular session times go in `.attrs`.
    """
    t = yf.Ticker(ticker)
    data = t.history(period=period, auto_adjust=True)
    if data.empty:
        return data
    data = data[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])

    # Metadata only improves the wording (currency, session state); a failure
    # fetching it must not take the analysis down with it.
    try:
        meta = t.history_metadata or {}
    except Exception:
        meta = {}
    data.attrs["currency"] = meta.get("currency")
    data.attrs["name"] = meta.get("longName") or meta.get("shortName")
    data.attrs["session"] = (meta.get("currentTradingPeriod") or {}).get("regular")
    return data


def analyze_stock(ticker: str, days: int = 5) -> Analysis:
    """Analyse how `ticker` has behaved over its last `days` trading days."""
    ticker = ticker.strip().upper()
    if not MIN_DAYS <= days <= MAX_DAYS:
        raise ValueError(f"days must be between {MIN_DAYS} and {MAX_DAYS}, got {days}")

    data = get_stock_data(ticker)
    if data.empty:
        return Analysis(
            f"No data returned for {ticker}. The symbol may be wrong or delisted "
            "(Yahoo Finance format, e.g. BRK-B, ^GSPC, RELIANCE.NS), or Yahoo Finance "
            "may be unreachable.",
            {"kind": "stock_behaviour", "ticker": ticker, "error": "no_data"},
        )
    if len(data) < days + 1:
        return Analysis(
            f"Only {len(data)} trading days of history for {ticker}; "
            f"need at least {days + 1} to analyse {days} days.",
            {"kind": "stock_behaviour", "ticker": ticker, "error": "insufficient_history"},
        )

    facts = compute_facts(data, days)
    facts["ticker"] = ticker
    return Analysis(render(facts), facts)


def compute_facts(data: pd.DataFrame, days: int) -> dict:
    """Every figure for the last `days` rows of `data`, as plain Python values.

    No network access, so it can be tested on a synthetic frame. `data` needs
    at least days + 1 rows: the extra one is the close the window starts from.
    """
    close = data["Close"].astype(float)
    prev_close = close.shift(1)
    pct_ret = close.pct_change()
    log_ret = np.log(close).diff()

    window = data.iloc[-days:]
    w_ret = pct_ret.iloc[-days:]
    w_log = log_ret.iloc[-days:]
    ref_close = float(close.iloc[-days - 1])
    last_close = float(close.iloc[-1])
    period_log = math.log(last_close / ref_close)

    # "Normal" is the sessions *before* the window, so the window is not
    # judged against itself.
    base_log = log_ret.iloc[:-days].dropna().iloc[-BASELINE_DAYS:]
    daily_sigma = _realized(base_log) if len(base_log) >= MIN_BASELINE_DAYS else 0.0
    if daily_sigma > 0:
        typical_move = daily_sigma * math.sqrt(days)
        move_ratio = period_log / typical_move
        baseline_vol = daily_sigma * math.sqrt(TRADING_DAYS_PER_YEAR)
    else:
        daily_sigma = typical_move = move_ratio = baseline_vol = None

    # Trend fit on log price: slope is the average daily drift, R² how
    # consistently price followed it (1 = a straight line, 0 = no direction).
    y = np.log(close.iloc[-days - 1:].to_numpy())
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    ss_res = float(((y - (slope * x + intercept)) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    window_vol = _realized(w_log) * math.sqrt(TRADING_DAYS_PER_YEAR)
    vol_ratio = window_vol / baseline_vol if baseline_vol else None

    day_range = (data["High"] - data["Low"]) / prev_close
    base_range = day_range.iloc[:-days].dropna().iloc[-BASELINE_DAYS:]

    sma20 = _last(close.rolling(20).mean())
    sma50 = _last(close.rolling(50).mean())

    volume = data["Volume"].astype(float)
    base_volume = _num(volume.iloc[:-days].iloc[-VOLUME_BASELINE_DAYS:].mean())
    w_volume = volume.iloc[-days:]
    has_volume = bool(base_volume and base_volume > 0 and w_volume.sum() > 0)
    moved_volume = w_volume[w_ret != 0].sum()
    up_volume_share = (
        float(w_volume[w_ret > 0].sum() / moved_volume) if has_volume and moved_volume > 0 else None
    )

    rows, events = [], []
    for ts, bar in window.iterrows():
        date = ts.strftime("%Y-%m-%d")
        ret = float(pct_ret.loc[ts])
        gap = float(bar["Open"] / prev_close.loc[ts] - 1)
        rel_volume = float(bar["Volume"] / base_volume) if has_volume else None
        span = bar["High"] - bar["Low"]
        rows.append({
            "date": date,
            "open": float(bar["Open"]),
            "high": float(bar["High"]),
            "low": float(bar["Low"]),
            "close": float(bar["Close"]),
            "change": ret,
            "gap": gap,
            "volume": float(bar["Volume"]),
            "rel_volume": rel_volume,
            "close_location": float((bar["Close"] - bar["Low"]) / span) if span > 0 else None,
        })
        # "Notable" is relative to the stock's normal daily move, floored at 1%
        # so a very calm stock does not flag every flicker.
        notable = max(0.01, daily_sigma or 0.0)
        if abs(gap) >= notable:
            events.append(f"{date}: gapped {'up' if gap > 0 else 'down'} {abs(gap):.2%} at the open")
        if daily_sigma and abs(ret) >= 2 * daily_sigma:
            events.append(f"{date}: {ret:+.2%} close-to-close, over twice a typical daily move")
        if rel_volume is not None and rel_volume >= 1.5:
            events.append(f"{date}: heavy volume, {rel_volume:.1f}x the 20-day average")

    close_locations = [r["close_location"] for r in rows if r["close_location"] is not None]
    period_high, period_low = float(window["High"].max()), float(window["Low"].min())

    facts = {
        "kind": "stock_behaviour",
        "name": data.attrs.get("name"),
        "currency": data.attrs.get("currency"),
        "days": days,
        "start_date": rows[0]["date"],
        "end_date": rows[-1]["date"],
        "session_in_progress": _session_in_progress(data),
        "reference_close": ref_close,
        "last_close": last_close,
        "period_change": last_close / ref_close - 1,
        "typical_move": typical_move,
        "move_vs_typical": move_ratio,
        "up_days": int((w_ret > 0).sum()),
        "down_days": int((w_ret < 0).sum()),
        "streak": _streak(pct_ret),
        "period_high": period_high,
        "period_high_date": window["High"].idxmax().strftime("%Y-%m-%d"),
        "period_low": period_low,
        "period_low_date": window["Low"].idxmin().strftime("%Y-%m-%d"),
        "range_position": (last_close - period_low) / (period_high - period_low)
        if period_high > period_low else None,
        "best_day": rows[int(np.argmax([r["change"] for r in rows]))]["date"],
        "best_day_change": float(w_ret.max()),
        "worst_day": rows[int(np.argmin([r["change"] for r in rows]))]["date"],
        "worst_day_change": float(w_ret.min()),
        "trend_per_day": math.expm1(slope),
        "trend_r_squared": r_squared,
        "sma20": sma20,
        "sma50": sma50,
        "vs_sma20": last_close / sma20 - 1 if sma20 else None,
        "vs_sma50": last_close / sma50 - 1 if sma50 else None,
        "rsi14": _rsi(close, RSI_PERIOD),
        "window_volatility": window_vol,
        "baseline_volatility": baseline_vol,
        "vol_ratio": vol_ratio,
        "avg_intraday_range": _num(day_range.iloc[-days:].mean()),
        "baseline_intraday_range": _num(base_range.mean()) if len(base_range) else None,
        "avg_close_location": sum(close_locations) / len(close_locations) if close_locations else None,
        "has_volume": has_volume,
        "avg_volume": float(w_volume.mean()) if has_volume else None,
        "baseline_volume": base_volume if has_volume else None,
        "volume_ratio": float(w_volume.mean() / base_volume) if has_volume else None,
        "up_volume_share": up_volume_share,
        "daily": rows,
        "events": events,
    }
    facts["behaviour"] = _classify(facts)
    return facts


def render(f: dict) -> str:
    """Format the facts from `compute_facts` as a readable report."""
    ccy, dp = f["currency"], _decimals(f["last_close"])
    title = f["ticker"] + (f" ({f['name']})" if f.get("name") else "")
    out = [
        f"=== {title}: last {f['days']} trading days ({f['start_date']} to {f['end_date']}) ===",
        f"Behaviour: {f['behaviour']}",
        "",
        "Summary",
        *(f"  {line}" for line in _summary(f)),
        "",
        "Day by day",
        f"  {'Date':<10} {'Open':>10} {'High':>10} {'Low':>10} {'Close':>10} {'Change':>8}"
        + (f" {'Volume':>8} {'Rel vol':>7}" if f["has_volume"] else ""),
    ]
    for r in f["daily"]:
        line = (f"  {r['date']:<10} {r['open']:>10,.{dp}f} {r['high']:>10,.{dp}f} {r['low']:>10,.{dp}f}"
                f" {r['close']:>10,.{dp}f} {r['change']:>+8.2%}")
        if f["has_volume"]:
            line += f" {_human(r['volume']):>8} {r['rel_volume']:>6.2f}x"
        out.append(line)

    out += [
        "",
        "Price action",
        f"  Change over period:  {f['period_change']:+.2%} "
        f"({_money(f['reference_close'], ccy, dp)} -> {_money(f['last_close'], ccy, dp)})",
    ]
    if f["move_vs_typical"] is not None:
        out.append(f"  Move vs normal:      {abs(f['move_vs_typical']):.1f}x a typical "
                   f"{f['days']}-day move (±{f['typical_move']:.2%})")
    out += [
        f"  Up / down days:      {f['up_days']} / {f['down_days']}"
        f"   (current streak: {_streak_text(f['streak'])})",
        f"  Period high / low:   {_money(f['period_high'], ccy, dp)} ({f['period_high_date']}) / "
        f"{_money(f['period_low'], ccy, dp)} ({f['period_low_date']})",
    ]
    if f["range_position"] is not None:
        out.append(f"  Last close sits at:  {f['range_position']:.0%} of the period's range")
    out += [
        f"  Best / worst day:    {f['best_day_change']:+.2%} ({f['best_day']}) / "
        f"{f['worst_day_change']:+.2%} ({f['worst_day']})",
        f"  Trend fit:           {f['trend_per_day']:+.2%} per day, R² {f['trend_r_squared']:.2f}",
        "",
        "Trend context and momentum",
    ]
    for n in (20, 50):
        if f[f"sma{n}"] is not None:
            out.append(f"  {f'{n}-day average:':<21}{_money(f[f'sma{n}'], ccy, dp)} "
                       f"(price {f[f'vs_sma{n}']:+.2%} vs it)")
    if f["sma20"] is not None and f["sma50"] is not None:
        out.append(f"  20-day average is {'above' if f['sma20'] > f['sma50'] else 'below'} the 50-day")
    if f["rsi14"] is not None:
        out.append(f"  RSI-14:              {f['rsi14']:.1f} ({_rsi_text(f['rsi14'])})")

    out += ["", "Volatility"]
    if f["baseline_volatility"] is not None:
        out.append(f"  Annualised:          {f['window_volatility']:.1%} this period vs "
                   f"{f['baseline_volatility']:.1%} over the prior {BASELINE_DAYS} sessions "
                   f"({f['vol_ratio']:.2f}x)")
    else:
        out.append(f"  Annualised:          {f['window_volatility']:.1%} this period "
                   "(not enough history for a baseline)")
    if f["avg_intraday_range"] is not None:
        line = f"  Avg intraday range:  {f['avg_intraday_range']:.2%}"
        if f["baseline_intraday_range"] is not None:
            line += f" vs {f['baseline_intraday_range']:.2%} normally"
        out.append(line)

    out += ["", "Volume"]
    if f["has_volume"]:
        out.append(f"  Average:             {_human(f['avg_volume'])} vs {_human(f['baseline_volume'])} "
                   f"20-day average ({f['volume_ratio']:.2f}x)")
        if f["up_volume_share"] is not None:
            out.append(f"  On up / down days:   {f['up_volume_share']:.0%} / {1 - f['up_volume_share']:.0%}")
    else:
        out.append("  No volume data for this symbol.")

    out += ["", "Notable"]
    out += [f"  - {e}" for e in f["events"]] or ["  - Nothing out of the ordinary."]

    notes = ["Descriptive statistics from daily bars; not a forecast or advice."]
    if f["days"] < 10:
        notes.append(f"With only {f['days']} days, the volatility and trend-fit figures are rough.")
    if f["session_in_progress"]:
        notes.append("Today's session is still open, so the last row's price and volume are incomplete.")
    out += ["", "Note: " + " ".join(notes)]
    return "\n".join(out)


def _summary(f: dict) -> list[str]:
    """Plain-English reading of the facts. Every claim maps to a computed number."""
    days, chg, m = f["days"], f["period_change"], f["move_vs_typical"]
    price = _money(f["last_close"], f["currency"], _decimals(f["last_close"]))
    if chg == 0:
        s = [f"{f['ticker']} finished the last {days} trading days unchanged at {price}."]
    else:
        s = [f"{f['ticker']} {'rose' if chg > 0 else 'fell'} {abs(chg):.2%} over the last "
             f"{days} trading days, closing at {price}."]
    if m is not None:
        size = ("within normal noise" if abs(m) < 1
                else "a notable move" if abs(m) < 2 else "an unusually large move")
        s.append(f"That is {abs(m):.1f}x its typical {days}-day move of ±{f['typical_move']:.1%}, "
                 f"{size} for this stock.")

    line = f"{f['up_days']} of {days} sessions closed higher"
    if abs(f["streak"]) >= 2:
        line += f", and it has {'risen' if f['streak'] > 0 else 'fallen'} {abs(f['streak'])} sessions in a row"
    s.append(line + ".")

    pos = f["range_position"]
    if pos is not None:
        where = ("near the top of" if pos >= 0.75
                 else "near the bottom of" if pos <= 0.25 else "in the middle of")
        s.append(f"It closed {where} the period's range ({pos:.0%} of the way from low to high).")

    cl = f["avg_close_location"]
    if cl is not None and cl >= 0.65:
        s.append("Sessions tended to close near their daily highs, a sign of buying into the close.")
    elif cl is not None and cl <= 0.35:
        s.append("Sessions tended to close near their daily lows, a sign of selling into the close.")

    averages = [f"{'above' if f[f'vs_sma{n}'] >= 0 else 'below'} its {n}-day average ({f[f'vs_sma{n}']:+.1%})"
                for n in (20, 50) if f[f"vs_sma{n}"] is not None]
    if averages:
        s.append("Price is " + " and ".join(averages) + ".")
    if f["rsi14"] is not None:
        s.append(f"RSI-14 is {f['rsi14']:.1f}: {_rsi_text(f['rsi14'])}.")

    vr = f["vol_ratio"]
    if vr is not None:
        mood = ("smaller than usual" if vr <= 0.75
                else "larger than usual" if vr >= 1.33 else "about their usual size")
        s.append(f"Daily swings were {mood} ({f['window_volatility']:.0%} annualised "
                 f"vs {f['baseline_volatility']:.0%} normally).")

    if f["has_volume"]:
        r = f["volume_ratio"]
        part = "heavier than" if r >= 1.2 else "lighter than" if r <= 0.8 else "in line with"
        line = f"Volume ran {r:.2f}x its 20-day average, {part} normal"
        if f["up_volume_share"] is not None:
            line += f", with {f['up_volume_share']:.0%} of it on up days"
        s.append(line + ".")
        if m is not None and abs(m) >= 1:
            if r <= 0.8:
                s.append("The move came on light volume, so fewer participants are behind it.")
            elif r >= 1.2:
                s.append("Above-normal volume means the move had broad participation.")
    return s


def _classify(f: dict) -> str:
    m, change = f["move_vs_typical"], f["period_change"]
    if m is None:
        # No volatility baseline (e.g. a recent listing): fixed thresholds instead.
        if abs(change) < 0.01:
            return "Stable"
        if abs(change) > 0.02:
            return "Strong uptrend" if change > 0 else "Strong downtrend"
        return "Moderate movement"

    vr = f["vol_ratio"]
    if abs(m) < 1:
        if vr is not None and vr >= 1.5:
            return "Choppy: large daily swings with little net progress"
        if vr is not None and vr <= 0.67:
            return "Quiet: tight, low-volatility trading"
        return "Range-bound: net move within normal noise"
    shape = "steady" if f["trend_r_squared"] >= 0.6 else "uneven"
    if abs(m) >= 2:
        return f"{'Strong rally' if m > 0 else 'Sharp sell-off'} ({shape})"
    return f"{'Uptrend' if m > 0 else 'Downtrend'} ({shape})"


def _realized(log_returns: pd.Series) -> float:
    """Daily realized volatility: root-mean-square of returns, not demeaned.

    A standard deviation subtracts the mean, so a steady trend of large daily
    moves would read as "calm". Over a short window the size of the moves is
    the question, so the mean stays in.
    """
    r = log_returns.dropna().to_numpy()
    return float(np.sqrt(np.mean(r ** 2))) if len(r) else 0.0


def _rsi(close: pd.Series, period: int) -> float | None:
    """Wilder's RSI at the last bar."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean().iloc[-1]
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean().iloc[-1]
    if np.isnan(gain) or np.isnan(loss):
        return None
    if loss == 0:
        return 100.0 if gain > 0 else 50.0
    return float(100 - 100 / (1 + gain / loss))


def _rsi_text(rsi: float) -> str:
    if rsi >= 70:
        return "overbought territory"
    if rsi <= 30:
        return "oversold territory"
    return "positive momentum" if rsi >= 50 else "weak momentum"


def _streak(returns: pd.Series) -> int:
    """Sessions in a row, ending at the last bar, moving the same way: +n up, -n down."""
    signs = np.sign(returns.dropna().to_numpy())
    if len(signs) == 0 or signs[-1] == 0:
        return 0
    n = 0
    for s in signs[::-1]:
        if s != signs[-1]:
            break
        n += 1
    return int(n * signs[-1])


def _streak_text(streak: int) -> str:
    if streak == 0:
        return "none"
    return f"{abs(streak)} {'up' if streak > 0 else 'down'}"


def _session_in_progress(data: pd.DataFrame) -> bool:
    """True when the last bar is today's session and the market has not closed."""
    session = data.attrs.get("session") or {}
    start, end = session.get("start"), session.get("end")
    if not (isinstance(start, pd.Timestamp) and isinstance(end, pd.Timestamp)):
        return False
    now = pd.Timestamp.now(tz=start.tz)
    return start <= now < end and data.index[-1].date() == now.date()


def _last(series: pd.Series) -> float | None:
    return _num(series.iloc[-1]) if len(series) else None


def _num(x) -> float | None:
    """A plain float, or None for NaN -- keeps `.facts` JSON-serialisable."""
    x = float(x)
    return None if math.isnan(x) else x


def _decimals(price: float) -> int:
    """Two decimals hide the moves of FX pairs and sub-$10 stocks; use four there."""
    return 4 if abs(price) < 10 else 2


def _money(x: float, currency: str | None, dp: int = 2) -> str:
    symbol = CURRENCY_SYMBOLS.get(currency or "")
    if symbol:
        return f"{symbol}{x:,.{dp}f}"
    return f"{x:,.{dp}f} {currency}" if currency else f"{x:,.{dp}f}"


def _human(n: float) -> str:
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= size:
            return f"{n / size:.1f}{unit}"
    return f"{n:.0f}"
