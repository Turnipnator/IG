"""Intraday 9 EMA / 20 SMA zone pullback on ES/NQ, 60 days of Yahoo bars.

Pre-registration: research_notes.md, 2026-12-01. Research only; no bot code is touched.
Usage: venv/bin/python scripts/sma_zone_intraday_test.py [--refresh]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parent.parent / "data" / "yahoo_intraday"
MARKETS = {"S&P": ("ES=F", 0.61), "NASDAQ": ("NQ=F", 2.28)}  # ticker, spread in points
RNG = np.random.default_rng(20261201)


def load(ticker: str, interval: str, refresh: bool) -> pd.DataFrame:
    path = CACHE / f"{ticker.replace('=', '_')}_{interval}.csv"
    if path.exists() and not refresh:
        df = pd.read_csv(path, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True)
    else:
        import yfinance as yf
        df = yf.download(ticker, period="60d", interval=interval, auto_adjust=False,
                         progress=False, multi_level_index=False)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        df.index = pd.to_datetime(df.index, utc=True)
        df.to_csv(path)
    df.index = df.index.tz_convert("America/New_York")
    df.columns = [c.lower() for c in df.columns]
    return df[~df.index.duplicated()].sort_index()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l = df["close"], df["high"], df["low"]
    df = df.copy()
    df["ema9"] = c.ewm(span=9, adjust=False).mean()
    df["sma20"] = c.rolling(20).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    up = (df.ema9 > df.sma20) & (df.sma20 > df.sma20.shift(3)) & (df.ema9 > df.ema9.shift())
    dn = (df.ema9 < df.sma20) & (df.sma20 < df.sma20.shift(3)) & (df.ema9 < df.ema9.shift())
    df["up"], df["dn"] = up, dn
    df["long_sig"] = up & (l <= df.ema9) & (c >= df.sma20) & (l.shift() > df.ema9.shift())
    df["short_sig"] = dn & (h >= df.ema9) & (c <= df.sma20) & (h.shift() < df.ema9.shift())
    return df


def in_window(ts, start, end):
    m = ts.hour * 60 + ts.minute
    return start <= m < end


def run(df, spread, start, end, bars_60m, direction):
    """Return (trades, signal forward moves, control rows)."""
    idx = df.index
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr, sma, ema = df.atr.to_numpy(), df.sma20.to_numpy(), df.ema9.to_numpy()
    sig = df.long_sig.to_numpy() if direction == 1 else df.short_sig.to_numpy()
    state = df.up.to_numpy() if direction == 1 else df.dn.to_numpy()
    days = idx.normalize()
    mins = idx.hour * 60 + idx.minute
    n = len(df)
    trades, fwd, ctrl = [], [], []
    busy_until = -1
    for t in range(25, n - 1):
        e = t + 1
        if days[e] != days[t] or not (start <= mins[e] < end) or np.isnan(atr[t]) or atr[t] <= 0:
            continue
        # forward move over 60 minutes of bars, same session only
        k = e + bars_60m - 1
        f = np.nan
        if k < n and days[k] == days[e]:
            f = (c[k] - o[e]) / atr[t]
        if not np.isnan(f):
            ctrl.append((days[e], f, bool(state[t]), bool(sig[t])))  # long-signed raw move
        if not sig[t]:
            continue
        if not np.isnan(f):
            fwd.append((days[e], direction * f))
        if e <= busy_until:
            continue
        entry = o[e]
        if direction == 1:
            stop = min(l[t], sma[t]) - 0.5 * atr[t]
        else:
            stop = max(h[t], sma[t]) + 0.5 * atr[t]
        risk = direction * (entry - stop)
        if risk <= 0:
            continue
        target = entry + direction * 2 * risk
        exit_px, j = None, e
        while j < n and days[j] == days[e] and mins[j] < 16 * 60:
            if direction == 1:
                if o[j] <= stop: exit_px = o[j]
                elif l[j] <= stop: exit_px = stop
                elif h[j] >= target: exit_px = target
            else:
                if o[j] >= stop: exit_px = o[j]
                elif h[j] >= stop: exit_px = stop
                elif l[j] <= target: exit_px = target
            if exit_px is not None:
                break
            j += 1
        if exit_px is None:
            j = min(j, n) - 1
            exit_px = c[j]
        busy_until = j
        gross = direction * (exit_px - entry)
        trades.append(dict(day=days[e], gross_r=gross / risk, net_r=(gross - spread) / risk,
                           cost_r=spread / risk, risk=risk))
    return pd.DataFrame(trades), fwd, ctrl


def day_boot(values_by_day: dict, stat, reps=5000):
    keys = list(values_by_day)
    out = []
    for _ in range(reps):
        pick = RNG.choice(len(keys), len(keys))
        out.append(stat([values_by_day[keys[i]] for i in pick]))
    out = np.array(out, dtype=float)
    out = out[~np.isnan(out)]
    return np.percentile(out, [2.5, 97.5])


def report(label, interval, start, end, bars_60m, direction, refresh, verbose=True):
    all_tr, sig_f, ctrl_f = [], [], []
    for name, (ticker, spread) in MARKETS.items():
        df = prepare(load(ticker, interval, refresh))
        tr, fwd, ctrl = run(df, spread, start, end, bars_60m, direction)
        tr["market"] = name
        all_tr.append(tr)
        sig_f += [(d, v) for d, v in fwd]
        ctrl_f += [(d, direction * v, st, sg) for d, v, st, sg in ctrl]
        span = f"{df.index[0].date()} → {df.index[-1].date()}"
    tr = pd.concat(all_tr, ignore_index=True)
    print(f"\n=== {label} | {interval} | {'LONG' if direction == 1 else 'SHORT'} | {span} ===")
    if tr.empty:
        print("no trades"); return
    days_sorted = sorted(tr.day.unique())
    mid = days_sorted[len(days_sorted) // 2]
    def line(name, g):
        if g.empty: print(f"  {name:<14} n=0"); return
        print(f"  {name:<14} n={len(g):>3}  win {100*(g.net_r>0).mean():4.0f}%  gross {g.gross_r.mean():+.3f}R  "
              f"net {g.net_r.mean():+.3f}R  total net {g.net_r.sum():+6.1f}R  median cost {g.cost_r.median():.3f}R")
    line("pooled", tr)
    for m in MARKETS: line(m, tr[tr.market == m])
    line("first half", tr[tr.day < mid]); line("second half", tr[tr.day >= mid])
    by_day = {d: g.net_r.to_numpy() for d, g in tr.groupby("day")}
    lo, hi = day_boot(by_day, lambda xs: np.concatenate(xs).mean())
    print(f"  net mean R 95% day-bootstrap range: {lo:+.3f} … {hi:+.3f}   (days with trades: {len(by_day)})")
    # forward-move comparison
    s = pd.DataFrame(sig_f, columns=["day", "f"])
    cdf = pd.DataFrame(ctrl_f, columns=["day", "f", "state", "sig"])
    allbars = cdf
    state_ns = cdf[cdf.state & ~cdf.sig]
    print(f"  60-min forward move (ATR): zone entries {s.f.mean():+.3f} (n={len(s)})  "
          f"all bars {allbars.f.mean():+.3f} (n={len(allbars)})  same trend, not zone {state_ns.f.mean():+.3f} (n={len(state_ns)})")
    days = sorted(set(cdf.day))
    sd = {d: g.f.to_numpy() for d, g in s.groupby("day")}
    cd = {d: g.f.to_numpy() for d, g in allbars.groupby("day")}
    td = {d: g.f.to_numpy() for d, g in state_ns.groupby("day")}
    pack = {d: (sd.get(d, np.array([])), cd.get(d, np.array([])), td.get(d, np.array([]))) for d in days}
    def diff(i):
        def f(xs):
            a = np.concatenate([x[0] for x in xs]); b = np.concatenate([x[i] for x in xs])
            return a.mean() - b.mean() if len(a) and len(b) else np.nan
        return f
    lo1, hi1 = day_boot(pack, diff(1)); lo2, hi2 = day_boot(pack, diff(2))
    print(f"  zone − all bars: {s.f.mean()-allbars.f.mean():+.3f} ATR, range {lo1:+.3f} … {hi1:+.3f}")
    print(f"  zone − same trend not zone: {s.f.mean()-state_ns.f.mean():+.3f} ATR, range {lo2:+.3f} … {hi2:+.3f}")


if __name__ == "__main__":
    refresh = "--refresh" in sys.argv
    report("PRIMARY 10:00-12:00 ET", "5m", 600, 720, 12, 1, refresh)
    print("\n---------- secondary, descriptive only ----------")
    report("10:00-12:00 ET", "5m", 600, 720, 12, -1, refresh)
    report("10:00-12:00 ET", "2m", 600, 720, 30, 1, refresh)
    report("10:00-12:00 ET", "2m", 600, 720, 30, -1, refresh)
    report("09:30-10:00 ET", "2m", 570, 600, 30, 1, refresh)
    report("09:30-10:00 ET", "2m", 570, 600, 30, -1, refresh)
