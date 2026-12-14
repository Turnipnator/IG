"""VWAP and previous-day High/Low/Close as intraday levels on S&P and NASDAQ.

Pre-registration: research_notes.md, 2026-12-14. Research only; no bot code is touched.
Data A: IG 5m archive copied from the VPS into data/pd_vwap/ (no volume).
Data B: Yahoo ES=F / NQ=F 5m with volume, 60 days.  Data C: Yahoo SPY / QQQ 1h, 730 days.
Usage: venv/bin/python scripts/vwap_pd_levels_test.py
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "pd_vwap"
RNG = np.random.default_rng(20261214)
SPREAD = {"S&P": 0.61, "NASDAQ": 2.28}
IG = {"S&P": "IX.D.SPTRD.DAILY.IP", "NASDAQ": "IX.D.NASDAQ.CASH.IP"}
FUT = {"S&P": "ES=F", "NASDAQ": "NQ=F"}
ETF = {"S&P": "SPY", "NASDAQ": "QQQ"}
STOP_U, TGT_U = 0.25, 0.50
N_PERM, N_BOOT = 500, 20000
BONF = 0.05 / 8
SHIFTS = (-0.45, -0.30, -0.15, 0.15, 0.30, 0.45)


# ---------- data ----------
def load_ig(epic):
    rows = [json.loads(x) for x in open(DATA / f"{epic}.jsonl") if x.strip()]
    df = pd.DataFrame(rows)
    idx = pd.to_datetime(df.pop("timestamp")).dt.tz_localize(
        "Europe/London", ambiguous="NaT", nonexistent="NaT")
    df.index = pd.DatetimeIndex(idx)
    df = df[df.index.notna()]
    df.index = df.index.tz_convert("America/New_York")
    return df[~df.index.duplicated()].sort_index()[["open", "high", "low", "close", "volume"]]


def load_yahoo(ticker, interval, period):
    path = DATA / f"{ticker.replace('=', '_')}_{interval}.csv"
    if path.exists():
        df = pd.read_csv(path, index_col=0)
    else:
        import yfinance as yf
        df = yf.download(ticker, period=period, interval=interval, auto_adjust=False,
                         progress=False, multi_level_index=False)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        df.to_csv(path)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    df.columns = [c.lower() for c in df.columns]
    return df[~df.index.duplicated()].sort_index()


def sessions(df, market, full, need):
    """RTH sessions with PDH/PDL/PDC and U; usable only if this and the previous are complete."""
    m = df.index.hour * 60 + df.index.minute
    rth = df[(m >= 570) & (m < 960) & (df.index.dayofweek < 5)]
    out, prev, ranges = [], None, []
    for day, g in rth.groupby(rth.index.date):
        s = SimpleNamespace(
            day=day, market=market, n=len(g), complete=len(g) >= need,
            o=g.open.to_numpy(float), h=g.high.to_numpy(float), l=g.low.to_numpy(float),
            c=g.close.to_numpy(float), v=g.volume.to_numpy(float),
            mins=(g.index.hour * 60 + g.index.minute).to_numpy())
        s.usable = bool(s.complete and prev is not None and prev.complete and len(ranges) >= 14
                        and (pd.Timestamp(day) - pd.Timestamp(prev.day)).days <= 5)
        if s.usable:
            s.U = float(np.mean(ranges[-14:]))
            s.levels = {"PDH": prev.h.max(), "PDL": prev.l.min(), "PDC": prev.c[-1]}
        if s.complete:
            ranges.append(s.h.max() - s.l.min())
        prev = s
        out.append(s)
    return out


# ---------- events ----------
def first_touch(s, L, last_min):
    side = np.sign(s.o[0] - L)
    if side == 0:
        return None
    hit = (s.l <= L) & (s.h >= L)
    if not hit.any():
        return None
    t = int(np.argmax(hit))
    if s.mins[t] > last_min or t + 1 >= s.n:
        return None
    return t, int(side)


def fwd(s, e, side, horizon, step):
    """Fade-signed move from the open of bar e over `horizon` minutes (None = to the close), in U."""
    if horizon is None:
        k = s.n - 1
    else:
        want = s.mins[e] + horizon - step
        k = int(np.searchsorted(s.mins, want, side="right")) - 1
        if k < e or s.mins[k] < want - 2 * step:
            return np.nan
    return side * (s.c[k] - s.o[e]) / s.U


def trade(s, e, d, spread):
    entry = s.o[e]
    risk = STOP_U * s.U
    stop, target = entry - d * risk, entry + d * TGT_U * s.U
    px, j = None, e
    while j < s.n and s.mins[j] <= 950:
        o, h, l = s.o[j], s.h[j], s.l[j]
        if d == 1:
            if j > e and o <= stop: px = o
            elif l <= stop: px = stop
            elif h >= target: px = target
        else:
            if j > e and o >= stop: px = o
            elif h >= stop: px = stop
            elif l <= target: px = target
        if px is not None:
            break
        j += 1
    if px is None:
        px = s.c[min(j, s.n) - 1]
    gross = d * (px - entry)
    return gross / risk, (gross - spread) / risk, spread / risk


def pd_events(sess, level, step, last_min, horizons=(30, 60, None)):
    rows = []
    for s in sess:
        if not s.usable:
            continue
        ft = first_touch(s, s.levels[level], last_min)
        if ft is None:
            continue
        t, side = ft
        row = dict(day=s.day, market=s.market, side=side, s=s, e=t + 1)
        for hz in horizons:
            row[f"f{hz}"] = fwd(s, t + 1, side, hz, step)
        rows.append(row)
    return rows


def pd_placebo(by_market, level, step, last_min, horizon):
    """Permute each session's (level - open)/U offset across sessions of the same market."""
    prep = {}
    for mk, sess in by_market.items():
        us = [s for s in sess if s.usable]
        prep[mk] = (us, np.array([(s.levels[level] - s.o[0]) / s.U for s in us]))
    means = []
    for _ in range(N_PERM):
        vals = []
        for us, offs in prep.values():
            p = RNG.permutation(len(us))
            for s, off in zip(us, offs[p]):
                ft = first_touch(s, s.o[0] + off * s.U, last_min)
                if ft:
                    vals.append(fwd(s, ft[0] + 1, ft[1], horizon, step))
        means.append(np.nanmean(vals) if vals else np.nan)
    return np.array(means)


def vwap_line(s, proxy):
    tp = (s.h + s.l + s.c) / 3
    w = np.ones(s.n) if proxy else s.v
    cw = np.cumsum(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cw > 0, np.cumsum(tp * w) / cw, np.nan)


def vwap_events(sess, proxy, shift=0.0):
    rows = []
    for s in sess:
        if not s.usable:
            continue
        line = vwap_line(s, proxy) + shift * s.U
        above = s.c > line
        for t in range(6, s.n - 1):
            if not (600 <= s.mins[t] <= 895) or np.isnan(line[t - 6:t]).any():
                continue
            w = above[t - 6:t]
            if not (w.all() or (~w).all()):
                continue
            lvl = line[t - 1]
            if s.l[t] <= lvl <= s.h[t]:
                side = 1 if w[0] else -1
                rows.append(dict(day=s.day, market=s.market, side=side, s=s, e=t + 1,
                                 f30=fwd(s, t + 1, side, 30, 5), f60=fwd(s, t + 1, side, 60, 5),
                                 fNone=fwd(s, t + 1, side, None, 5)))
    return rows


# ---------- statistics ----------
def boot(by_day, stat, lo_hi):
    keys = list(by_day)
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = RNG.integers(0, len(keys), len(keys))
        out[i] = stat([by_day[keys[k]] for k in pick])
    out = out[~np.isnan(out)]
    return np.percentile(out, lo_hi), out


def group(rows, key):
    d = {}
    for r in rows:
        d.setdefault(r["day"], []).append(r[key])
    return {k: np.array(v, float) for k, v in d.items()}


def trades_report(name, ev):
    res = {}
    for label, sign in (("FADE", 1), ("BREAK", -1)):
        rows = []
        for r in ev:
            g, n, cst = trade(r["s"], r["e"], sign * r["side"], SPREAD[r["market"]])
            rows.append(dict(day=r["day"], market=r["market"], gross=g, net=n, cost=cst))
        t = pd.DataFrame(rows)
        if t.empty:
            print(f"  {label}: no trades"); continue
        days = sorted(t.day.unique()); mid = days[len(days) // 2]
        (lo, hi), _ = boot(group(rows, "net"), lambda xs: np.concatenate(xs).mean(),
                           [100 * BONF / 2, 100 * (1 - BONF / 2)])
        parts = {"S&P": t[t.market == "S&P"].net.mean(), "NASDAQ": t[t.market == "NASDAQ"].net.mean(),
                 "H1": t[t.day < mid].net.mean(), "H2": t[t.day >= mid].net.mean()}
        a = t.net.mean() > 0 and lo > 0
        c = all(v > 0 for v in parts.values())
        d = t.cost.median() <= 0.10
        print(f"  {label:<5} n={len(t):>3} win {100*(t.net>0).mean():3.0f}%  gross {t.gross.mean():+.3f}R  "
              f"net {t.net.mean():+.3f}R (total {t.net.sum():+.1f}R)  99.4% range {lo:+.3f}…{hi:+.3f}  "
              f"cost {t.cost.median():.3f}R")
        print(f"        S&P {parts['S&P']:+.3f}  NASDAQ {parts['NASDAQ']:+.3f}  first half {parts['H1']:+.3f}  "
              f"second half {parts['H2']:+.3f}   (a) {'pass' if a else 'FAIL'}  (c) {'pass' if c else 'FAIL'}  "
              f"(d) {'pass' if d else 'FAIL'}")
        res[label] = (a, c, d)
    return res


def describe(ev):
    f = pd.DataFrame([{k: r[k] for k in ("day", "market", "side", "f30", "f60", "fNone")} for r in ev])
    print(f"  touches n={len(f)} on {f.day.nunique()} days  (from above {int((f.side==1).sum())}, "
          f"from below {int((f.side==-1).sum())})")
    print(f"  fade-signed move, U:  30m {f.f30.mean():+.3f}   60m {f.f60.mean():+.3f}   to close {f.fNone.mean():+.3f}"
          f"   | 60m from above {f[f.side==1].f60.mean():+.3f}, from below {f[f.side==-1].f60.mean():+.3f}")
    return f


def run_pd(title, by_market, step, last_min, horizon, do_trades):
    print(f"\n================ {title} ================")
    for mk, sess in by_market.items():
        us = [s for s in sess if s.usable]
        print(f"{mk}: {len(us)} usable sessions of {len(sess)}  {us[0].day} → {us[-1].day}  "
              f"median U {np.median([s.U for s in us]):.1f} pts")
    key = f"f{horizon}"
    for level in ("PDH", "PDL", "PDC"):
        ev = [r for sess in by_market.values() for r in pd_events(sess, level, step, last_min)]
        print(f"\n--- {level} ---")
        f = describe(ev)
        real = np.nanmean(f[key])
        pm = pd_placebo(by_market, level, step, last_min, horizon)
        p = np.mean(np.abs(pm - pm.mean()) >= abs(real - pm.mean()))
        print(f"  {'60m' if horizon else 'to-close'} real {real:+.3f} vs placebo mean {pm.mean():+.3f} "
              f"(placebo 2.5–97.5%: {np.percentile(pm,2.5):+.3f}…{np.percentile(pm,97.5):+.3f})  "
              f"p = {p:.3f}  (b) {'pass' if p < BONF else 'FAIL'}")
        if do_trades:
            trades_report(level, ev)


def run_vwap(title, by_market, proxy, do_trades=True):
    print(f"\n================ {title} ================")
    for mk, sess in by_market.items():
        us = [s for s in sess if s.usable]
        print(f"{mk}: {len(us)} usable sessions  {us[0].day} → {us[-1].day}")
    ev = [r for sess in by_market.values() for r in vwap_events(sess, proxy)]
    pl = [r for sess in by_market.values() for sh in SHIFTS for r in vwap_events(sess, proxy, sh)]
    f = describe(ev)
    real, plac = group(ev, "f60"), group(pl, "f60")
    days = sorted(set(real) | set(plac))
    pack = {d: (real.get(d, np.array([])), plac.get(d, np.array([]))) for d in days}
    def diff(xs):
        a = np.concatenate([x[0] for x in xs]); b = np.concatenate([x[1] for x in xs])
        return np.nanmean(a) - np.nanmean(b) if len(a) and len(b) else np.nan
    (lo, hi), dist = boot(pack, diff, [2.5, 97.5])
    d0 = np.nanmean(f.f60) - np.nanmean([r["f60"] for r in pl])
    p = min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()))
    print(f"  60m real {np.nanmean(f.f60):+.3f} vs shifted-line placebo {np.nanmean([r['f60'] for r in pl]):+.3f} "
          f"(n={len(pl)})  diff {d0:+.3f}, 95% range {lo:+.3f}…{hi:+.3f}  p = {p:.3f}  "
          f"(b) {'pass' if p < BONF else 'FAIL'}")
    if do_trades:
        trades_report("VWAP", ev)


def tracking(by_market):
    print("\n--- VWAP proxy (no volume) vs real VWAP, Data B ---")
    for mk, sess in by_market.items():
        d = np.concatenate([np.abs(vwap_line(s, True) - vwap_line(s, False))[6:] / s.U
                            for s in sess if s.usable])
        d = d[~np.isnan(d)]
        print(f"  {mk}: mean gap {d.mean():.3f}U, median {np.median(d):.3f}U, 90th pct {np.percentile(d,90):.3f}U")
    a = [r for sess in by_market.values() for r in vwap_events(sess, False)]
    b = [r for sess in by_market.values() for r in vwap_events(sess, True)]
    ka = {(r["market"], r["day"], r["e"]) for r in a}; kb = {(r["market"], r["day"], r["e"]) for r in b}
    print(f"  touches: real {len(ka)}, proxy {len(kb)}, same bar {len(ka & kb)}")


if __name__ == "__main__":
    A = {mk: sessions(load_ig(ep), mk, 78, 70) for mk, ep in IG.items()}
    # clock check: the 09:30 ET bar should have a much larger range than 09:25
    raw = load_ig(IG["S&P"]); rng = (raw.high - raw.low).groupby(raw.index.strftime("%H:%M")).mean()
    print("clock check, mean S&P 5m range by ET time:", {k: round(rng[k], 2) for k in ("09:20", "09:25", "09:30", "09:35")})
    run_pd("DATA A — IG 5m archive — PDH/PDL/PDC (PRIMARY)", A, 5, 895, 60, True)

    B = {mk: sessions(load_yahoo(tk, "5m", "60d"), mk, 78, 70) for mk, tk in FUT.items()}
    run_vwap("DATA B — Yahoo futures 5m with volume — VWAP (PRIMARY)", B, proxy=False)

    print("\n\n########## secondary, descriptive only ##########")
    run_pd("DATA B — Yahoo futures 5m — PDH/PDL/PDC (replication)", B, 5, 895, 60, True)
    tracking(B)
    run_vwap("DATA A — IG 5m archive — VWAP proxy (no volume)", A, proxy=True)
    C = {mk: sessions(load_yahoo(tk, "1h", "730d"), mk, 7, 6) for mk, tk in ETF.items()}
    run_pd("DATA C — Yahoo SPY/QQQ 1h, 730d — PD level touch → session close", C, 60, 870, None, False)
