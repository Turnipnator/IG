"""Exploratory variant search on VWAP / previous-day levels: stops, targets, bands, windows.

Rule: research_notes.md, 2026-12-14 (later). Search on the first 60% of sessions,
judge the top 5 on the last 40%. Research only.
Usage: venv/bin/python scripts/vwap_pd_levels_variants.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vwap_pd_levels_test as base  # noqa: E402

RNG = np.random.default_rng(2026121402)
STOPS = (0.15, 0.25, 0.40)
EXITS = (1.0, 2.0, None)  # target in R, None = hold to 15:55
WINDOWS = {"09:30-10:30": (570, 630), "10:30-13:30": (630, 810), "13:30-14:55": (810, 900), "all": (570, 900)}


def trade(s, e, d, stop_u, tgt_r, spread):
    entry, risk = s.o[e], stop_u * s.U
    stop = entry - d * risk
    target = entry + d * tgt_r * risk if tgt_r else None
    px, j = None, e
    while j < s.n and s.mins[j] <= 950:
        o, h, l = s.o[j], s.h[j], s.l[j]
        if d == 1:
            if j > e and o <= stop: px = o
            elif l <= stop: px = stop
            elif target is not None and h >= target: px = target
        else:
            if j > e and o >= stop: px = o
            elif h >= stop: px = stop
            elif target is not None and l <= target: px = target
        if px is not None:
            break
        j += 1
    if px is None:
        px = s.c[min(j, s.n) - 1]
    return (d * (px - entry) - spread) / risk


def band_events(sess, k, weights_proxy=True):
    """Touches of the average ± k·σ line from the inside; side = fade direction (toward the average)."""
    rows = []
    for s in sess:
        if not s.usable:
            continue
        tp = (s.h + s.l + s.c) / 3
        w = np.ones(s.n) if weights_proxy else s.v
        cw = np.cumsum(w)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(cw > 0, np.cumsum(tp * w) / cw, np.nan)
            var = np.where(cw > 0, np.cumsum(tp * tp * w) / cw, np.nan) - mean ** 2
        sd = np.sqrt(np.clip(var, 0, None))
        for sign in (1, -1):  # upper band, lower band
            line = mean + sign * k * sd
            inside = (s.c < line) if sign == 1 else (s.c > line)
            for t in range(6, s.n - 1):
                if not (600 <= s.mins[t] <= 895) or np.isnan(line[t - 6:t]).any() or sd[t - 1] <= 0:
                    continue
                if not inside[t - 6:t].all():
                    continue
                if s.l[t] <= line[t - 1] <= s.h[t]:
                    rows.append(dict(day=s.day, market=s.market, side=-sign, s=s, e=t + 1))
    return rows


def all_events(by_market, proxy=True):
    fam = {}
    for lv in ("PDH", "PDL", "PDC"):
        fam[lv] = [r for sess in by_market.values() for r in base.pd_events(sess, lv, 5, 895)]
    fam["VWAP"] = [r for sess in by_market.values() for r in base.vwap_events(sess, proxy)]
    fam["VWAP±1σ"] = [r for sess in by_market.values() for r in band_events(sess, 1.0, proxy)]
    fam["VWAP±2σ"] = [r for sess in by_market.values() for r in band_events(sess, 2.0, proxy)]
    return fam


def trade_table(fam):
    rows = []
    for name, evs in fam.items():
        for r in evs:
            s, e = r["s"], r["e"]
            tm = s.mins[e - 1]
            for dname, dsign in (("fade", 1), ("break", -1)):
                for st in STOPS:
                    for ex in EXITS:
                        rows.append((name, dname, st, "hold" if ex is None else f"{ex:.0f}R", tm, r["day"],
                                     r["market"], trade(s, e, dsign * r["side"], st, ex, base.SPREAD[r["market"]])))
    return pd.DataFrame(rows, columns=["family", "dir", "stop", "exit", "tmin", "day", "market", "net"])


def stats(g):
    n = len(g)
    if n < 2:
        return n, np.nan, np.nan
    m, sd = g.net.mean(), g.net.std(ddof=1)
    return n, m, (m / (sd / np.sqrt(n)) if sd > 0 else np.nan)


def lower_bound(g, reps=10000):
    by = [x.net.to_numpy() for _, x in g.groupby("day")]
    out = np.empty(reps)
    for i in range(reps):
        pick = RNG.integers(0, len(by), len(by))
        out[i] = np.concatenate([by[k] for k in pick]).mean()
    return np.percentile(out, 5)


if __name__ == "__main__":
    A = {mk: base.sessions(base.load_ig(ep), mk, 78, 70) for mk, ep in base.IG.items()}
    T = trade_table(all_events(A))
    days = sorted(T.day.unique())
    cut = days[int(len(days) * 0.6)]
    T["set"] = np.where(T.day < cut, "search", "holdout")
    print(f"sessions with events: {len(days)}; search {days[0]} → {cut} (exclusive), holdout {cut} → {days[-1]}")

    res = []
    for (fam, d, st, ex), g in T.groupby(["family", "dir", "stop", "exit"]):
        for wn, (a, b) in WINDOWS.items():
            gw = g[(g.tmin >= a) & (g.tmin < b)]
            s_, h_ = gw[gw.set == "search"], gw[gw.set == "holdout"]
            ns, ms, ts = stats(s_); nh, mh, th = stats(h_)
            res.append(dict(family=fam, dir=d, stop=st, exit=ex, window=wn, n_s=ns, net_s=ms, t_s=ts,
                            n_h=nh, net_h=mh, t_h=th))
    R = pd.DataFrame(res)
    print(f"variants: {len(R)}")

    ok = R[(R.n_s >= 25) & (R.n_h >= 25)]
    rho = ok.net_s.rank().corr(ok.net_h.rank())
    print(f"\nvariants with n≥25 in both sets: {len(ok)}")
    print(f"  positive in search {100*(ok.net_s>0).mean():.0f}%   positive in holdout {100*(ok.net_h>0).mean():.0f}%   "
          f"positive in both {100*((ok.net_s>0)&(ok.net_h>0)).mean():.0f}%")
    print(f"  rank correlation search vs holdout net R: {rho:+.2f} (variants overlap heavily, so no p-value is quoted)")

    print("\nfamily × direction, window=all, pooled over the 9 stop/exit cells (net R per trade):")
    al = T.copy()
    tab = al.groupby(["family", "dir", "set"]).net.agg(["mean", "size"]).unstack("set")
    for (fam, d), row in tab.iterrows():
        print(f"  {fam:<8} {d:<5}  search {row[('mean','search')]:+.3f} (trades/9 = {row[('size','search')]//9:>3})   "
              f"holdout {row[('mean','holdout')]:+.3f} (trades/9 = {row[('size','holdout')]//9:>3})")

    cand = R[(R.n_s >= 25) & (R.net_s > 0)].sort_values("t_s", ascending=False)
    print(f"\ncandidates (search n≥25, net>0): {len(cand)}.  Top 5 by search t, judged on the holdout:")
    survivors = 0
    for _, r in cand.head(5).iterrows():
        a, b = WINDOWS[r.window]
        g = T[(T.family == r.family) & (T.dir == r["dir"]) & (T.stop == r.stop) & (T.exit == r.exit)
              & (T.tmin >= a) & (T.tmin < b) & (T.set == "holdout")]
        if len(g) < 2:
            print(f"  {r.family} {r['dir']} stop {r.stop}U exit {r.exit} {r.window}: holdout n={len(g)} — cannot judge"); continue
        lb = lower_bound(g)
        sp, nq = g[g.market == "S&P"].net.mean(), g[g.market == "NASDAQ"].net.mean()
        passed = g.net.mean() > 0 and lb > 0 and sp > 0 and nq > 0
        survivors += passed
        print(f"  {r.family:<8} {r['dir']:<5} stop {r.stop}U exit {r.exit:<4} {r.window:<12} "
              f"search n={r.n_s:>3} net {r.net_s:+.3f}R t {r.t_s:+.2f} | holdout n={len(g):>3} net {g.net.mean():+.3f}R "
              f"lower bound {lb:+.3f}  S&P {sp:+.3f} NASDAQ {nq:+.3f}  → {'SURVIVES' if passed else 'fails'}")
    print(f"survivors: {survivors}")

    print("\nfor context — top 5 by HOLDOUT t (not a selection rule; shows what luck looks like):")
    for _, r in R[R.n_h >= 25].sort_values("t_h", ascending=False).head(5).iterrows():
        print(f"  {r.family:<8} {r['dir']:<5} stop {r.stop}U exit {r.exit:<4} {r.window:<12} "
              f"search n={r.n_s:>3} net {r.net_s:+.3f}R t {r.t_s:+.2f} | holdout n={r.n_h:>3} net {r.net_h:+.3f}R t {r.t_h:+.2f}")
    R.to_csv(base.DATA / "variants_grid.csv", index=False)
