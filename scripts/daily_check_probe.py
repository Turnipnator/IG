"""In-container half of daily_check.sh — the mechanical part of /healthcheck.

Run by the HOST script, piped over stdin so the copy that runs is always the
one in the synced source tree:

    docker exec -i -w /app ig-trading-bot python3 - < scripts/daily_check_probe.py

READ-ONLY. It logs in, reads positions and (for stale markets only) market
snapshots; it opens the journal with mode=ro. It never places, amends or closes
anything and never writes a file.

Output protocol, one record per line, tab-separated (anything else on stdout —
the client's own log lines, a traceback — is ignored by the host parser):

    OK<TAB>check<TAB>short text          a check that passed
    PROBLEM<TAB>key<TAB>message          something a human should look at
    DONE                                 the probe reached the end

BIAS. docker_healthcheck.py reports HEALTHY on anything ambiguous, because it
runs every 5 minutes and wakes someone. This runs once a day and its whole job
is to be the second opinion, so the bias is reversed: a check that cannot run
is itself a PROBLEM. One spurious message a day is cheap; a check that silently
stopped checking is the failure this exists to prevent.

API COST. The per-minute non-trading allowance is SHARED with the live bot
(2026-09-08: 28 calls in seconds tripped it). So: one login, one positions
read (two if a mismatch needs confirming), and one market snapshot only per
market whose candles are stale — paced, never in a burst. No historical-price
calls, so the 10k/week allowance is untouched.
"""

import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

DATA = Path("/app/data")
LOGS = Path("/app/logs")
CANDLE_CACHE = DATA / "streamed_candles.json"
ARCHIVE_DIR = DATA / "candle_archive"
JOURNAL_DB = DATA / "trade_journal.db"
LOCK_FILE = Path("/app/requirements.lock.txt")
BAKED_ENV = Path("/app/.env")

# Candle persistence is uptime-relative (every 15 min), so until the first save
# after a boot the cache still holds the previous run's candles.
BOOT_GRACE = timedelta(minutes=20)
# Seconds between market-snapshot calls, and before re-reading a mismatch.
SNAPSHOT_PACE_SEC = 2.0
MISMATCH_RECHECK_SEC = 45.0

# Log-event thresholds per 24h. Measured 2026-12-07 over 80 days of logs:
# 19 outlier ticks, 8 api-key-allowance lines, 0 of everything else — so these
# sit far above the background rate and any hit is a real change.
LOG_EVENTS = {
    # key: (substring, alert at this many in 24h)
    "historical_allowance": ("exceeded-account-historical-data-allowance", 1),
    "api_key_allowance": ("exceeded-api-key-allowance", 3),
    "bad_ticks": ("Rejected bad tick", 10),
    "outlier_ticks": ("Rejected outlier tick", 10),
    "corrupted_indicators": ("Corrupted indicator data", 1),
}
PINNED = ("pandas", "numpy")


# ------------------------------------------------------------ pure functions

def journal_vs_broker(broker_deal_ids, journal_open):
    """Compare the two ledgers. -> (journal_only, broker_only).

    journal_open: iterable of (row_id, market_name, deal_id) for rows whose
    status is not CLOSED. journal_only are rows the broker does not hold (the
    orphaned-position class, b0037f4); broker_only are deal ids with no open
    journal row. A NULL deal_id can never match, so it is journal_only.
    """
    broker = set(broker_deal_ids)
    journal_ids = {deal for _, _, deal in journal_open if deal}
    journal_only = [(rid, name, deal) for rid, name, deal in journal_open
                    if not deal or deal not in broker]
    broker_only = sorted(broker - journal_ids)
    return journal_only, broker_only


def stale_limit(candle_interval_min):
    """Oldest a market's newest candle may legitimately be, in minutes.

    Only COMPLETED candles are stored and the timestamp is the candle's START,
    so the newest is up to two intervals old; the save job adds up to 15 min.
    Observed healthy: a 60-min market reading 80 min, a 5-min market 21 min.
    """
    return 2 * int(candle_interval_min) + 30


def candle_ages(cache, markets, now):
    """-> {epic: (name, age_min or None, limit_min)} for every configured market.

    markets: iterable of (epic, name, candle_interval). age is None when the
    market has no candles in the cache at all. Timestamps are container-local
    (Europe/London) and so is `now`.
    """
    out = {}
    for epic, name, interval in markets:
        entry = cache.get(epic)
        candles = entry["candles"] if isinstance(entry, dict) else entry
        if isinstance(entry, dict) and entry.get("candle_interval"):
            interval = entry["candle_interval"]
        age = None
        if candles:
            ts = datetime.fromisoformat(candles[-1]["timestamp"])
            age = (now - ts).total_seconds() / 60
        out[epic] = (name, age, stale_limit(interval))
    return out


def is_stale(age, limit):
    return age is None or age > limit


def count_log_events(lines, cutoff, events=LOG_EVENTS):
    """Count each event's occurrences in lines stamped at or after `cutoff`.

    File log lines start `YYYY-MM-DD HH:MM:SS |`, which sorts as text, so the
    comparison is a string compare. Lines without a leading stamp (traceback
    continuations) are skipped rather than guessed at.
    """
    stamp = cutoff.strftime("%Y-%m-%d %H:%M:%S")
    counts = {key: 0 for key in events}
    for line in lines:
        head = line[:19]
        if len(head) < 19 or head[4] != "-" or head[13] != ":" or head < stamp:
            continue
        for key, (needle, _) in events.items():
            if needle in line:
                counts[key] += 1
    return counts


def log_event_problems(counts, events=LOG_EVENTS):
    return [f"{events[k][0]} x{n} in 24h" for k, n in counts.items()
            if n >= events[k][1]]


def lock_mismatches(lock_text, installed, names=PINNED):
    """-> ['pandas 3.0.4 installed, lock pins 3.0.5', ...]."""
    pins = {}
    for line in lock_text.splitlines():
        line = line.split("#")[0].split(";")[0].strip()
        if "==" in line:
            pkg, ver = line.split("==", 1)
            pins[pkg.strip().lower()] = ver.strip()
    out = []
    for name in names:
        want, have = pins.get(name), installed.get(name)
        if want is None:
            out.append(f"{name} is not pinned in the lock")
        elif have != want:
            out.append(f"{name} {have} installed, lock pins {want}")
    return out


# -------------------------------------------------------------------- output

def ok(check, text):
    print(f"OK\t{check}\t{text}", flush=True)


def problem(key, message):
    print(f"PROBLEM\t{key}\t{' '.join(str(message).split())}", flush=True)


def guarded(name, fn, *args):
    """A check that raises is reported, never swallowed — see BIAS above."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001 — the point is to report anything
        problem(f"{name}_error", f"the {name} check could not run: {type(e).__name__}: {e}")
        return None


# -------------------------------------------------------------------- checks

def read_positions(client):
    """Deal ids the broker holds, or raise.

    Deliberately NOT client.get_positions(): that returns [] on a timeout or an
    auth error, which is indistinguishable from "no positions" and would turn
    one dropped request into "every open trade is orphaned".
    """
    r = client.session.get(f"{client.config.base_url}/positions",
                           headers=client._get_headers(version="2"), timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"positions request returned HTTP {r.status_code}")
    return [p.get("position", {}).get("dealId", "") for p in r.json().get("positions", [])]


def read_journal_open():
    db = sqlite3.connect(f"file:{JOURNAL_DB}?mode=ro", uri=True, timeout=10)
    try:
        return db.execute("SELECT id, market_name, deal_id FROM trades "
                          "WHERE status != 'CLOSED' ORDER BY id").fetchall()
    finally:
        db.close()


def check_positions(client):
    broker = read_positions(client)
    journal_only, broker_only = journal_vs_broker(broker, read_journal_open())
    if journal_only or broker_only:
        # A trade opening or closing this very second shows up in one ledger
        # before the other. Only a mismatch that survives a second look counts.
        time.sleep(MISMATCH_RECHECK_SEC)
        broker = read_positions(client)
        j2, b2 = journal_vs_broker(broker, read_journal_open())
        journal_only = [r for r in journal_only if r in j2]
        broker_only = [d for d in broker_only if d in b2]
    if journal_only:
        rows = ", ".join(f"#{rid} {name}" for rid, name, _ in journal_only)
        problem("journal_orphan", f"journal rows open with NO broker position: {rows}")
    if broker_only:
        problem("broker_orphan",
                f"broker positions with NO open journal row: {', '.join(broker_only)}")
    if not journal_only and not broker_only:
        ok("positions", f"{len(broker)} open, journal agrees")


def check_journal_integrity():
    db = sqlite3.connect(f"file:{JOURNAL_DB}?mode=ro", uri=True, timeout=10)
    try:
        verdict = db.execute("PRAGMA quick_check").fetchone()[0]
        n = db.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    finally:
        db.close()
    if verdict != "ok":
        problem("journal_corrupt", f"trade_journal.db quick_check says: {verdict}")
    else:
        ok("journal", f"{n} trades, integrity ok")


def archive_tail_age(epic, now):
    """Minutes since the last archived candle for epic, or None if no file."""
    path = ARCHIVE_DIR / f"{epic}.jsonl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 4096))
        lines = [ln for ln in f.read().decode("utf-8", "replace").splitlines() if ln.strip()]
    if not lines:
        return None
    ts = datetime.fromisoformat(json.loads(lines[-1])["timestamp"])
    return (now - ts).total_seconds() / 60


def process_uptime():
    try:
        return timedelta(seconds=time.time() - os.stat("/proc/1").st_ctime)
    except Exception:  # noqa: BLE001
        return None


def check_feed(client, markets):
    uptime = process_uptime()
    if uptime is not None and uptime < BOOT_GRACE:
        ok("feed", f"not judged, bot started {int(uptime.total_seconds() // 60)} min ago")
        return
    now = datetime.now()
    ages = candle_ages(json.loads(CANDLE_CACHE.read_text()), markets, now)
    stale = {e: v for e, v in ages.items() if is_stale(v[1], v[2])}

    # Stale is only a fault while the market is open, and only the broker knows
    # that (holidays, AI Index's short hours). Ask about the stale ones only.
    frozen, unknown, closed = [], [], 0
    for i, (epic, (name, age, limit)) in enumerate(stale.items()):
        if i:
            time.sleep(SNAPSHOT_PACE_SEC)
        info = client.get_market_info(epic) if client else None
        age_txt = "no candles" if age is None else f"{age:.0f} min old"
        if info is None:
            unknown.append(f"{name} ({age_txt})")
        elif info.market_status == "TRADEABLE":
            frozen.append(f"{name} ({age_txt}, limit {limit})")
        else:
            closed += 1
    if frozen:
        problem("feed_stale", f"TRADEABLE but no fresh candle: {', '.join(frozen)}")
    if unknown:
        problem("feed_unknown",
                f"stale candles and market status unavailable: {', '.join(unknown)}")

    # The archive is written by a separate job that has orphaned before
    # (a911ee3) while the cache kept moving — so judge it wherever the cache
    # proves the market is live.
    lagging = []
    for epic, (name, age, limit) in ages.items():
        if epic in stale:
            continue
        a = archive_tail_age(epic, now)
        if a is None or a > limit:
            lagging.append(f"{name} ({'no archive' if a is None else f'{a:.0f} min'})")
    if lagging:
        problem("archive_stale", f"cache is fresh but the candle archive is not: {', '.join(lagging)}")

    if not (frozen or unknown or lagging):
        fresh = len(ages) - len(stale)
        tail = f", {closed} closed" if closed else ""
        ok("feed", f"{fresh}/{len(ages)} markets fresh{tail}")


def recent_log_lines():
    # Oldest first; the current file plus one rotation always spans 24h
    # (each is 5 MB, about two weeks).
    for name in ("ig_bot.log.1", "ig_bot.log"):
        path = LOGS / name
        if path.exists():
            with open(path, errors="replace") as f:
                yield from f


def check_logs():
    counts = count_log_events(recent_log_lines(), datetime.now() - timedelta(hours=24))
    bad = log_event_problems(counts)
    if bad:
        problem("log_events", "; ".join(bad))
    else:
        ok("logs", "no allowance or bad-data events in 24h")


def check_image():
    from importlib.metadata import version
    bad = lock_mismatches(LOCK_FILE.read_text(), {n: version(n) for n in PINNED})
    if bad:
        problem("dependency_drift", "; ".join(bad))
    if BAKED_ENV.exists():
        problem("env_in_image", "/app/.env exists inside the container, credentials are baked into the image")
    if not bad and not BAKED_ENV.exists():
        ok("image", "pins match the lock")


def main():
    sys.path.insert(0, "/app")
    from config import MARKETS, load_ig_config
    from src.client import IGClient

    markets = [(m.epic, m.name, m.candle_interval) for m in MARKETS]

    client = None
    try:
        c = IGClient(load_ig_config())
        if c.login():
            client = c
        else:
            problem("broker_login", "could not log in to IG, positions not reconciled")
    except Exception as e:  # noqa: BLE001
        problem("broker_login", f"IG login raised {type(e).__name__}: {e}")

    if client:
        guarded("positions", check_positions, client)
    guarded("journal", check_journal_integrity)
    guarded("feed", check_feed, client, markets)
    guarded("logs", check_logs)
    guarded("image", check_image)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
