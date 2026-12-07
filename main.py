"""
IG Trading Bot - Main Entry Point

Automated spread betting platform using IG Markets API.
Uses Lightstreamer for real-time price streaming to avoid API rate limits.
"""

import asyncio
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

_DATA_DIR = Path("/app/data") if os.path.exists("/app") else Path("data")
LAST_STARTUP_FILE = _DATA_DIR / "last_startup.txt"
LAST_HTF_REFRESH_FILE = _DATA_DIR / "last_htf_refresh.txt"
HTF_TRENDS_FILE = _DATA_DIR / "htf_trends.json"
BREAKOUT_DEALS_FILE = _DATA_DIR / "breakout_deals.json"
BREAKOUT_TICK_LATCH_FILE = _DATA_DIR / "breakout_tick_latch.json"
DAILY_TREND_DEALS_FILE = _DATA_DIR / "daily_trend_deals.json"
DAILY_TREND_STATE_FILE = _DATA_DIR / "daily_trend_state.json"
PULLBACK_DEALS_FILE = _DATA_DIR / "pullback_deals.json"
PULLBACK_STATE_FILE = _DATA_DIR / "pullback_state.json"
ORB_STATE_FILE = _DATA_DIR / "orb_state.json"
QUIET_RESTART_WINDOW = timedelta(hours=2)
HTF_REFRESH_COOLDOWN = timedelta(hours=6)  # On startup, skip HTF fetch if one ran within this window
# Daily HTF refresh on a fixed WALL CLOCK, not relative to process start (2026-08-10).
# every(24).hours re-anchored on every restart, so two bots on identical code held
# different trend snapshots — and since a BUY breakout needs HTF exactly BULLISH, a
# restart silently changed which signals could fire for the next 24h. 21:30 UTC sits
# after the 21:00 session boundary and IG's daily-candle roll, before the 23:00 Asia
# screener, so each trading session runs on a trend built from its own opening data.
HTF_REFRESH_TIME = "21:30"
HTF_STALE_AFTER = timedelta(hours=25)  # 1h slack past the daily cadence
# The staleness guard runs from the 60s main loop; this bounds how often it may FORCE a
# refresh, so a refresh that cannot succeed (weekend skip, allowance exhausted) is
# retried hourly, not every tick — 474 fires on 2026-09-05.
HTF_GUARD_RETRY = timedelta(hours=1)
# Streaming connect is retried before falling back to polling. `streaming_enabled`
# is decided ONCE at boot and never re-evaluated, so a transient Lightstreamer
# error strands the bot in the degraded branch until someone restarts it.
# Seconds to wait after each failed attempt (final entry 0 = no wait, then give up).
STREAMING_RETRY_BACKOFF = (5, 15, 30, 0)

from config import (
    ConfigError,
    load_ig_config,
    load_telegram_config,
    load_trading_config,
    MARKETS,
    STRATEGY_PARAMS,
    get_strategy_for_market,
)
from src.client import IGClient, Position
from src.strategy import TradingStrategy, Signal, TradeSignal, should_close_position
from src import breakout
from src import daily_trend, daily_bars, pullback, session_bars
from src import orb
from src.risk_manager import RiskManager
from src.telegram_bot import TelegramBot, _session_date
from src.streaming import IGStreamService, MarketStream, LIGHTSTREAMER_AVAILABLE
from src.calendar import EconomicCalendar
from src.journal import TradeJournal
from src.screener import MarketScreener
from src.utils import setup_logging, RateLimiter
from src.regime import (
    MarketRegime,
    classify_regime,
    get_regime_params,
    format_regime_status,
)

# Globals
logger = logging.getLogger(__name__)
client: IGClient = None
strategy: TradingStrategy = None
risk_manager: RiskManager = None
telegram: TelegramBot = None
stream_service: IGStreamService = None
rate_limiter: RateLimiter = None
calendar: EconomicCalendar = None
journal: TradeJournal = None
screener: MarketScreener = None
running = True
telegram_loop = None

# Track last analysis time per market to avoid duplicate signals
last_analysis: dict[str, datetime] = {}


def interval_to_resolution(minutes: int) -> str:
    """Map a candle interval in minutes to an IG REST API resolution string.
    IG accepts MINUTE_{1,2,3,5,10,15,30}, HOUR, HOUR_{2,3,4}, DAY, WEEK, MONTH.
    """
    minute_resolutions = {1, 2, 3, 5, 10, 15, 30}
    if minutes in minute_resolutions:
        return f"MINUTE_{minutes}"
    if minutes == 60:
        return "HOUR"
    if minutes in (120, 180, 240):
        return f"HOUR_{minutes // 60}"
    if minutes == 1440:
        return "DAY"
    raise ValueError(f"Unsupported candle_interval: {minutes} minutes")


# Track when positions were last closed - cooldown prevents immediate re-entry
last_close_time: dict[str, datetime] = {}

# Track known open positions to detect external closes (stop/limit hit by IG)
known_positions: dict[str, Position] = {}  # deal_id -> Position

# Deal IDs we've recently fired a close-externally notification for. Guards
# against IG's positions API transiently re-showing a closed position, which
# was causing duplicate Telegram alerts, double-counted daily P&L, and reset
# loss cooldowns. The 4h TTL covers slow IG-side flickers — a Gold trade on
# 2026-05-04 re-appeared 32 min after the phantom close, just past the old
# 30 min window, and triggered a second false detection.
recently_closed_deals: dict[str, datetime] = {}  # deal_id -> close detection time
RECENTLY_CLOSED_TTL_MINUTES = 240

# Consecutive-missing-poll debounce for close detection. IG's /positions API can
# transiently omit a still-open deal (a partial/flickering response, or [] on an
# auth blip / non-200) — and a SINGLE such poll used to fire a false close: book
# provisional P&L, stop managing the position, and orphan it (2026-06-24 GBP/USD
# breakout dropped from one 08:05 poll, left with only its static stop and no
# Donchian-trail until closed by hand). Require CLOSE_CONFIRM_POLLS consecutive
# absences (polls are 60s apart) before declaring a close; reset the instant the
# deal reappears. This trades ~60s of extra latency on a genuine close (the broker
# stop has already closed it at IG — we're only late to journal) for immunity to
# one-poll flickers. reconcile_provisional_trades() is the backstop: if a close
# still slips through (a multi-poll error), it re-adopts any provisional whose
# deal is still open at IG.
missing_poll_counts: dict[str, int] = {}  # deal_id -> consecutive polls absent
CLOSE_CONFIRM_POLLS = 2

# Streaming watchdog state. The Lightstreamer client doesn't auto-reconnect
# and doesn't surface silent "connected but no ticks" failures, so the
# watchdog tripped on 2026-05-07 when streaming died at 04:20 and the bot
# sat as a Telegram-polling zombie for 5h until manual intervention. The
# watchdog runs from periodic_tasks() once a minute, with a recovery ladder:
# trip detected → refresh_session() (in-process recovery) → if still bad
# 60s later, os._exit(1) so Docker brings us back clean.
_streaming_disconnect_since: Optional[datetime] = None
_streaming_stale_since: Optional[datetime] = None
_streaming_recovery_attempted_at: Optional[datetime] = None
STREAM_DISCONNECT_GRACE = timedelta(minutes=2)
STREAM_STALE_GRACE = timedelta(minutes=3)
STREAM_POST_RECOVERY_GRACE = timedelta(seconds=60)

# When the stream has delivered no ticks at all, its own MARKET_STATE is
# meaningless, so the watchdog asks IG over REST whether markets are actually
# open (see _tradeable_count_for_watchdog). get_market_info shares IG's per-key
# non-trading rate limit with the live bot, so this is cached and sampled, never
# a per-minute sweep of all 13 markets.
_watchdog_rest_tradeable = 0
_watchdog_rest_probed_at: Optional[datetime] = None
WATCHDOG_REST_PROBE_TTL = timedelta(minutes=10)
WATCHDOG_REST_PROBE_SAMPLE = 3
# Refused-subscription nag cadence — an entitlement problem needs a human, so
# alert on a slow loop rather than restarting into a crash-loop.
_subscription_alert_last: Optional[datetime] = None
SUBSCRIPTION_ALERT_INTERVAL = timedelta(hours=1)

# Dead-market guard (see _dead_market_guard). A market whose stream state is not
# TRADEABLE while ticks keep arriving, inside its own trading window, for longer
# than DEAD_MARKET_GRACE. This is the Crude 2026-08-19 -> 09-04 failure: the
# MonthN futures slot re-pointed to an OFFLINE contract, indicative ticks kept
# flowing, so archive/screener/HTF all looked alive while analyze_forex_breakout
# skipped every bar in silence. Log + Telegram only; touches nothing else.
DEAD_MARKET_GRACE = timedelta(minutes=60)        # sustained before the first alert
DEAD_MARKET_TICK_WINDOW = timedelta(minutes=15)  # "ticks flowing" = an update this recent
DEAD_MARKET_REMINDER = timedelta(hours=24)       # re-alert cadence while it persists
# EDITS_ONLY is a legitimate multi-hour state (AI Index sits there with live
# ticks inside the default window), so it is NOT a dead state.
DEAD_MARKET_STATES = frozenset({"OFFLINE", "SUSPENDED", "CLOSED", "UNKNOWN"})
_dead_market_since: dict[str, datetime] = {}       # epic -> first seen dead
_dead_market_alerted_at: dict[str, datetime] = {}  # epic -> last alert sent

# Higher timeframe trend per market (updated hourly from 1H candles)
htf_trends: dict[str, str] = {}  # epic -> "BULLISH"/"BEARISH"/"NEUTRAL"

# Market regime based on S&P 500 - determines allowed trade direction
# BULLISH = longs only, BEARISH = shorts only, NEUTRAL = no trades
market_regime: str = "BULLISH"  # Default to BULLISH until we have real data
market_regime_confirmed: bool = False  # True when we've successfully fetched S&P 500 data
SP500_EPIC = "IX.D.SPTRD.DAILY.IP"

# Per-market regime classification (trend strength + volatility)
# Used for position sizing and strategy selection
market_regimes: dict[str, MarketRegime] = {}  # epic -> MarketRegime

# Track loss cooldowns separately (1hr after loss vs 15min after any close)
loss_cooldown_until: dict[str, datetime] = {}  # epic -> datetime when cooldown ends
LOSS_COOLDOWN_MINUTES = 60
# Default general re-entry cooldown (in candles) after ANY close. Per-market
# override via MarketConfig.reentry_cooldown_candles (e.g. Wall St trials 12).
REENTRY_COOLDOWN_CANDLES = 6

# Track positions that have had their stop moved to break-even
breakeven_applied: set[str] = set()  # deal_ids with BE stop applied

# Track ATR trailing stop levels (after break-even, trail ratchets stop further)
trailing_stop_levels: dict[str, float] = {}  # deal_id -> current trail stop level

# Deal IDs opened by the BREAKOUT strategy. Distinguishes breakout positions (managed
# by the Donchian-trail) from momentum positions (BE/ATR/MACD), since /mode can run
# either strategy on the same epic — so exit management can't gate on sector alone.
breakout_deals: set[str] = set()

# Deal IDs opened by the DAILY-TREND strategy (src/daily_trend.py, 2026-09-09). Managed
# ONLY by run_daily_trend (channel exit on the daily close + the broker stop): every
# per-tick/per-candle manager (BE, ATR trail, MACD/ranging/HTF exits, Donchian trail)
# must skip these, and the breakout's one-per-epic check must ignore them so a
# multi-week Gold hold does not block the 1h breakout. Persisted like breakout_deals.
daily_trend_deals: set[str] = set()

# Deal IDs opened by the PULLBACK-IN-UPTREND strategy (src/pullback.py, 2026-09-09).
# Same contract as daily_trend_deals: managed once a day by run_pullback only.
pullback_deals: set[str] = set()


def _daily_managed(deal_id: str) -> bool:
    """True for any position owned by a ONCE-A-DAY strategy (daily-trend, pullback).
    The per-tick/per-candle managers and the breakout's one-per-epic check consult
    this single helper so a new daily strategy cannot be missed at one site."""
    return deal_id in daily_trend_deals or deal_id in pullback_deals

# Momentum-exit minimum-hold guard: deal_id -> timestamp of the newest CLOSED
# candle at entry. The MACD-3 / ranging-3 momentum exits are suppressed for a
# position until a NEWER candle has closed (>=1 fresh candle held). This kills
# the open-then-instant-close race where a candle commits on the entry boundary
# and the exit fires seconds after entry (FTSE #205, 2026-06-25: opened 14:25:01,
# MACD-3 closed it 14:25:18). In-memory only by design: after a restart the
# position is already old (fresh candles have since closed) so the guard is
# correctly inactive. Stop/limit (broker) + RSI-extreme exits stay always-on.
momentum_hold: dict[str, object] = {}


def _save_breakout_deals() -> None:
    """Persist the breakout-deal tag set to disk. Without this the in-memory set
    is empty after a restart, so a re-adopted breakout position falls through to
    the momentum exit (ranging/MACD/HTF) instead of its Donchian trail and can be
    closed prematurely — the 2026-06-25 GBP/USD incident (review item 11).
    data/ is gitignored so this survives the rebuild-watcher's hard reset."""
    try:
        BREAKOUT_DEALS_FILE.write_text(json.dumps(sorted(breakout_deals)))
    except Exception as e:
        logger.warning(f"Failed to persist breakout_deals: {e}")


def _load_breakout_deals(open_deal_ids: set[str]) -> None:
    """Restore breakout-deal tags on startup, keeping only deals still open at the
    broker. Must run before the first monitor cycle so re-adopted breakout
    positions keep Donchian-trail routing. Prunes (and rewrites) stale IDs."""
    try:
        if not BREAKOUT_DEALS_FILE.exists():
            return
        saved = set(json.loads(BREAKOUT_DEALS_FILE.read_text()))
        live = saved & open_deal_ids
        breakout_deals.update(live)
        if live:
            logger.info(f"Restored {len(live)} breakout-deal tag(s) from disk (Donchian-trail routing preserved)")
        stale = saved - live
        if stale:
            logger.info(f"Pruned {len(stale)} stale breakout-deal tag(s) (no longer open at broker)")
            _save_breakout_deals()
    except Exception as e:
        logger.warning(f"Failed to load breakout_deals: {e}")


def _live_breakout_position(epic: str) -> bool:
    """True when an open position on this epic is a BREAKOUT deal (tagged in
    breakout_deals). Momentum and daily-trend positions deliberately do not count:
    the breakout shadow observer must keep measuring independently of them."""
    return any(p.epic == epic and deal_id in breakout_deals
               for deal_id, p in known_positions.items())


def _save_daily_trend_deals() -> None:
    try:
        DAILY_TREND_DEALS_FILE.write_text(json.dumps(sorted(daily_trend_deals)))
    except Exception as e:
        logger.warning(f"Failed to persist daily_trend_deals: {e}")


def _load_daily_trend_deals(open_deal_ids: set[str]) -> None:
    """Restore daily-trend tags on startup (only deals still open at the broker)."""
    try:
        if not DAILY_TREND_DEALS_FILE.exists():
            return
        saved = set(json.loads(DAILY_TREND_DEALS_FILE.read_text()))
        live = saved & open_deal_ids
        daily_trend_deals.update(live)
        if live:
            logger.info(f"Restored {len(live)} daily-trend deal tag(s) from disk (daily exit routing preserved)")
        if saved - live:
            _save_daily_trend_deals()
    except Exception as e:
        logger.warning(f"Failed to load daily_trend_deals: {e}")


def _save_pullback_deals() -> None:
    try:
        PULLBACK_DEALS_FILE.write_text(json.dumps(sorted(pullback_deals)))
    except Exception as e:
        logger.warning(f"Failed to persist pullback_deals: {e}")


def _load_pullback_deals(open_deal_ids: set[str]) -> None:
    try:
        if not PULLBACK_DEALS_FILE.exists():
            return
        saved = set(json.loads(PULLBACK_DEALS_FILE.read_text()))
        live = saved & open_deal_ids
        pullback_deals.update(live)
        if live:
            logger.info(f"Restored {len(live)} pullback deal tag(s) from disk (daily exit routing preserved)")
        if saved - live:
            _save_pullback_deals()
    except Exception as e:
        logger.warning(f"Failed to load pullback_deals: {e}")

# Post-restart cooldown: skip opening new positions for 15 mins after startup
# to let indicators stabilise with fresh streaming data
STARTUP_COOLDOWN_MINUTES = 15


def utc_hour() -> int:
    """Current hour in UTC.

    The container runs TZ=Europe/London, so datetime.now() returns BST (UTC+1)
    from late March to late October. MarketConfig.trading_start/trading_end are
    defined as UTC hours (each market's comment names its UTC cash session), so
    the session gates must read UTC — reading local time silently ran every
    market's window an hour early in summer and correctly in winter (2026-07-13).
    """
    return datetime.now(timezone.utc).hour

# Correlation-cluster filter — ENFORCED (2026-07-06). Markets sharing a
# MarketConfig.correlation_group are one underlying bet; a 2nd group member
# opening the SAME direction within CLUSTER_FILTER_WINDOW_MIN of the first is a
# doubled position. Journal mining (2026-06-11) found same-window same-direction
# equity-index clusters at -£8.23 avg / PF 0.13 vs solo +£2.62 / PF 1.81 (thin,
# n=7 — shipped observational). 2026-07-06 re-mine (since-grouping n=37) confirmed
# the 15m blocked bucket held net-negative — 6t / -£34.69 / 17% WR vs solos +£96 /
# 42% — so enforcement flipped on. Window MODELLED at 15/30/45/60m: 15m is the
# most precise cut; widening DILUTES it (enforce@15m improves the book +£34.69 vs
# +£17.62 @30m, as 30m drags in a +£45.20 winner) — so 15m kept, do NOT widen.
# When enforced the 2nd+ correlated entry is logged + journalled (rejected_signals
# LIKE 'Cluster-filter%') AND skipped; the first member is always let through.
# recent_group_entries records the last entry time + direction per epic. A slot is
# RESERVED under _cluster_lock before the order goes out and released if it fails, so
# a blocked or failed entry still never anchors the next one — but a peer evaluating
# concurrently now sees the reservation. 2026-08-19: it used to be written only AFTER
# client.open_position returned (~line 1874) while the check read it ~55 lines earlier,
# and on_candle_complete spawns a THREAD PER MARKET (line ~842), so two correlated
# markets completing the same candle both scanned an empty dict and both opened. The
# filter caught 5m and 10m gaps and silently missed 0m ones — the doubled bet it exists
# to stop. Leak: 2 clusters / 4 trades / -£68.75 (S&P+Wall St 2026-07-20 and 08-19).
CLUSTER_FILTER_WINDOW_MIN = 15
CLUSTER_FILTER_ENFORCE = True
recent_group_entries: dict[str, tuple[datetime, str]] = {}  # epic -> (entry_time, direction)
# Guards the check-and-reserve on recent_group_entries ONLY. Holds for a dict scan and
# one write — microseconds, never any I/O. Deliberately NOT a lock around the whole
# order path: an IG round trip is seconds, and serialising every market behind it would
# change entry timing book-wide to fix a ~1-per-3-weeks race.
_cluster_lock = threading.Lock()

# --- Tick-triggered breakout entry (2026-08-20) --------------------------------------
# The breakout path enters at CANDLE CLOSE: analyze_breakout confirms the break at the
# close of bar T, then sends a MARKET order at whatever price has arrived by then. On a
# 1h frame that is up to an hour after price first crossed the channel (for 5m-native
# markets the confirming pass runs at :05, so every Gold entry is stamped :05).
#
# PREMISE, AS BUILT (2026-08-20): the entry-timing cost was taken to be +0.143R/trade —
# but that figure is the flat COST CONVENTION (0.286xATR round trip / 2xATR stop), not
# a measurement of the fill gap.
# MEASURED (2026-09-10, research_notes.md "Gold #348"): 424 [log] rows -> 397 armed
# bars -> 385 matched to the archive. Sub-hourly pooled n=357: the hour-close fill is
# -0.028R vs the level (median -0.044R, t -1.09), 46% of fills worse, symmetric +/-0.32R.
# Gold n=23: -0.08R. The post-break hour reverts as often as it continues (57% of break
# bars close back inside the channel; Gold 65%). There is NO measured fill gap for a
# live tick entry to recover in that (ranging) sample; a trending month could differ.
# Do not flip this to live on the original premise.
#
# The channel is fully known at the close of bar T-1, so the crossing can be caught on
# the STREAM instead of at the next close. Arm (upper, lower) once per closed bar, then
# compare each tick. NO working order is placed at IG — this stays a market order sent
# from our own process, so there is nothing to orphan on the broker's book if the
# container restarts. The trade POPULATION is unchanged: analyze_breakout already fires
# on `high >= upper` (an intrabar touch), not on a close beyond the channel, so the same
# breaks are taken — only the fill improves. If trade count rises materially, the premise
# is wrong and this must be switched back off.
#
# MODE (env BREAKOUT_TICK_ENTRY):
#   off  — disabled entirely.
#   log  — DEFAULT. Detect the crossing and journal what a tick entry WOULD have filled
#          at; the close-based path still does all the trading. Places no orders, so it
#          carries no money risk, and it runs on SHADOW markets too — which is where the
#          sample is (36 shadow signals in 10 days vs a handful live). Phase 1 validates
#          the MECHANISM (fires exactly once per bar, at the right level), not the
#          hypothesis. Phase 1 FAILED across restarts until 2026-09-11: the latch was
#          in-memory, so 16 of 17 double-fired bars were restart re-arms — now persisted
#          in BREAKOUT_TICK_LATCH_FILE. De-dup on (epic, bar) when analysing old rows.
#   live  — the tick trigger places the order. The close-based path then self-suppresses
#          for that bar via the existing one-position-per-epic guard in
#          _execute_breakout_entry; if the tick order FAILS, the close path still runs
#          as the fallback it always was.
BREAKOUT_TICK_ENTRY = os.getenv("BREAKOUT_TICK_ENTRY", "log").strip().lower()

# ECONOMIC CALENDAR — LOG-ONLY by default (2026-09-22). The block had never fired: the
# parser dropped every event after ForexFactory changed its feed format. Once fixed,
# the 21-year pre-registered replay found NO EFFECT from blocking breakouts near
# scheduled releases (USD releases: blocked entries +0.34R vs +0.06R, p 0.35; block-on
# cost 19.5R). So near an event the bot now LOGS "Calendar (log-only): would block ..."
# and trades as normal; evidence is judged offline by re-tagging the journal against
# scripts/build_event_calendar.py. CALENDAR_ENFORCE=1 restores blocking on the
# momentum path only — the breakout path never blocks on the calendar.
CALENDAR_ENFORCE = os.getenv("CALENDAR_ENFORCE", "0").strip().lower() in ("1", "true", "yes", "on")


def _calendar_blocks_momentum(epic: str, market_config, df, trade_signal) -> bool:
    """True only when CALENDAR_ENFORCE is on and an event is near. Otherwise logs a
    would-block line (if any) and returns False. Never raises."""
    try:
        reason = calendar.would_block(epic) if calendar else None
    except Exception as e:
        logger.debug(f"Calendar check failed for {epic}: {e}")
        return False
    if not reason:
        return False
    if CALENDAR_ENFORCE:
        logger.info(f"Calendar block for {market_config.name}: {reason}")
        _log_suppressed_signal(market_config, df, trade_signal, f"Calendar: {reason}")
        return True
    logger.info(f"Calendar (log-only): would block {market_config.name}: {reason}")
    return False


def _calendar_note_breakout(epic: str, market_config) -> None:
    """Log-only note on a breakout entry that lands near an event. Cached events only
    (no network in front of an order) and never raises — it cannot block or delay."""
    try:
        reason = calendar.would_block(epic, allow_refresh=False) if calendar else None
        if reason:
            logger.info(f"Calendar (log-only): would block breakout {market_config.name}: {reason}")
    except Exception as e:
        logger.debug(f"Calendar note failed for {epic}: {e}")

# epic -> dict(channel: breakout.ArmedChannel, live: bool, consumed: bool, armed_at)
# `consumed` is the LATCH. on_price_update fires on EVERY tick, so without it a crossing
# would re-fire hundreds of times a second — the "can it fire in a loop?" money risk.
# It is claimed under _breakout_tick_lock and released ONLY by arming a new bar.
_breakout_armed: dict[str, dict] = {}
# Guards claim-the-latch and re-arm. Held for a dict read plus one flag write, never
# across I/O — same discipline as _cluster_lock above.
_breakout_tick_lock = threading.Lock()

# epic -> bar_time of the LAST armed bar whose latch was consumed. The latch above is
# in-memory, so a restart used to re-arm the same closed bar fresh and the crossing
# fired again: 16 of the 17 bars that fired more than once between 2026-08-20 and
# 09-10 coincide with a restart. Persisted to BREAKOUT_TICK_LATCH_FILE on every
# consume; a re-arm whose bar_time matches starts consumed. Written under
# _breakout_tick_lock, flushed to disk OUTSIDE it (file I/O must not stall arming).
_breakout_tick_consumed: dict[str, str] = {}

# Entry-gate refusal throttle: epic -> (reason kind, last_logged_at). Separate from
# _breakout_block_last so an HTF block and an entry-gate refusal on the same epic
# cannot silence each other. Keyed on the KIND, not the full message, because the
# message carries minutes-left counters that change on every 5-minute pass.
_breakout_entry_refusal_last: dict[str, tuple] = {}

# Breakout sizing-refusal WARNING throttle: epic -> last_logged_at. The hour-close
# path re-calls _execute_breakout_entry every 5 minutes for the same bar, so a Gold
# cap-skip printed 9 identical warnings 17:05-17:45 on 2026-10-02. Log-only: the
# `Breakout-sizing:` journal row is still written every time (it is the count).
_breakout_sizing_warn_last: dict[str, datetime] = {}


def _save_tick_latch() -> None:
    """Flush the consumed-bar map. Called from the stream thread right after a latch is
    claimed — ~300 bytes, at most a few times a day book-wide, and that thread already
    does a sqlite insert at the same point. data/ is gitignored, survives rebuilds."""
    try:
        with _breakout_tick_lock:
            snapshot = dict(_breakout_tick_consumed)
        BREAKOUT_TICK_LATCH_FILE.write_text(json.dumps(snapshot, sort_keys=True))
    except Exception as e:
        logger.warning(f"Failed to persist breakout tick latch: {e}")


def _load_tick_latch() -> None:
    """Restore the consumed-bar map at boot, before the first analysis pass can re-arm.
    A missing or corrupt file is harmless: behaviour is then exactly the pre-2026-09-11
    one (fresh latch), never worse."""
    try:
        if not BREAKOUT_TICK_LATCH_FILE.exists():
            return
        saved = json.loads(BREAKOUT_TICK_LATCH_FILE.read_text())
        if not isinstance(saved, dict):
            return
        with _breakout_tick_lock:
            _breakout_tick_consumed.update({str(k): str(v) for k, v in saved.items()})
        logger.info(f"Restored breakout tick latch for {len(saved)} epic(s)")
    except Exception as e:
        logger.warning(f"Failed to load breakout tick latch: {e}")

# MTF pullback-entry state (StrategyConfig.pullback_entry_atr_frac/window). When a
# signal arms a pullback, we hold it here until price retraces frac×ATR toward the
# EMA (then enter at the better level) or the window expires (then drop it). Keyed
# by epic -> {"signal": TradeSignal, "target": float, "deadline": datetime}.
pending_pullback: dict[str, dict] = {}
bot_start_time: datetime = datetime.now()


def initialize() -> bool:
    """Initialize all components."""
    global client, strategy, risk_manager, telegram, rate_limiter, calendar, journal, screener

    # Load configs. A bad env value must stop the bot HERE, loudly and by name,
    # rather than surface later as a mis-sized order or a ZeroDivisionError inside
    # a daemon market thread. .env is hand-edited on the VPS and is not in git, so
    # the log line below is the only record of why the container refused to start;
    # the cron watchdog alerts on the resulting restart loop.
    try:
        ig_config = load_ig_config()
        telegram_config = load_telegram_config()
        trading_config = load_trading_config()
    except ConfigError as e:
        logger.critical(f"Refusing to start — bad configuration: {e}")
        return False

    # Initialize components
    client = IGClient(ig_config, cache_ttl_minutes=trading_config.cache_ttl_minutes)
    strategy = TradingStrategy(STRATEGY_PARAMS)
    risk_manager = RiskManager(trading_config)
    telegram = TelegramBot(telegram_config)
    rate_limiter = RateLimiter(requests_per_minute=25)
    calendar = EconomicCalendar(buffer_minutes=30)
    journal = TradeJournal()
    # Active-markets cap 8→11 (2026-06-12 veto-vs-outcome analysis,
    # scripts/screener_veto_outcomes.py). The score>=40 quality threshold earns
    # its keep — "Score too low" vetoes (band 0-34) were the only net-negative
    # band (−0.99R, correctly blocked losers). The 8-slot cap was the costly
    # part — "Below top 8" vetoes (score 45+) were net WINNERS (+3.27R) blocked
    # only for lack of a slot on a stale ≤4h-old rank. Raising to 11 admits those
    # while threshold=40 still kills the losers; real concurrency/diversification
    # now binds on MAX_POSITIONS=8 (actual capacity, not stale rank). Paper-trial:
    # re-pull the veto analysis in ~2wk. Caveat: Yahoo-futures proxy, thin sample.
    screener = MarketScreener(max_active=11)

    # Login to IG
    if not client.login():
        logger.error("Failed to login to IG")
        return False

    # Set IG client and risk manager references in telegram bot
    telegram.set_ig_client(client)
    telegram.set_risk_manager(risk_manager)
    telegram.set_journal(journal)
    telegram.set_screener(screener)
    telegram.load_daily_stats()

    # Get account balance
    balance = client.get_balance()
    if balance:
        logger.info(f"Account balance: £{balance:,.2f}")
    else:
        logger.warning("Could not retrieve account balance")

    # Restore breakout exit-routing tags BEFORE the first monitor cycle so a
    # re-adopted breakout position keeps its Donchian trail instead of falling
    # through to the momentum exit (review item 11). Cross-check against live
    # positions to prune deals that closed while we were down.
    # Tick-entry latch: which armed bar already fired before this restart. Needs no
    # broker call, so it sits outside the try below and cannot be skipped by one.
    _load_tick_latch()
    try:
        open_ids = {p.deal_id for p in (client.get_positions() or []) if p.deal_id}
        _load_breakout_deals(open_ids)
        _load_daily_trend_deals(open_ids)
        _load_pullback_deals(open_ids)
    except Exception as e:
        logger.warning(f"breakout_deals restore skipped: {e}")
    # Daily-trend bar store: seed once if thin (~130 REST points), else free.
    try:
        refresh_daily_trend_bars(boot=True)
    except Exception as e:
        logger.warning(f"daily-trend bar seed skipped: {e}")

    return True


def initialize_streaming(preserved_candles: dict = None) -> bool:
    """
    Initialize Lightstreamer streaming connection.

    Args:
        preserved_candles: Optional dict of epic -> DataFrame with candle data
                          to restore from a previous session (avoids data loss on refresh)
    """
    global stream_service

    if not LIGHTSTREAMER_AVAILABLE:
        logger.warning("Lightstreamer not available - falling back to polling mode")
        return False

    if not client.is_logged_in:
        logger.error("Must login before initializing streaming")
        return False

    try:
        ig_config = load_ig_config()
        is_demo = ig_config.acc_type.upper() == "DEMO"

        # Switch to SPREADBET account for streaming (CFD accounts don't support streaming)
        spreadbet_id = client.get_spreadbet_account_id()
        if spreadbet_id:
            if client.account_id == spreadbet_id:
                logger.info(f"Already on SPREADBET account ({spreadbet_id})")
            else:
                logger.info(f"Switching to SPREADBET account ({spreadbet_id})...")
                if not client.switch_account(spreadbet_id):
                    logger.warning("Failed to switch to SPREADBET account")
                else:
                    logger.info(f"Switched to SPREADBET account")
        else:
            logger.warning("No SPREADBET account found - streaming may not work")

        stream_service = IGStreamService(
            cst=client.cst,
            security_token=client.security_token,
            account_id=client.account_id,
            is_demo=is_demo,
            on_price_update=on_price_update,
            on_candle_complete=on_candle_complete,
        )

        # Connect to Lightstreamer
        if not stream_service.connect():
            logger.error("Failed to connect to Lightstreamer")
            return False

        # Subscribe to markets
        epics = [m.epic for m in MARKETS]
        names = [m.name for m in MARKETS]
        candle_intervals = [m.candle_interval for m in MARKETS]
        # Each market's own trading window, so the disk-cache staleness test can
        # tell "the market was shut" (keep the cache, 0 API points) from "we were
        # blind while it traded" (refetch) — see _cache_is_usable.
        trading_windows = [(m.trading_start, m.trading_end) for m in MARKETS]

        if not stream_service.subscribe_markets(
            epics, names, candle_intervals, trading_windows
        ):
            logger.error("Failed to subscribe to markets")
            return False

        # Initialize candles - prefer: preserved > disk cache > API
        logger.info("Initializing candle history...")
        trading_config = load_trading_config()

        # Try loading streamed candles from disk first (0 API calls)
        disk_candles = stream_service.load_candles_from_disk()

        for market in MARKETS:
            # 1. Preserved candles from stream reconnect (in-memory)
            if preserved_candles and market.epic in preserved_candles:
                df = preserved_candles[market.epic]
                if df is not None and not df.empty:
                    stream_service.initialize_candles(market.epic, df)
                    logger.info(f"  {market.name}: Restored {len(df)} candles from previous session")
                    continue

            # 2. Disk cache from previous restart (0 API calls)
            if market.epic in disk_candles:
                df = disk_candles[market.epic]
                if df is not None and not df.empty:
                    stream_service.initialize_candles(market.epic, df)
                    continue

            # 3. Fall back to API (costs data points)
            rate_limiter.wait_if_needed()
            resolution = interval_to_resolution(market.candle_interval)
            # Native-1h breakout markets evaluate the Donchian channel on this
            # very deque (no archive frame), and analyze_breakout needs n+2 = 57
            # bars. A 50-bar seed left Crude unable to signal for ~7h after its
            # epic change on 2026-09-04 — it missed a 55-bar low break at 14:00.
            # 60 keeps a small buffer; costs +10 points on three markets, once.
            num_points = trading_config.price_data_points
            if market.candle_interval >= 60 and breakout.has_breakout_config(market.epic):
                num_points = max(num_points, breakout.BREAKOUT_CONFIGS[market.epic].n + 5)
            df = client.get_historical_prices(
                market.epic,
                resolution=resolution,
                num_points=num_points,
                use_cache=True,  # Use price cache if fresh
            )
            if df is not None and not df.empty:
                stream_service.initialize_candles(market.epic, df)
            else:
                logger.warning(f"Could not initialize candles for {market.name}")

        logger.info("Streaming initialized successfully")
        return True

    except Exception as e:
        logger.exception(f"Error initializing streaming: {e}")
        return False


def _restore_htf_from_disk(only_missing: bool = False) -> int:
    """Load the last persisted HTF labels into htf_trends; returns how many were applied.

    only_missing=True leaves any label the current pass already set untouched, so a
    partial fetch keeps its fresh values and only the gaps are back-filled."""
    try:
        if not HTF_TRENDS_FILE.exists():
            return 0
        cached = json.loads(HTF_TRENDS_FILE.read_text())
    except Exception as e:
        logger.warning(f"Could not read {HTF_TRENDS_FILE.name}: {e}")
        return 0
    configured = {m.epic for m in MARKETS}
    applied = 0
    for epic, label in cached.items():
        if epic not in configured:
            continue    # market since removed from config.py (Bitcoin, 2026-09-09): don't resurrect it
        if only_missing and epic in htf_trends:
            continue
        htf_trends[epic] = label
        applied += 1
    return applied


def update_htf_trends(force: bool = False) -> None:
    """
    Fetch 1H candles and determine higher timeframe trend for each market.
    Called at startup (force=False) and every 24h thereafter (force=True).
    Also updates the market regime based on S&P 500 trend.

    The startup call is skipped if a successful refresh ran within
    HTF_REFRESH_COOLDOWN. Without this guard, every container restart spends
    ~390 API points (13 markets × 30) re-fetching HTF — disastrous during a watchdog-induced
    restart loop. The scheduled 24h refresh sets force=True to bypass the guard.
    """
    global market_regime, market_regime_confirmed
    from src.indicators import calculate_ema, add_all_indicators

    if not force:
        try:
            if LAST_HTF_REFRESH_FILE.exists() and HTF_TRENDS_FILE.exists():
                last_ts = datetime.fromisoformat(LAST_HTF_REFRESH_FILE.read_text().strip())
                since = datetime.now() - last_ts
                if since < HTF_REFRESH_COOLDOWN:
                    configured = {m.epic for m in MARKETS}
                    cached_trends = {e: l for e, l in json.loads(HTF_TRENDS_FILE.read_text()).items()
                                     if e in configured}
                    htf_trends.update(cached_trends)
                    # Also restore S&P 500 regime if present so trade decisions
                    # don't fall back to BULLISH default unnecessarily.
                    sp500_cached = htf_trends.get(SP500_EPIC)
                    if sp500_cached:
                        market_regime = sp500_cached
                        market_regime_confirmed = True
                    logger.info(
                        f"Skipping HTF refresh on startup — last successful refresh "
                        f"was {since.total_seconds()/3600:.1f}h ago "
                        f"(cooldown {HTF_REFRESH_COOLDOWN.total_seconds()/3600:.0f}h). "
                        f"Restored {len(cached_trends)} HTF trends from cache; saves ~{30 * len(cached_trends)} API points."
                    )
                    return
        except Exception as e:
            logger.warning(f"Could not restore HTF trends from cache, will refresh: {e}")

    logger.info("Updating higher timeframe trends...")

    labelled = 0  # markets given a label BY THIS PASS (not merely present in the dict)
    for market in MARKETS:
        try:
            rate_limiter.wait_if_needed()
            df = client.get_historical_prices(
                market.epic,
                resolution=market.htf_resolution,  # Per-market: HOUR for most, DAY for 1h-candle markets
                num_points=30,  # Need ~21 for EMA + buffer. Reduced from 50 to save API budget.
                use_cache=True,  # Use disk cache if fresh to save API calls
            )

            if df is None or len(df) < 21:
                # Don't set a value - leave it unset so we know fetch failed
                logger.warning(f"  {market.name}: Insufficient data for HTF trend")
                continue

            # Calculate EMAs on hourly data
            ema_9 = calculate_ema(df["close"], 9)
            ema_21 = calculate_ema(df["close"], 21)

            latest_ema_9 = ema_9.iloc[-1]
            latest_ema_21 = ema_21.iloc[-1]
            latest_close = df["close"].iloc[-1]

            # Determine trend
            if latest_ema_9 > latest_ema_21 and latest_close > latest_ema_21:
                htf_trends[market.epic] = "BULLISH"
            elif latest_ema_9 < latest_ema_21 and latest_close < latest_ema_21:
                htf_trends[market.epic] = "BEARISH"
            else:
                htf_trends[market.epic] = "NEUTRAL"
            labelled += 1

            logger.info(f"  {market.name}: HTF trend = {htf_trends[market.epic]}")

            # Classify market regime using hourly data (has ADX and ATR)
            try:
                df_with_indicators = add_all_indicators(df, STRATEGY_PARAMS)
                regime = classify_regime(df_with_indicators)
                market_regimes[market.epic] = regime
                logger.info(f"  {market.name}: Regime = {format_regime_status(regime)}")
            except Exception as re:
                logger.warning(f"  {market.name}: Could not classify regime: {re}")

        except Exception as e:
            logger.warning(f"Failed to get HTF trend for {market.name}: {e}")
            # Don't set a value - leave it unset so we know fetch failed

    # Fallback (2026-09-05): if this pass labelled nothing useful — every fetch was
    # weekend-skipped, or the API failed at boot with a marker too old for the cooldown
    # branch — reload the last persisted labels rather than run on an empty dict, which
    # left the regime "BULLISH unconfirmed" against a real BEARISH S&P. Only gaps are
    # filled, so a partial fetch keeps its fresh values.
    half = max(1, len(MARKETS) // 2)
    if labelled < half:
        restored = _restore_htf_from_disk(only_missing=True)
        if restored:
            logger.info(
                f"HTF refresh labelled {labelled}/{len(MARKETS)} markets — restored "
                f"{restored} from {HTF_TRENDS_FILE.name}"
            )

    # Update market regime based on S&P 500 trend
    sp500_trend = htf_trends.get(SP500_EPIC, None)

    if sp500_trend is not None:
        # Successfully fetched S&P 500 data - use real trend
        market_regime = sp500_trend
        market_regime_confirmed = True
        logger.info(f"Market regime (S&P 500): {market_regime} - {'Longs only' if market_regime == 'BULLISH' else 'Shorts only' if market_regime == 'BEARISH' else 'No trades'}")
    else:
        # Couldn't fetch S&P data - default to BULLISH
        # This allows longs while blocking riskier shorts until we have real data
        if not market_regime_confirmed:
            market_regime = "BULLISH"
            if client and client.is_weekend():
                logger.info("Market regime: Defaulting to BULLISH (weekend - markets closed)")
            else:
                logger.info("Market regime: Defaulting to BULLISH (S&P 500 data unavailable - possible API issue)")

    # Record a successful refresh so startup calls can skip if recent. "Successful"
    # means at least half the markets were LABELLED THIS PASS — a disk restore on a
    # weekday does not count, so a real API failure leaves the marker stale and the
    # staleness guard keeps retrying (hourly, see HTF_GUARD_RETRY). On a weekend the
    # persisted labels ARE the freshest the market can supply (Friday's close), so a
    # populated dict counts: without this a weekend boot with an old marker never
    # rewrote it and the guard re-fired every 60s until Monday (2026-09-05).
    present = sum(1 for m in MARKETS if m.epic in htf_trends)
    weekend = bool(client and client.is_weekend())
    if labelled >= half or (weekend and present >= half):
        try:
            LAST_HTF_REFRESH_FILE.parent.mkdir(parents=True, exist_ok=True)
            LAST_HTF_REFRESH_FILE.write_text(datetime.now().isoformat())
            # Configured markets only, so a market removed from config.py ages out of
            # the file instead of being restored and re-saved forever (Bitcoin lingered
            # as a 14th key after its 2026-09-09 removal).
            configured = {m.epic for m in MARKETS}
            HTF_TRENDS_FILE.write_text(json.dumps(
                {e: l for e, l in htf_trends.items() if e in configured}))
        except Exception as e:
            logger.warning(f"Could not write HTF refresh cache: {e}")

    # Take an at-refresh x-check sample while the REST values are FRESH. The hourly
    # sample compares archive-now against a REST value that may be many hours old, so
    # on its own it conflates two different things — the archive computing something
    # different, and the daily snapshot having gone stale. Those imply opposite fixes.
    # Only fires when this pass actually labelled something (the startup-cooldown path
    # returns before here, and a weekend-skipped pass restores STALE labels — sampling
    # those as "at-refresh" would mislabel a stale-vs-archive comparison as fresh-vs-fresh).
    if labelled:
        _observe_archive_htf(force=True, tag="at-refresh")


def _auto_roll_contract(market_config: 'MarketConfig') -> None:
    """
    Auto-detect and update expired futures contracts.

    When IG returns MARKET_ROLLED, fetch the current expiry from the API
    and update the market config in-memory. Notifies via Telegram.
    """
    try:
        info = client.get_market_info(market_config.epic)
        if not info or not info.expiry:
            logger.warning(f"Auto-roll: Could not get market info for {market_config.name}")
            return

        old_expiry = market_config.expiry
        new_expiry = info.expiry

        if new_expiry and new_expiry != old_expiry:
            market_config.expiry = new_expiry
            logger.info(
                f"Auto-rolled {market_config.name}: {old_expiry} -> {new_expiry}"
            )
            if telegram_loop:
                asyncio.run_coroutine_threadsafe(
                    telegram.send_notification(
                        f"🔄 *Contract Rolled*\n\n"
                        f"Market: {market_config.name}\n"
                        f"Old expiry: {old_expiry}\n"
                        f"New expiry: {new_expiry}\n\n"
                        f"_Updated automatically. Next signal will use new contract._"
                    ),
                    telegram_loop,
                )
        else:
            logger.warning(
                f"Auto-roll: {market_config.name} expiry unchanged ({old_expiry}). "
                f"Market may be temporarily offline."
            )

    except Exception as e:
        logger.error(f"Auto-roll failed for {market_config.name}: {e}")


def _screener_exempt_epics() -> set:
    """Epics that must not consume screener top-N slots: any market that is not
    LIVE-trading right now (shadow/observer/off modes — forex pairs included, via
    the same _market_mode). Recomputed every screen so a /mode flip takes effect
    at the next 30-min re-screen."""
    return {m.epic for m in MARKETS if _market_mode(m) not in ("momentum", "breakout")}


def run_daily_screen(periodic: bool = False) -> None:
    """Run the market screener using streaming data (zero API cost — streaming only).

    Two cadences (2026-06-12, intra-cycle-surger fix):
      - 6 session-aligned full screens (periodic=False) → full log dump.
      - a frequent re-screen (periodic=True, every 30 min) → catches a market
        whose score crosses the top-N cutoff BETWEEN the 4-hourly screens (e.g.
        NASDAQ surging 52→70 mid-morning, missed until the next scheduled screen).
        Logs ONE line when the active set is unchanged (HDD-safe); only on an
        actual active-set change does it dump the board to the log.
    Neither cadence sends to Telegram any more — see the note at the end.
    """
    if not screener or not stream_service:
        return

    # Groups that carry prices but not MARKET_STATE (CHART:TICK) need tradeable
    # state from REST instead. Piggy-backed on the screener's cadence — it is
    # already the right frequency, and get_market_info shares IG's per-key
    # non-trading rate limit with the live bot. No-op on the quote groups.
    if stream_service.needs_rest_market_state():
        try:
            stream_service.refresh_market_states(client)
        except Exception as e:
            logger.warning(f"REST market-state refresh skipped: {e}")

    prev_active = set(screener.active_epics)

    # Collect spreads from streaming data
    spreads = {}
    for epic, market in stream_service.markets.items():
        if market.bid > 0 and market.offer > 0:
            spreads[epic] = market.offer - market.bid

    scores = screener.run_screen(
        stream_service, htf_trends, spreads,
        exempt_epics=_screener_exempt_epics(),
    )
    new_active = set(screener.active_epics)
    changed = new_active != prev_active

    # Quiet path: a periodic re-screen that changed nothing — one line, no Telegram.
    if periodic and not changed:
        logger.info(f"Periodic screen: no active-set change ({len(new_active)} active)")
        return

    # Log results (session screen, or a periodic screen that DID change the set)
    active = [s for s in scores if s.is_active]
    inactive = [s for s in scores if not s.is_active and s.score > 0]
    label = "Periodic re-screen — ACTIVE SET CHANGED" if periodic else "Screener results"
    logger.info(f"{label}: {len(active)} active, {len(inactive)} inactive")
    for s in active:
        logger.info(f"  [ACTIVE] {s.name}: {s.score}/100 (ADX={s.adx}, ATR/Spread={s.atr_spread_ratio}x)")
    for s in inactive[:5]:
        logger.info(f"  [OFF] {s.name}: {s.score}/100 — {s.reason}")

    # No Telegram push (removed 2026-12-07). Since the 09-09 and
    # 10-30 demotions every market except Gold is in a shadow mode, so the
    # active set no longer decides any live trade — yet these pushes were ~22
    # messages a day (6 full boards + ~16 "Active markets updated"). The log
    # lines above remain, and /screener shows the board on demand.


def on_price_update(epic: str, market: MarketStream) -> None:
    """
    Callback for real-time price updates (fires on every tick).

    Uses streaming data to check break-even and ATR trail for open positions.
    Zero API cost for checking — only calls update_position_stop() when
    a threshold is actually crossed (throttled by 20% minimum move).
    """
    # Breakout ENTRY on the tick that crosses the armed channel, rather than at the
    # next candle close. Must run BEFORE the early return below: the entry case is
    # precisely when there is no open position, so gating it on known_positions would
    # make it dead code.
    _check_breakout_tick_trigger(epic, market)
    # ORB shadow (Wall St): builds its own 1-min bars from every tick. Observes only.
    _orb_on_tick(epic, market)

    if not known_positions:
        return

    # Find any open position on this epic
    for deal_id, position in list(known_positions.items()):
        if position.epic != epic:
            continue

        market_config = next((m for m in MARKETS if m.epic == epic), None)
        if not market_config:
            continue

        # Breakout positions are managed by the Donchian-trail in
        # check_positions_from_stream (per candle), not BE/ATR per tick. Skip here.
        # (Momentum forex positions are NOT in breakout_deals and DO get BE/ATR.)
        # Daily-trend positions: managed once a day by run_daily_trend only.
        if deal_id in breakout_deals or _daily_managed(deal_id):
            continue

        strategy_cfg = get_strategy_for_market(market_config)

        if position.open_level is None or position.stop_level is None:
            continue

        # --- Break-even check (on every tick) ---
        if deal_id not in breakeven_applied:
            if position.direction == "BUY":
                stop_distance = position.open_level - position.stop_level
                current_profit = (market.bid or 0) - position.open_level
            else:
                stop_distance = position.stop_level - position.open_level
                current_profit = position.open_level - (market.offer or 0)

            if stop_distance > 0 and (market.bid or 0) > 0:
                trigger_points = stop_distance * strategy_cfg.breakeven_trigger_pct
                if current_profit >= trigger_points:
                    # Lock in a fraction of the stop as profit instead of dead-entry.
                    # lock_pct < trigger_pct guarantees the new stop stays behind price.
                    lock_offset = stop_distance * getattr(
                        strategy_cfg, "breakeven_lock_pct", 0.0
                    )
                    if position.direction == "BUY":
                        new_stop = position.open_level + lock_offset
                    else:
                        new_stop = position.open_level - lock_offset
                    lock_note = (
                        f" (+{lock_offset:.1f}pt profit locked)" if lock_offset > 0 else ""
                    )
                    logger.info(
                        f"Break-even trigger for {market_config.name}: "
                        f"profit {current_profit:.1f} pts >= {trigger_points:.1f} pts "
                        f"({strategy_cfg.breakeven_trigger_pct:.0%} of stop). "
                        f"Moving stop {position.stop_level:.1f} -> {new_stop:.1f}{lock_note}"
                    )
                    success = client.update_position_stop(
                        deal_id=deal_id,
                        new_stop_level=new_stop,
                        new_limit_level=position.limit_level,
                        epic=epic, bid=market.bid, offer=market.offer,
                    )
                    if success:
                        breakeven_applied.add(deal_id)
                        trailing_stop_levels[deal_id] = new_stop
                        if telegram_loop:
                            asyncio.run_coroutine_threadsafe(
                                telegram.send_notification(
                                    f"🔒 *Break-Even Stop Set*\n\n"
                                    f"Market: {market_config.name}\n"
                                    f"Direction: {position.direction}\n"
                                    f"Entry: {position.open_level}\n"
                                    f"Stop moved: {position.stop_level:.1f} → {new_stop:.1f}\n"
                                    f"Current profit: {current_profit:.1f} pts\n\n"
                                    + (
                                        f"_Stop locks +{lock_offset:.1f}pt profit. ATR trail active._"
                                        if lock_offset > 0
                                        else "_Trade is now risk-free! ATR trail active._"
                                    )
                                ),
                                telegram_loop,
                            )
            continue  # Don't trail until BE is set

        # --- ATR trailing stop (on every tick, after break-even) ---
        df = market.to_dataframe()
        if df is None or len(df) < 20:
            continue

        from src.indicators import add_all_indicators as _add_indicators
        indicator_params = {
            "ema_fast": strategy_cfg.ema_fast,
            "ema_medium": strategy_cfg.ema_medium,
            "ema_slow": strategy_cfg.ema_slow,
            "rsi_period": strategy_cfg.rsi_period,
        }
        df = _add_indicators(df, indicator_params)
        atr = df.iloc[-1]["atr"]

        if atr != atr or atr <= 0:  # NaN check
            continue

        trail_distance = atr * strategy_cfg.atr_trail_mult
        current_stop = trailing_stop_levels.get(deal_id, position.open_level)

        if position.direction == "BUY":
            if not market.bid:
                continue
            new_trail = round(market.bid - trail_distance, 1)
            if new_trail <= current_stop:
                continue
        else:
            if not market.offer:
                continue
            new_trail = round(market.offer + trail_distance, 1)
            if new_trail >= current_stop:
                continue

        # 20% minimum move throttle — prevents excessive API calls
        if abs(new_trail - current_stop) < trail_distance * 0.2:
            continue

        logger.info(
            f"ATR trail for {market_config.name}: "
            f"stop {current_stop:.1f} -> {new_trail:.1f} "
            f"(ATR={atr:.1f}, trail={trail_distance:.1f})"
        )
        success = client.update_position_stop(
            deal_id=deal_id,
            new_stop_level=new_trail,
            new_limit_level=position.limit_level,
            epic=epic, bid=market.bid, offer=market.offer,
        )
        if success:
            trailing_stop_levels[deal_id] = new_trail


def on_candle_complete(epic: str, market: MarketStream) -> None:
    """
    Callback when a 5-minute candle completes.

    This is where we analyze the market and check for trade signals.
    """
    global last_analysis

    if not telegram.trading_enabled:
        return

    # Avoid analyzing too frequently (debounce)
    now = datetime.now()
    if epic in last_analysis:
        if (now - last_analysis[epic]).seconds < 60:
            return

    last_analysis[epic] = now

    # Run analysis in background to not block streaming
    threading.Thread(
        target=analyze_market_from_stream,
        args=(epic, market),
        daemon=True,
    ).start()


def _log_entry_refusal(epic: str, market_config, signal, kind: str, detail: str,
                       journal_it: bool) -> None:
    """Make the breakout entry gate visible. Until 2026-09-11 the three gates below
    returned with no log line and no journal row, so a break that fired during a
    startup cooldown (25 of 385 breaks in the tick log, 37 restarts in three weeks)
    left no trace — the same silent class _log_blocked_break closed for HTF blocks.

    Throttled to once per epic per KIND per hour: the hour-close path re-calls
    _execute_breakout_entry on every 5-minute candle for the whole confirmation hour
    (same closed 1h bar each time), so an unthrottled line would repeat 12x/hour.

    journal_it=False for the one-per-epic case by design: a journal row for "already
    in this trade" would double-count the trade, the distortion the shadow observer
    was silenced for in 46b1351. The two cooldown cases are real delayed or lost
    entries and do get a `Breakout-blocked: entry-gate` row."""
    try:
        now = datetime.now()
        prev = _breakout_entry_refusal_last.get(epic)
        if prev and prev[0] == kind and (now - prev[1]) < timedelta(minutes=60):
            return
        _breakout_entry_refusal_last[epic] = (kind, now)
        logger.info(f"⛔ Breakout entry refused [{market_config.name}]: {kind} — {detail}")
        if journal_it and journal:
            journal.log_rejected_signal(
                epic=epic, market_name=market_config.name,
                direction=(signal.signal.value if signal.signal else "HOLD"),
                confidence=float(getattr(signal, "confidence", 0.0) or 0.0),
                adx=float(getattr(signal, "atr", 0.0) or 0.0), rsi=0.0,
                reject_reason=f"Breakout-blocked: entry-gate {kind} ({detail})",
            )
    except Exception as e:   # instrumentation must never break the order path
        logger.debug(f"Entry-refusal logging failed for {epic}: {e}")


def _breakout_direction_blocked(market_config, signal) -> bool:
    """True when a LIVE breakout entry is the wrong way round for a market pinned to
    one direction by MarketConfig.allowed_direction.

    Until 2026-09-15 `allowed_direction` was read in exactly ONE place —
    analyze_market_from_stream, the MOMENTUM path — and src/breakout.py never
    referenced it at all. Setting it on a breakout market was therefore a SILENT
    NO-OP: the flag looked applied, logged nothing, and blocked nothing. Same class
    as the Crude epic sitting OFFLINE for 16 days while every other subsystem
    reported it alive. The gate below is checked in _execute_breakout_entry, which
    is the single funnel BOTH live routes pass through (hour-close via
    analyze_forex_breakout, and tick-cross via _check_breakout_tick_trigger), so a
    future third caller inherits it rather than bypassing it.

    Live only, by construction: shadow and observer arms return before
    _execute_breakout_entry, and analyze_forex_breakout deliberately routes a
    blocked LIVE signal into the shadow branch so the counterfactual is still
    snapshotted and resolved in R. The pre-registered 2026-09-14 test — judge the
    Gold/GBP short leg on shorts taken AFTER that date — therefore still resolves."""
    allowed = (getattr(market_config, "allowed_direction", "") or "").strip()
    if not allowed or signal is None or getattr(signal, "signal", None) is None:
        return False
    return signal.signal.value != allowed


def _execute_breakout_entry(epic: str, market: MarketStream, market_config, signal, df) -> None:
    """Place a LIVE breakout order (market mode 'breakout'). ISOLATED from the
    momentum pipeline with its own essential gates (one-per-epic, loss cooldown,
    trading hours, IG min-stop clamp, spread, position sizing) so a bug here cannot
    touch the momentum book. Exit is the Donchian-trail (_update_breakout_trail) plus
    the broker stop; a stop/limit fill is cleaned up by external-close detection."""
    # Direction restriction (MarketConfig.allowed_direction). FIRST gate, so a
    # blocked entry is journalled as direction-restricted rather than being
    # attributed to whichever later gate happened to catch it. Entry-only: open
    # positions, trails and exits are untouched.
    if _breakout_direction_blocked(market_config, signal):
        _log_entry_refusal(
            epic, market_config, signal, "direction-restricted",
            f"market is {market_config.allowed_direction}-only", journal_it=True)
        return
    # One breakout position per epic. Daily-trend positions on the same epic are
    # IGNORED here (user decision 2026-09-09): the two strategies coexist on Gold,
    # otherwise a multi-week daily hold would block every 1h breakout entry.
    blocker = next((p for p in known_positions.values()
                    if p.epic == epic and not _daily_managed(p.deal_id)), None)
    if blocker is not None:
        _log_entry_refusal(epic, market_config, signal, "position open",
                           f"{blocker.direction} {blocker.deal_id} already open on epic",
                           journal_it=False)
        return
    # Loss cooldown (shared map) — don't immediately re-enter after a stop-out.
    if epic in loss_cooldown_until and datetime.now() < loss_cooldown_until[epic]:
        left = (loss_cooldown_until[epic] - datetime.now()).total_seconds() / 60
        _log_entry_refusal(epic, market_config, signal, "loss cooldown",
                           f"{left:.0f}m left", journal_it=True)
        return
    # Post-restart cooldown — let streaming candles re-accumulate before acting.
    # NB the breakout frame is archive-built, so this is a pure blackout for it; it
    # is a DELAY not a loss unless the cooldown outlives the confirmation hour,
    # because the :05 path retries every 5 minutes. Exempting it is an order-path
    # decision left open on 2026-09-11 — for now it is merely visible.
    mins_up = (datetime.now() - bot_start_time).total_seconds() / 60
    if mins_up < STARTUP_COOLDOWN_MINUTES:
        _log_entry_refusal(epic, market_config, signal, "startup cooldown",
                           f"{mins_up:.0f}/{STARTUP_COOLDOWN_MINUTES}m since boot",
                           journal_it=True)
        return
    # Trading hours (same logic as the momentum gate). UTC — see utc_hour().
    h = utc_hour()
    ts, te = market_config.trading_start, market_config.trading_end
    outside = (h < ts or h >= te) if ts < te else (te <= h < ts)
    if outside:
        logger.info(f"[BREAKOUT] {market_config.name}: outside hours ({h:02d} UTC) — skip")
        return
    # Market tradeable + clamp stop/limit to IG's live minimum.
    info = client.get_market_info(epic)
    if info:
        if info.market_status != "TRADEABLE":
            logger.info(f"[BREAKOUT] {market_config.name}: market_status={info.market_status} — skip")
            return
        if info.min_stop_distance > 0:
            ig_min = info.min_stop_distance + 0.5
            signal.stop_distance = max(signal.stop_distance, ig_min)
            # No limit clamp — breakout runs no take-profit (limit stays 0; the
            # Donchian-trail is the only exit, so winners can run).
    # Spread safety — don't enter when the stop is within 1.5x the spread.
    if market.bid and market.offer:
        spread = market.offer - market.bid
        if spread > 0 and signal.stop_distance < spread * 1.5:
            logger.warning(f"[BREAKOUT] {market_config.name}: stop {signal.stop_distance:.1f} < 1.5x spread ({spread:.1f}) — skip")
            return
    # Position size (absolute-£ risk cap applies inside calculate_position_size).
    ps = risk_manager.calculate_position_size(
        client.get_balance(), signal.stop_distance, market_config,
        ig_min_size=info.min_deal_size if info else None,
    )
    if not ps.approved:
        now = datetime.now()
        last = _breakout_sizing_warn_last.get(epic)
        if last is None or now - last >= timedelta(minutes=60):
            _breakout_sizing_warn_last[epic] = now
            logger.warning(f"[BREAKOUT] {market_config.name}: size not approved ({ps.reason}) — skip "
                           f"(repeats for this market suppressed for 60 min)")
        # Journal it too. This path logged and returned, so breakout cap-skips
        # existed ONLY in the container log: `rejected_signals` held 12 rows ever,
        # all momentum, all 2026-06, none Gold — while 9 real Gold breakout
        # cap-skips sat in the log on 2026-08-06 (`Min size 1.0 x stop 46.0 risks
        # £46.02 > £45.00`), one of them dropping a whole entry. Any query asking
        # "how often do we cap-skip?" therefore returned a FALSE ZERO for every
        # breakout market — and Gold, the only market on live breakout, skips
        # ~16% of its Donchian break bars because min_deal_size 1.0 x a 2xATR stop
        # clears the £45 cap. Reason is prefixed to keep breakout rows separable
        # from momentum's in a table with no strategy column, matching the
        # `Breakout-blocked:` convention in _log_blocked_break.
        try:
            if journal:
                journal.log_rejected_signal(
                    epic=epic, market_name=market_config.name,
                    direction=(signal.signal.value if signal.signal else "HOLD"),
                    confidence=float(getattr(signal, "confidence", 0.0) or 0.0),
                    adx=float(getattr(signal, "adx", 0.0) or 0.0),
                    rsi=float(getattr(signal, "rsi", 0.0) or 0.0),
                    reject_reason=f"Breakout-sizing: {ps.reason}",
                )
        except Exception as e:   # instrumentation must never break the order path
            logger.debug(f"Breakout rejection journalling failed for {epic}: {e}")
        return
    _calendar_note_breakout(epic, market_config)
    logger.info(
        f"🟢 Breakout OPEN {signal.signal.value} {market_config.name}: size={ps.size} "
        f"stop={signal.stop_distance} limit={signal.limit_distance} — {signal.reason}"
    )
    result = client.open_position(
        epic=epic, direction=signal.signal.value, size=ps.size,
        stop_distance=signal.stop_distance, limit_distance=signal.limit_distance,
        # Prefer the instrument's CURRENT expiry from market info: Month1 futures
        # (e.g. Crude) roll monthly, so a hardcoded config expiry goes stale and
        # IG rejects the order. Config value is the fallback only.
        expiry=(info.expiry if info and getattr(info, "expiry", "") else market_config.expiry),
    )
    if not result:
        err = client.last_error or "unknown"
        logger.warning(f"[BREAKOUT] {market_config.name}: open failed ({err})")
        if telegram_loop:
            asyncio.run_coroutine_threadsafe(
                telegram.notify_error(f"Breakout open failed on {market_config.name}: {err}"), telegram_loop)
        return
    deal_id = result.get("dealId", "")
    if not deal_id:
        return
    breakout_deals.add(deal_id)
    _save_breakout_deals()
    known_positions[deal_id] = Position(
        deal_id=deal_id, epic=epic, direction=signal.signal.value, size=ps.size,
        open_level=result.get("level", signal.entry_price),
        stop_level=result.get("stopLevel"), limit_level=result.get("limitLevel"),
        profit_loss=0.0, created_date=datetime.now().isoformat(),
    )
    journal.log_entry(
        deal_id=deal_id, epic=epic, market_name=market_config.name,
        direction=signal.signal.value, size=ps.size,
        entry_price=result.get("level", signal.entry_price),
        stop_distance=signal.stop_distance, limit_distance=signal.limit_distance,
        confidence=signal.confidence, reason=signal.reason, strategy="breakout",
        atr=signal.atr, htf_trend=htf_trends.get(epic, "NEUTRAL"),
    )
    if telegram_loop:
        asyncio.run_coroutine_threadsafe(
            telegram.notify_trade_opened(
                market_config.name, signal.signal.value, ps.size,
                result.get("level", signal.entry_price),
                signal.stop_distance, signal.limit_distance,
            ), telegram_loop)


# 1h trail frame per epic, keyed on the latest closed hour. The Donchian-M level is
# computed from CLOSED hourly bars, so it cannot change within an hour — rebuilding
# the frame (an archive read) on every one-minute position check would be pure waste.
_breakout_trail_frame: dict[str, tuple] = {}


def _trail_frame(position, df):
    """The frame the Donchian trail must be measured on: 1h for markets that stream
    sub-hourly, the native frame otherwise.

    2026-08-10 bug fix. exit_channel takes M=n//2 bars of WHATEVER frame it is given,
    so handing it Gold's native 5m stream made the trail a 27x5m = 2.25h channel
    instead of the validated 27h — while entry correctly used _breakout_frame_1h
    (126300d). Entry and exit ran different strategies; replay reproduced all 8 live
    exits on the native frame and only 1 on the 1h frame. Resolved HERE rather than at
    the call site because that split is exactly how the bug arose: one caller was
    updated and the other was not.

    2026-08-11 follow-up: drop_forming=False. The first fix handed the trail the
    ENTRY frame (closed hours only), so exit_channel's own df[-1] drop removed a real
    CLOSED bar and the window ended an hour early — one bar staler than forex, than
    backtest_forex_breakout.py's `.shift(1)`, and than _resolve_breakout_shadow (which
    re-includes the tested bar via iloc[:base+i+1], so the v3 shadow numbers were
    modelling a trail live did not run). Including the forming hour makes df[-1] the
    bar in progress for every market, so all four agree. Measured impact on the 11
    live breakout trades: 10 identical, DXY #284 +2.3 pts — a consistency fix, not a
    P&L one. The cached frame's forming row is stale within the hour but exit_channel
    never reads it; every bar in the window is closed and immutable."""
    mc = next((m for m in MARKETS if m.epic == position.epic), None)
    if not mc or getattr(mc, "candle_interval", 60) >= 60:
        return df  # already hourly (forex, Crude) — untouched
    try:
        hour = df["date"].iloc[-1].floor("h")
    except Exception:
        hour = None
    cached = _breakout_trail_frame.get(position.epic)
    if cached and hour is not None and cached[0] == hour:
        return cached[1]
    frame = _breakout_frame_1h(position.epic, df, drop_forming=False)
    if frame is not None and hour is not None:
        _breakout_trail_frame[position.epic] = (hour, frame)
    return frame


def _update_breakout_trail(position, df) -> None:
    """Donchian-trail exit for an open breakout position: ratchet the broker stop to
    the prior M-bar opposite channel (only ever TIGHTEN, never loosen below the entry
    stop). The broker enforces it; a break of the channel closes the trade and
    external-close detection handles cleanup. Replaces BE/ATR/MACD for forex."""
    if position.stop_level is None:
        return
    df = _trail_frame(position, df)
    if df is None:
        return  # frame unavailable — keep the existing broker stop, never widen it
    level = breakout.exit_channel(df, position.epic, position.direction)
    if level is None:
        return
    cur = trailing_stop_levels.get(position.deal_id, position.stop_level)
    new_stop = round(level, 1)
    if position.direction == "BUY":
        if new_stop <= cur:   # only tighten upward
            return
    else:
        if new_stop >= cur:   # only tighten downward
            return
    # Streaming quote for the refusal diagnostics only — never gates the trail,
    # so a missing MarketStream costs a thinner log line and nothing else.
    try:
        quote = stream_service.get_market_data(position.epic) if stream_service else None
    except Exception:
        quote = None
    if client.update_position_stop(
        position.deal_id, new_stop, position.limit_level,
        epic=position.epic,
        bid=getattr(quote, "bid", None), offer=getattr(quote, "offer", None),
    ):
        trailing_stop_levels[position.deal_id] = new_stop
        logger.info(f"📉 Breakout trail [{position.epic}]: stop {cur:.1f} -> {new_stop:.1f} (Donchian exit channel)")


def _arm_breakout_levels(epic: str, market_config, df, htf_trend: str, live: bool) -> None:
    """Arm the Donchian channel for tick-triggered entry on the NEXT bar.

    Called from analyze_forex_breakout with the SAME frame analyze_breakout is about to
    use — for sub-1h markets that is the _breakout_frame_1h output, not the native 5m
    stream. Handing this the wrong frame silently arms a channel of the wrong length,
    which is the trap that misframed the Donchian trail in 0057aa9.
    """
    if BREAKOUT_TICK_ENTRY == "off":
        return
    try:
        ch = breakout.arm_channel(df, market_config, htf_trend)
        if ch is None:
            return
        with _breakout_tick_lock:
            prev = _breakout_armed.get(epic)
            # Re-evaluating the SAME closed bar (the 30-min re-screen, a debounced
            # candle callback, a restart replay) must NOT clear a consumed latch —
            # that would re-open the very tick loop the latch exists to prevent.
            if prev is not None and prev["channel"].bar_time == ch.bar_time:
                prev["live"] = live
                return
            # A bar whose crossing already fired before a restart stays consumed —
            # otherwise the first analysis pass after boot re-arms it fresh and the
            # same crossing fires a second time (the 16-of-17 restart double-fires).
            consumed = _breakout_tick_consumed.get(epic) == ch.bar_time
            _breakout_armed[epic] = {
                "channel": ch, "live": live, "consumed": consumed,
                "armed_at": datetime.now(),
            }
        logger.debug(
            f"[TICK-ARM] {market_config.name}: {ch.lower:.1f}-{ch.upper:.1f} "
            f"stop={ch.stop_distance} htf={ch.htf_trend} bar={ch.bar_time} live={live}"
            + (" — latch restored CONSUMED (fired before restart)" if consumed else "")
        )
    except Exception as e:   # arming must never break the analysis path
        logger.debug(f"Breakout arm failed for {epic}: {e}")


def _check_breakout_tick_trigger(epic: str, market: MarketStream) -> None:
    """Fire (or, in log mode, record) a breakout entry the moment a tick crosses the
    armed channel — instead of waiting for the candle to close.

    Runs on the STREAMING thread on every tick, so it does no pandas work and returns
    on a dict lookup in the overwhelmingly common case. Comparison is on MID price to
    match analyze_breakout, whose channel is built from mid-price candles; the
    executable price (offer for a buy, bid for a sell) is recorded alongside so the
    realised slip can be measured against the level.
    """
    if BREAKOUT_TICK_ENTRY == "off":
        return
    armed = _breakout_armed.get(epic)
    if armed is None or armed["consumed"]:
        return
    ch = armed["channel"]
    mid = market.mid_price
    if not mid:
        return
    if mid >= ch.upper:
        direction, level, exec_price = "BUY", ch.upper, (market.offer or mid)
        if ch.htf_filter and ch.htf_trend != "BULLISH":
            return          # blocked, NOT consumed — HTF cannot change within a bar
    elif mid <= ch.lower:
        direction, level, exec_price = "SELL", ch.lower, (market.bid or mid)
        if ch.htf_filter and ch.htf_trend != "BEARISH":
            return
    else:
        return

    # --- claim the latch. Exactly one tick may pass this point per armed bar. ---
    with _breakout_tick_lock:
        cur = _breakout_armed.get(epic)
        if cur is None or cur is not armed or cur["consumed"]:
            return
        cur["consumed"] = True
        _breakout_tick_consumed[epic] = ch.bar_time
    _save_tick_latch()   # outside the lock: disk must never stall an arming thread

    market_config = next((m for m in MARKETS if m.epic == epic), None)
    if market_config is None:
        return
    slip = (exec_price - level) if direction == "BUY" else (level - exec_price)
    slip_r = (slip / ch.stop_distance) if ch.stop_distance else 0.0
    tag = "LIVE" if (armed["live"] and BREAKOUT_TICK_ENTRY == "live") else "log"
    if tag != "LIVE" and _live_breakout_position(epic):
        return  # already in this trade: a log-only cross on it is noise (latch stays consumed)
    logger.info(
        f"⚡ Breakout TICK-CROSS [{market_config.name}] {direction} @ {exec_price:.1f} "
        f"(level {level:.1f}, slip {slip:+.1f}pt = {slip_r:+.3f}R, stop {ch.stop_distance}) "
        f"[{tag}]"
    )
    try:
        if journal:
            # No schema change: discriminated by reason prefix, matching the existing
            # Breakout-blocked: / Breakout-shadow: / Breakout-sizing: convention.
            journal.log_rejected_signal(
                epic=epic, market_name=market_config.name, direction=direction,
                confidence=0.7, adx=ch.atr, rsi=0.0,
                reject_reason=(f"Breakout-tick[{tag}]: level={level:.1f} exec={exec_price:.1f} "
                               f"slip={slip:+.1f} slipR={slip_r:+.3f} stop={ch.stop_distance} "
                               f"bar={ch.bar_time}"),
            )
    except Exception as e:
        logger.debug(f"Tick-cross journalling failed for {epic}: {e}")

    if tag != "LIVE":
        return
    # --- live: build the signal analyze_breakout would have built and reuse the ---
    # --- EXISTING order path unchanged, so every gate still applies.            ---
    sig = TradeSignal(
        signal=Signal.BUY if direction == "BUY" else Signal.SELL,
        epic=epic, market_name=market_config.name, confidence=0.7,
        entry_price=exec_price, stop_distance=ch.stop_distance,
        limit_distance=breakout.limit_distance_for(epic, direction),
        reason=(f"Breakout: {direction} tick-cross of channel @ {level:.1f} "
                f"(stop {ch.stop_distance}={breakout.BREAKOUT_CONFIGS[epic].stop_atr_mult}xATR, "
                f"HTF={ch.htf_trend})"),
        atr=ch.atr, break_level=round(level, 2),
    )
    # df is unused by _execute_breakout_entry (it gates on market info + risk, not the
    # frame), and the stream thread has no 1h frame to hand it.
    _execute_breakout_entry(epic, market, market_config, sig, None)


def analyze_forex_breakout(epic: str, market: MarketStream, market_config, fx_mode: str) -> None:
    """Forex breakout entry path. 'shadow' = observe-only (log + journal, no order);
    'breakout' = LIVE (places the order via _execute_breakout_entry). Momentum
    strategy.analyze never runs for forex; the exit is the Donchian-trail (managed in
    check_positions_from_stream) plus the broker stop."""
    try:
        if market.market_state != "TRADEABLE":
            return
        df = market.to_dataframe()
        if df is None or len(df) < 50:
            return
        # Breakout N is calibrated in 1h bars. Markets that stream sub-1h candles
        # (indices/Gold at 5m) can't form a 55-bar 1h channel from the 100-candle
        # stream deque — build the frame from archive + stream tail instead.
        # Native-1h markets (forex, Crude) keep the stream frame (3+ weeks deep).
        if getattr(market_config, "candle_interval", 60) < 60:
            df = _breakout_frame_1h(epic, df)
            if df is None or len(df) < 60:
                return
        current_price = market.mid_price
        htf_trend = htf_trends.get(epic, "NEUTRAL")
        # Arm the NEXT bar's channel for tick-triggered entry. Deliberately before the
        # HOLD return below: the whole point is to be armed on bars where nothing has
        # broken YET, and `df` here is already the frame analyze_breakout will use.
        _arm_breakout_levels(epic, market_config, df, htf_trend,
                             live=(fx_mode == "breakout"))
        # Resolve open shadow episodes on every pass, including when this market is
        # now trading breakout LIVE — rows snapshotted before a /mode flip still
        # deserve their verdict.
        _resolve_breakout_shadow(epic, df)
        signal = breakout.analyze_breakout(df, market_config, current_price, htf_trend)
        if signal.signal == Signal.HOLD:
            _log_blocked_break(epic, market.name, signal)
            return
        # Scoped to LIVE mode on purpose. S&P 500 / FTSE / AI Index already carry
        # allowed_direction="BUY" for the momentum path while running the breakout
        # SHADOW observer; without this scope their SELL shadow rows would silently
        # change reject_reason prefix and drop out of any existing
        # "Breakout-shadow:" query.
        direction_blocked = (fx_mode == "breakout"
                             and _breakout_direction_blocked(market_config, signal))
        if fx_mode != "breakout" or direction_blocked:
            # SHADOW — observe-only. Also reached when this market trades breakout
            # LIVE but the signal is the wrong way for its allowed_direction: reusing
            # the shadow branch (rather than returning) keeps the blocked side
            # measured in R via _snapshot_breakout_shadow/_resolve_breakout_shadow,
            # which is what the 2026-09-14 pre-registration needs. The hard gate in
            # _execute_breakout_entry still backstops the tick route.
            #
            # If a LIVE breakout position is already open on this epic (entered
            # before a /mode flip to shadow — Crude 2026-09-09), the strategy could
            # not re-enter anyway: the live trade IS the outcome, and an hourly
            # "would BUY" would double-count it in rejected_signals. Momentum /
            # daily-trend positions are not counted (see the helper).
            if _live_breakout_position(epic):
                return
            tag = (f"direction-restricted {market_config.allowed_direction}-only"
                   if direction_blocked else "shadow")
            logger.info(
                f"🔬 Breakout [{market.name}] ({tag}): would {signal.signal.value} "
                f"@ {current_price:.1f} — {signal.reason}"
            )
            try:
                journal.log_rejected_signal(
                    epic=epic, market_name=market.name, direction=signal.signal.value,
                    confidence=signal.confidence, adx=signal.atr, rsi=0.0,
                    reject_reason=(
                        f"Breakout-shadow{'[direction-restricted]' if direction_blocked else ''}: "
                        f"{signal.reason}"),
                )
            except Exception:
                pass
            _snapshot_breakout_shadow(epic, market.name, signal, df)
            return
        # LIVE breakout.
        _execute_breakout_entry(epic, market, market_config, signal, df)
    except Exception as e:
        logger.warning(f"Forex breakout analysis failed for {market.name}: {e}")


VALID_MARKET_MODES = ("off", "momentum", "shadow", "breakout", "breakout-shadow")

# Blocked-break log throttle: epic -> (reason, last_logged_at).
_breakout_block_last: dict[str, tuple] = {}


def _log_blocked_break(epic: str, market_name: str, signal) -> None:
    """Log a break that FIRED but was filtered out — the silent case that made a
    friend's bot look idle while ours traded Gold twice (2026-08-10).

    analyze_breakout returns HOLD for two very different situations: 'no break'
    (nothing happened, uninteresting) and 'break blocked' (the setup was there and
    a filter vetoed it, which is exactly what you want when reconciling two bots or
    asking why a market went quiet). Both used to return silently. Only the blocked
    case is logged, and only on a CHANGE of reason or once an hour, so a break that
    stays blocked for a day does not spam the log or rejected_signals."""
    try:
        reason = getattr(signal, "reason", "") or ""
        if "blocked" not in reason:
            return  # 'No break' / 'ATR not ready' — genuinely nothing to say
        now = datetime.now()
        prev = _breakout_block_last.get(epic)
        if prev and prev[0] == reason and (now - prev[1]) < timedelta(minutes=60):
            return
        _breakout_block_last[epic] = (reason, now)
        logger.info(f"⛔ Breakout blocked [{market_name}]: {reason}")
        if journal:
            journal.log_rejected_signal(
                epic=epic, market_name=market_name,
                direction=(signal.signal.value if signal.signal else "HOLD"),
                confidence=0.0, adx=getattr(signal, "atr", 0.0) or 0.0, rsi=0.0,
                reject_reason=f"Breakout-blocked: {reason}",
            )
    except Exception as e:
        logger.debug(f"Blocked-break logging failed for {epic}: {e}")


# Always-on breakout shadow observer: last evaluation time per epic (hourly cap —
# the 1h Donchian channel only changes on hour boundaries, so more is just noise).
_breakout_observe_last: dict[str, datetime] = {}


def _breakout_frame_1h(epic: str, stream_df, drop_forming: bool = True) -> Optional["pd.DataFrame"]:
    """1-hour OHLC frame for the Donchian breakout path, for markets whose native
    candle_interval < 60. The in-memory stream keeps only 100 candles (~8h at 5m)
    — nowhere near a 55-bar 1h channel — so this merges the durable candle archive
    (may lag up to the 15-min archiver cadence) with the live stream tail, de-dupes,
    and resamples to 1h.

    drop_forming: the ENTRY path (analyze_breakout) wants df[-1] to be the bar being
    TESTED for a break — a fully-closed hour — so it keeps the default True. The TRAIL
    (exit_channel via _trail_frame) wants df[-1] to be the bar in PROGRESS, because
    both helpers drop df[-1] and measure the window before it; the validated model is
    `low.rolling(m).min().shift(1)` (backtest_forex_breakout.py:81) — at bar i the level
    in force is the min over the m bars immediately preceding i. Native-1h markets get
    that for free (their raw stream frame ends with the forming hour), so passing them a
    closed-only frame here would measure an hour too far back. 2026-08-11 fix."""
    import pandas as pd
    from src.streaming import CANDLE_ARCHIVE_DIR

    frames = []
    path = CANDLE_ARCHIVE_DIR / f"{epic}.jsonl"
    try:
        if path.exists():
            rows = []
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue  # tolerate a torn concurrent append
            if rows:
                adf = pd.DataFrame(rows)
                adf["date"] = pd.to_datetime(adf["timestamp"])
                frames.append(adf[["date", "open", "high", "low", "close"]])
    except Exception as e:
        logger.debug(f"Breakout frame: archive read failed for {epic}: {e}")
    if stream_df is not None and not stream_df.empty and "date" in stream_df.columns:
        frames.append(stream_df[["date", "open", "high", "low", "close"]])
    if not frames:
        return None
    df = (pd.concat(frames).drop_duplicates(subset="date")
          .sort_values("date").set_index("date"))
    hourly = df.resample("1h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if len(hourly) < 2:
        return None
    if drop_forming:
        return hourly.iloc[:-1].reset_index()  # drop the still-forming hour
    return hourly.reset_index()


def _observe_breakout_shadow(epic: str, market: MarketStream, market_config) -> None:
    """ALWAYS-ON breakout observer (2026-07-24, user request): for every market
    with a BREAKOUT_CONFIGS entry (forex pairs included since their fold into
    /mode, 2026-09-09), log 1h Donchian signals in shadow
    ALONGSIDE the market's live strategy — momentum keeps trading; this only
    writes rejected_signals 'Breakout-shadow:' rows. This is the per-EPIC breakout
    validation the Yahoo cash proxies can't provide (no overnight bars). At most
    one evaluation per epic per hour. Markets whose MODE is breakout(-shadow)
    are skipped — their signals already log via the mode path."""
    try:
        if not breakout.has_breakout_config(epic):
            return
        now = datetime.now()
        last = _breakout_observe_last.get(epic)
        if last and (now - last) < timedelta(minutes=60):
            return
        _breakout_observe_last[epic] = now
        df = _breakout_frame_1h(epic, market.to_dataframe())
        if df is None or len(df) < 60:
            return
        # Arm the tick-entry channel here TOO, not just on the /mode breakout path.
        # These are the 8 indices + AI Index — the bulk of the shadow sample (36
        # signals in 10 days across 12 markets vs a handful on the live path), so
        # without this Phase 1 would measure the slip on ~5 markets instead of 13.
        # live=False unconditionally: this observer is observe-only by definition,
        # so even BREAKOUT_TICK_ENTRY=live can never place an order from here.
        # The hourly cap is correct rather than merely tolerable — the 1h Donchian
        # channel cannot change within an hour.
        _arm_breakout_levels(epic, market_config, df, htf_trends.get(epic, "NEUTRAL"),
                             live=False)
        # Resolve first, and unconditionally: an episode opened days ago must close
        # out on the trail even on an hour that produces no new signal.
        _resolve_breakout_shadow(epic, df)
        sig = breakout.analyze_breakout(
            df, market_config, market.mid_price, htf_trends.get(epic, "NEUTRAL"))
        if sig.signal == Signal.HOLD:
            _log_blocked_break(epic, market_config.name, sig)
            return
        logger.info(
            f"🔬 Breakout observer [{market_config.name}]: would {sig.signal.value} "
            f"@ {market.mid_price:.1f} — {sig.reason}"
        )
        journal.log_rejected_signal(
            epic=epic, market_name=market_config.name, direction=sig.signal.value,
            confidence=sig.confidence, adx=sig.atr, rsi=0.0,
            reject_reason=f"Breakout-shadow: {sig.reason}",
        )
        _snapshot_breakout_shadow(epic, market_config.name, sig, df)
    except Exception as e:
        logger.debug(f"Breakout observer failed for {epic}: {e}")


def _market_mode(market_config) -> str:
    """Effective strategy mode for ANY market — forex pairs included since
    2026-09-09, when the separate global /forex toggle was folded into /mode.

    Precedence: runtime /mode override (telegram.market_modes, persisted in
    data/market_modes.json) > MarketConfig.default_mode > shadow_only-derived
    ("shadow") > "momentum". Keep in sync with telegram_bot._effective_mode.
    """
    override = getattr(telegram, "market_modes", {}).get(market_config.epic)
    if override in VALID_MARKET_MODES:
        return override
    if getattr(market_config, "default_mode", None) in VALID_MARKET_MODES:
        return market_config.default_mode
    return "shadow" if getattr(market_config, "shadow_only", False) else "momentum"


# =============================================================================
# DAILY-TREND strategy (2026-09-09) — src/daily_trend.py + src/daily_bars.py
# =============================================================================

def _daily_trend_mode(market_config) -> str:
    """Effective DAILY-TREND mode: /daily override (telegram.daily_trend_modes,
    persisted in data/daily_trend_modes.json) > MarketConfig.daily_trend > "off".
    Keep in sync with telegram_bot._effective_daily_mode (pinned by a test)."""
    override = getattr(telegram, "daily_trend_modes", {}).get(market_config.epic)
    if override in daily_trend.VALID_DAILY_TREND_MODES:
        return override
    cfg = getattr(market_config, "daily_trend", None)
    return cfg if cfg in daily_trend.VALID_DAILY_TREND_MODES else "off"


def _daily_trend_markets() -> list:
    return [m for m in MARKETS
            if daily_trend.has_daily_trend_config(m.epic) and _daily_trend_mode(m) != "off"]


def _daily_trend_open_position(epic: str):
    for deal_id, p in known_positions.items():
        if p.epic == epic and deal_id in daily_trend_deals:
            return p
    return None


def _load_daily_trend_state() -> dict:
    try:
        if DAILY_TREND_STATE_FILE.exists():
            return json.loads(DAILY_TREND_STATE_FILE.read_text())
    except Exception as e:
        logger.warning(f"[DAILY-TREND] state unreadable ({e}); treating every bar as unevaluated")
    return {}


def _save_daily_trend_state(state: dict) -> None:
    try:
        DAILY_TREND_STATE_FILE.write_text(json.dumps(state, indent=1))
    except Exception as e:
        logger.warning(f"[DAILY-TREND] could not persist state: {e}")


def _daily_trend_notify(msg: str) -> None:
    if telegram_loop:
        try:
            asyncio.run_coroutine_threadsafe(telegram.send_notification(msg), telegram_loop)
        except Exception as e:
            logger.debug(f"[DAILY-TREND] notify failed: {e}")


def refresh_daily_trend_bars(boot: bool = False) -> None:
    """22:30 London, Mon-Fri: fetch IG DAY bars into the durable per-epic store.
    Friday's bar is final by then (Gold closes 22:00 London); Mon-Thu bars gain one
    more hour (23:00-24:00) that the NEXT refresh writes back over the snapshot.
    boot=True seeds a thin store once (~130 REST points) and otherwise does nothing,
    so a restart costs no allowance."""
    if not client:
        return
    now = datetime.now()
    for m, need in _daily_store_targets():
        try:
            have = daily_bars.load_daily_bars(m.epic)
            if boot and len(have) >= need:
                continue
            if not boot and now.weekday() >= 5:
                continue
            rate_limiter.wait_if_needed()
            daily_bars.refresh_daily_bars(client, m.epic, need)
        except Exception as e:
            logger.warning(f"[DAILY-STORE] {m.name}: bar refresh failed: {e}")


def retry_daily_trend_bars(morning: bool = False) -> None:
    """Re-fetch DAY bars ONLY for markets whose 22:30 refresh did not land (2026-12-07).

    The 22:30 fetch failed with IG's `error.price-history.io-error` 5 times in 140
    (Gold on 12-02, all four markets on 12-04) and nothing retried, so those bars
    were never evaluated — with a position open that is a skipped exit check.
    22:45 and 23:00 land before the 23:15 decision; 07:10 lands before the 07:15
    catch-up, which decides but never fetches.

    ALLOWANCE. Zero when the store is current. Otherwise REFRESH_POINTS (5) per
    stale market per run: at most 4 markets x 3 runs = 60 points on the worst day.
    A THIN store is skipped, never seeded from here — a seed is ~130 points and
    belongs to the boot path. A market holiday looks like a failure and spends
    that same bounded amount finding nothing."""
    if not client:
        return
    expected = daily_bars.retry_expected_date(datetime.now(), morning)
    if expected is None:
        return
    still_behind = []
    for m, need in _daily_store_targets():
        try:
            have = daily_bars.load_daily_bars(m.epic)
            if not daily_bars.store_is_behind(have, expected):
                continue
            if len(have) < need:
                logger.info(f"[DAILY-STORE] {m.name}: store thin ({len(have)}/{need}) — retry skipped, boot seeds it")
                continue
            logger.info(f"[DAILY-STORE] {m.name}: no bar for {expected} in store — retrying the DAY fetch")
            rate_limiter.wait_if_needed()
            got = daily_bars.refresh_daily_bars(client, m.epic, need)
            if daily_bars.store_is_behind(got, expected):
                still_behind.append(m.name)
        except Exception as e:
            logger.warning(f"[DAILY-STORE] {m.name}: bar retry failed: {e}")
            still_behind.append(m.name)
    if still_behind and morning:
        # Last attempt. Say so once: these bars will not be evaluated.
        _daily_trend_notify(f"⚠️ Daily bars still missing for {expected} after retries: "
                            f"{', '.join(still_behind)}. That day's daily-trend check was skipped.")


def _daily_store_targets() -> list:
    """(market, bars needed) for every market whose once-a-day strategy reads the IG
    DAY-bar store: daily-trend needs its channel + ATR (~56), pullback needs its
    SMA200 (+10 headroom). A market on both strategies appears once, at the max."""
    need: dict = {}
    for m in _daily_trend_markets():
        need[m.epic] = (m, max(need.get(m.epic, (m, 0))[1], daily_trend.get_daily_trend_config(m.epic).min_bars))
    for m in _pullback_markets():
        # IG's US index DAY series carries a SUNDAY stub row (~1 in 6 rows): 230 rows held
        # only 192 weekday closes (verified 2026-09-09). Size the store in ROWS so the
        # SMA has sma_n WEEKDAY closes plus headroom.
        rows_needed = int(pullback.get_pullback_config(m.epic).sma_n * 7 / 5) + 15
        need[m.epic] = (m, max(need.get(m.epic, (m, 0))[1], rows_needed))
    return list(need.values())


def run_daily_trend() -> None:
    """23:15 London Sun-Thu (+07:15 catch-up): decide on the last stored bar and act.
    Idempotent per bar via DAILY_TREND_STATE_FILE — a bar is marked evaluated only
    when its action COMPLETED (HOLD/EXIT/ENTER done, or shadow logged), so a signal
    the market was closed for (Friday's bar on Friday night) is retried on Sunday.
    Never fetches: the store is refreshed by refresh_daily_trend_bars."""
    import pandas as pd
    if not client:
        return
    state = _load_daily_trend_state()
    for m in _daily_trend_markets():
        cfg = daily_trend.get_daily_trend_config(m.epic)
        mode = _daily_trend_mode(m)
        try:
            bars = daily_bars.load_daily_bars(m.epic)
            # A boot-time seed during the day stores TODAY's forming bar. Before 22:00
            # London that bar is hours from complete — judge the last COMPLETED one.
            now = datetime.now()
            if len(bars) and pd.Timestamp(bars["date"].iloc[-1]).date() == now.date() and now.hour < 22:
                bars = bars.iloc[:-1]
            if bars.empty:
                logger.info(f"[DAILY-TREND] {m.name}: no completed bars in store yet")
                continue
            last_bar = str(pd.Timestamp(bars["date"].iloc[-1]).date())
            if state.get(m.epic, {}).get("last_bar") == last_bar:
                continue    # this bar already acted on
            open_pos = _daily_trend_open_position(m.epic)
            shadow_rows = journal.get_open_daily_trend_shadow(m.epic) if (journal and mode == "shadow") else []
            in_position = open_pos is not None if mode == "live" else bool(shadow_rows)
            sig = daily_trend.evaluate(bars, cfg, in_position)
            logger.info(
                f"📅 Daily-trend [{m.name}] {mode} bar {last_bar}: {sig.action} — {sig.reason}"
                + (f" | ATR {sig.atr:.1f} stop {sig.stop_distance:.1f} | {cfg.n_entry}d hi {sig.entry_hi:.1f} "
                   f"{cfg.n_exit}d lo {sig.exit_lo:.1f}" if sig.action != "WAIT" else "")
            )
            if sig.action == "WAIT":
                continue
            done = True
            if mode == "live":
                if sig.action == "ENTER_LONG":
                    done = _execute_daily_trend_entry(m, cfg, sig)
                elif sig.action == "EXIT":
                    done = _close_daily_trend_position(open_pos, m, f"Daily-trend: {sig.reason}")
            else:  # shadow
                done = _daily_trend_shadow(m, cfg, sig, bars, shadow_rows)
            if done:
                state[m.epic] = {"last_bar": last_bar, "action": sig.action, "at": datetime.now().isoformat()}
                _save_daily_trend_state(state)
        except Exception as e:
            logger.error(f"[DAILY-TREND] {m.name}: run failed: {e}")


def _daily_trend_risk_gbp(size: float, stop_distance: float) -> float:
    """Spread-bet risk: size is £ per point, so £ at the stop = size x points."""
    return float(size) * float(stop_distance)


def _execute_daily_trend_entry(market_config, cfg, sig) -> bool:
    """Place the LIVE daily-trend long. Returns True when this bar needs no retry
    (order placed, or skipped for a reason that will not change before the next
    bar), False when the market was closed or the order failed (retry at the next
    run). Gates mirror _execute_breakout_entry: tradeable, IG min stop clamp,
    spread sanity, £ cap — the daily strategy's OWN cap, not max_risk_gbp."""
    epic = market_config.epic
    if _daily_trend_open_position(epic) is not None:
        return True
    info = client.get_market_info(epic)
    if not info or info.market_status != "TRADEABLE":
        logger.info(f"[DAILY-TREND] {market_config.name}: market_status="
                    f"{getattr(info, 'market_status', None)} — will retry")
        return False
    stop_distance = float(sig.stop_distance)
    if info.min_stop_distance > 0:
        stop_distance = max(stop_distance, info.min_stop_distance + 0.5)
    stop_distance = round(stop_distance, 1)
    spread = (info.offer or 0) - (info.bid or 0)
    if spread > 0 and stop_distance < spread * 1.5:
        logger.warning(f"[DAILY-TREND] {market_config.name}: stop {stop_distance} < 1.5x spread {spread:.1f} — skip")
        return True
    size = float(market_config.default_size)
    if info.min_deal_size and info.min_deal_size > size:
        size = float(info.min_deal_size)
    risk = _daily_trend_risk_gbp(size, stop_distance)
    # trading_config is function-local in initialize(); the RiskManager holds it.
    cap = float(getattr(risk_manager.config, "daily_trend_max_risk_gbp", 250.0))
    if risk > cap:
        msg = (f"📅 Daily-trend {market_config.name}: signal SKIPPED — size {size} x stop "
               f"{stop_distance} = £{risk:.0f} > cap £{cap:.0f} (DAILY_TREND_MAX_RISK_GBP)")
        logger.warning(msg)
        try:
            journal.log_rejected_signal(epic=epic, market_name=market_config.name, direction="BUY",
                                        confidence=1.0, adx=0.0, rsi=0.0,
                                        reject_reason=f"Daily-trend-sizing: £{risk:.0f} > £{cap:.0f}")
        except Exception:
            pass
        _daily_trend_notify(msg)
        return True
    logger.info(f"🟢📅 Daily-trend OPEN BUY {market_config.name}: size={size} stop={stop_distance} — {sig.reason}")
    result = client.open_position(
        epic=epic, direction="BUY", size=size, stop_distance=stop_distance, limit_distance=None,
        expiry=(info.expiry if getattr(info, "expiry", "") else market_config.expiry),
    )
    if not result:
        err = client.last_error or "unknown"
        logger.warning(f"[DAILY-TREND] {market_config.name}: open failed ({err}) — will retry")
        _daily_trend_notify(f"⚠️ Daily-trend open FAILED on {market_config.name}: {err}")
        return False
    deal_id = result.get("dealId", "")
    if not deal_id:
        return False
    daily_trend_deals.add(deal_id)
    _save_daily_trend_deals()
    known_positions[deal_id] = Position(
        deal_id=deal_id, epic=epic, direction="BUY", size=size,
        open_level=result.get("level", sig.close), stop_level=result.get("stopLevel"),
        limit_level=None, profit_loss=0.0, created_date=datetime.now().isoformat(),
    )
    journal.log_entry(
        deal_id=deal_id, epic=epic, market_name=market_config.name, direction="BUY", size=size,
        entry_price=result.get("level", sig.close), stop_distance=stop_distance, limit_distance=0.0,
        confidence=1.0, reason=f"Daily-trend: {sig.reason}", strategy="daily-trend",
        atr=float(sig.atr), htf_trend=htf_trends.get(epic, "NEUTRAL"),
    )
    if telegram_loop:
        asyncio.run_coroutine_threadsafe(
            telegram.notify_trade_opened(f"{market_config.name} (daily-trend)", "BUY", size,
                                         float(result.get("level", sig.close)), stop_distance, 0.0),
            telegram_loop)
    return True


def _close_daily_trend_position(position, market_config, reason: str) -> bool:
    """Market-close a daily-trend long on a channel exit. Same bookkeeping as the
    momentum close path (known_positions, tags, daily P&L lockstep, journal exit,
    Telegram). Returns False if the close was refused (retry next run)."""
    if position is None:
        return True
    result = client.close_position(position.deal_id, position.direction, position.size)
    if not result:
        logger.warning(f"[DAILY-TREND] {market_config.name}: close failed ({client.last_error}) — will retry")
        return False
    known_positions.pop(position.deal_id, None)
    breakeven_applied.discard(position.deal_id)
    trailing_stop_levels.pop(position.deal_id, None)
    momentum_hold.pop(position.deal_id, None)
    daily_trend_deals.discard(position.deal_id)
    _save_daily_trend_deals()
    last_close_time[position.epic] = datetime.now()
    confirmed_profit = result.get("profit")
    exit_price = float(result.get("level") or 0.0)
    if confirmed_profit is not None:
        pnl, journal_status = float(confirmed_profit), "CLOSED"
    else:
        pnl, journal_status = position.profit_loss, "PROVISIONAL"
    risk_manager.update_daily_pnl(pnl)   # telegram.daily_pnl moves in notify_trade_closed
    journal.log_exit(position.deal_id, pnl, reason, exit_price=exit_price, adx_at_exit=0.0,
                     status=journal_status)
    logger.info(f"📅 Daily-trend CLOSED {market_config.name} @ {exit_price:.1f} P&L £{pnl:.2f} — {reason}")
    if telegram_loop:
        asyncio.run_coroutine_threadsafe(
            telegram.notify_trade_closed(f"{market_config.name} (daily-trend)", position.direction, pnl, reason),
            telegram_loop)
    return True


def _daily_trend_shadow(market_config, cfg, sig, bars, open_rows) -> bool:
    """SHADOW: resolve any open episode against the stored bars, then log a new
    episode on ENTER_LONG at the current mid (what a market order would get)."""
    import pandas as pd
    if not journal:
        return True
    epic = market_config.epic
    for r in open_rows:
        res = daily_trend.resolve_open_episode(bars, cfg, r["benched_at"], float(r["entry_price"]),
                                               float(r["stop_distance"]))
        if res:
            r_mult = (res["exit"] - float(r["entry_price"])) / float(r["stop_distance"])
            journal.resolve_daily_trend_shadow(r["id"], "WIN" if r_mult > 0 else "LOSS", res["reason"],
                                               res["bars"], r_mult, res["exit"])
            logger.info(f"📅 Daily-trend shadow [{market_config.name}] #{r['id']} resolved {res['reason']} "
                        f"{r_mult:+.2f}R @ {res['exit']:.1f}")
            _daily_trend_notify(f"📅 Daily-trend (shadow) {market_config.name}: episode #{r['id']} "
                                f"closed {res['reason']} {r_mult:+.2f}R")
    if sig.action == "ENTER_LONG" and not open_rows:
        ms = stream_service.markets.get(epic) if stream_service else None
        mid = ms.mid_price if (ms and ms.mid_price) else float(sig.close)
        spread = ((ms.offer or 0) - (ms.bid or 0)) if ms else 0.0
        journal.log_daily_trend_shadow(epic, market_config.name, float(mid), float(sig.stop_distance),
                                       pd.Timestamp(sig.bar_date).isoformat(), spread)
        _daily_trend_notify(f"📅 Daily-trend (shadow) {market_config.name}: would BUY @ {mid:.1f}, "
                            f"stop {sig.stop_distance:.1f} — {sig.reason}")
    return True


# =============================================================================
# NY-OPEN 5-MIN OPENING-RANGE BREAKOUT — SHADOW ONLY (2026-10-02) — src/orb.py
# =============================================================================
# Tick-driven from on_price_update. Records what the ORB WOULD do in benched_outcomes
# (bench_type orb-shadow / orb-shadow-plain). There is deliberately no order path here
# and no "live" mode (orb.VALID_ORB_MODES): see src/orb.py.

_orb_lock = threading.Lock()
_orb_days: dict = {}        # epic -> orb.OrbDay
_orb_aggs: dict = {}        # epic -> orb.MinuteAggregator
_orb_trades: dict = {}      # epic -> {variant: orb.ShadowTrade}
_orb_restored: set = set()  # epics whose persisted state has been reconciled this process
_orb_last_error: dict = {}  # epic -> monotonic time of the last logged failure (throttle)


def _orb_mode(market_config) -> str:
    """/orb override (telegram.orb_modes) > MarketConfig.orb > off.
    Keep in sync with telegram_bot._effective_orb_mode (pinned by a test)."""
    override = getattr(telegram, "orb_modes", {}).get(market_config.epic)
    if override in orb.VALID_ORB_MODES:
        return override
    cfg = getattr(market_config, "orb", None)
    return cfg if cfg in orb.VALID_ORB_MODES else "off"


def _orb_load_state() -> dict:
    try:
        if ORB_STATE_FILE.exists():
            return json.loads(ORB_STATE_FILE.read_text())
    except Exception as e:
        logger.warning(f"[ORB] state unreadable ({e}); starting clean")
    return {}


def _orb_save_state() -> None:
    """Whole-file rewrite of every ORB epic. Called with _orb_lock held, on state
    changes and once per closed minute — never per tick."""
    try:
        out = {}
        for epic, day in _orb_days.items():
            day.trades = {v: t.to_dict() for v, t in _orb_trades.get(epic, {}).items()}
            agg = _orb_aggs.get(epic)
            bars = [[b.start.isoformat(), b.open, b.high, b.low, b.close, b.ticks] for b in (agg.closed if agg else [])]
            out[epic] = {"day": day.to_dict(), "bars": bars}
        tmp = ORB_STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(ORB_STATE_FILE)
    except Exception as e:
        logger.warning(f"[ORB] could not persist state: {e}")


def _orb_close(epic: str, market_config, variant: str, t, ex: Optional[dict], status: str = None) -> None:
    """Resolve one shadow trade in the journal and drop it from memory."""
    held = 0
    try:
        held = int((datetime.now(timezone.utc) - datetime.fromisoformat(t.entry_ts)).total_seconds() // 60)
    except Exception:
        pass
    if ex is None:   # unknowable (state gap) — keep the row out of the R tally
        st, outcome, r, px = status or "EXPIRED", "gap", None, None
    else:
        st, outcome, r, px = ("WIN" if ex["r"] > 0 else "LOSS"), ex["reason"], ex["r"], ex["exit"]
    if journal and t.row_id is not None:
        journal.resolve_breakout_shadow(t.row_id, st, outcome, held, r, px)
    _orb_trades.get(epic, {}).pop(variant, None)
    day = _orb_days.get(epic)
    if day is not None:
        day.status[variant] = "done"
    tag = orb.VARIANTS[variant]
    if ex is None:
        logger.warning(f"[ORB] {market_config.name} {tag} #{t.row_id}: closed as {st} — outcome unknowable after a state gap")
    else:
        logger.info(f"[ORB] {market_config.name} {tag} #{t.row_id}: {ex['reason']} {ex['r']:+.2f}R @ {ex['exit']:.1f} ({held} min)")


def _orb_restore(epic: str, market_config, market: MarketStream, now: datetime) -> None:
    """Once per process: reload today's range/trend/bars and any open shadow trade,
    replay the 5-min stream candles since the last persisted tick (pessimistic: stop
    before target), and expire journal rows the state no longer knows about."""
    _orb_restored.add(epic)
    cfg = orb.ORB_CONFIGS[epic]
    saved = _orb_load_state().get(epic) or {}
    trades = {}
    if saved.get("day"):
        try:
            day = orb.OrbDay.from_dict(saved["day"])
            trades = {v: orb.ShadowTrade.from_dict(d) for v, d in (day.trades or {}).items()}
            if day.date == orb.ny_minute(now)[0]:
                _orb_days[epic] = day
            agg = _orb_aggs.setdefault(epic, orb.MinuteAggregator())
            agg.closed = [orb.Bar(datetime.fromisoformat(b[0]), b[1], b[2], b[3], b[4], int(b[5]))
                          for b in saved.get("bars", [])]
        except Exception as e:
            logger.warning(f"[ORB] {market_config.name}: saved state unusable ({e}); starting clean")
            trades = {}
    half = max((market.offer or 0) - (market.bid or 0), 0) / 2
    for v, t in trades.items():
        last = datetime.fromisoformat(t.last_ts or t.entry_ts)
        floor5 = last.replace(minute=last.minute - last.minute % 5, second=0, microsecond=0)
        ex = None
        for c in list(market.candles):
            start = c.timestamp.replace(tzinfo=orb.LONDON) if c.timestamp.tzinfo is None else c.timestamp
            if start < floor5 or start + timedelta(minutes=5) > now:
                continue
            _, m = orb.ny_minute(start)
            cutoff = m >= cfg.cutoff_min or orb.ny_minute(start)[0] != orb.ny_minute(datetime.fromisoformat(t.entry_ts))[0]
            ex = t.on_bar(c.open - half, c.high - half, c.low - half, c.open + half, c.high + half, c.low + half,
                          start, cutoff)
            if ex:
                break
        _orb_trades.setdefault(epic, {})[v] = t
        if ex:
            _orb_close(epic, market_config, v, t, ex)
        elif orb.ny_minute(datetime.fromisoformat(t.entry_ts))[0] != orb.ny_minute(now)[0]:
            _orb_close(epic, market_config, v, t, None)       # a past session we can no longer replay
        else:
            logger.info(f"[ORB] {market_config.name} {orb.VARIANTS[v]} #{t.row_id}: resumed after restart")
    known = {t.row_id for t in _orb_trades.get(epic, {}).values()}
    if journal:
        for row in journal.get_open_orb_shadow(epic):
            if row["id"] not in known:
                journal.resolve_breakout_shadow(row["id"], "EXPIRED", "state-lost", 0, None, None)
                logger.warning(f"[ORB] {market_config.name}: orphan shadow row #{row['id']} expired (no matching state)")
    _orb_save_state()


def _orb_on_tick(epic: str, market: MarketStream) -> None:
    cfg = orb.ORB_CONFIGS.get(epic)
    if cfg is None:
        return
    market_config = next((m for m in MARKETS if m.epic == epic), None)
    if market_config is None or _orb_mode(market_config) != "shadow":
        return
    bid, offer = market.bid, market.offer
    if not bid or not offer or offer < bid:
        return
    now = datetime.now(timezone.utc)
    try:
        with _orb_lock:
            _orb_step(epic, market_config, cfg, market, float(bid), float(offer), now)
    except Exception as e:
        t = time.monotonic()
        if t - _orb_last_error.get(epic, 0) > 300:
            _orb_last_error[epic] = t
            logger.warning(f"[ORB] {market_config.name}: tick handling failed: {e}", exc_info=True)


def _orb_step(epic, market_config, cfg, market, bid: float, offer: float, now: datetime) -> None:
    if epic not in _orb_restored:
        _orb_restore(epic, market_config, market, now)
    date, minute = orb.ny_minute(now)
    day = _orb_days.get(epic)
    if day is None or day.date != date:
        day = _orb_days[epic] = orb.new_day(date)
        _orb_save_state()
    agg = _orb_aggs.setdefault(epic, orb.MinuteAggregator())
    closed = agg.on_tick((bid + offer) / 2, now)
    dirty = False
    if closed is not None:
        dirty = True
        if orb.ny_minute(closed.start)[0] == date and not all(s == "skipped" for s in day.status.values()):
            range_end = datetime.fromisoformat(date).replace(tzinfo=orb.NY) + timedelta(minutes=cfg.first_entry_min)
            def trend_fn():
                return orb.swing_trend(*orb.m5_before(list(market.candles), range_end.astimezone(timezone.utc)))
            for variant, ev in day.on_bar(cfg, closed, agg.closed[:-1], trend_fn):
                side = {1: "BUY", -1: "SELL"}.get(day.trend or 0, "-")
                if ev == "signal":
                    logger.info(f"[ORB] {market_config.name} {orb.VARIANTS[variant]}: {side} break of "
                                f"{day.range_lo:.1f}-{day.range_hi:.1f} at {closed.close:.1f}")
                else:
                    reason = ev.split(":", 1)[1]
                    logger.info(f"[ORB] {market_config.name} {orb.VARIANTS[variant]}: no trade today ({reason})")
                    if journal:
                        journal.log_rejected_signal(epic, market_config.name, side, 0.0, 0.0, 0.0,
                                                    f"ORB-shadow[{variant}]: {reason}")
    if day.pending:
        for variant, t in day.open_pending(cfg, bid, offer, now):
            if journal:
                t.row_id = journal.log_orb_shadow(epic, market_config.name, "BUY" if t.side == 1 else "SELL",
                                                  t.entry, cfg.stop_pts, cfg.target_pts, t.entry_ts,
                                                  offer - bid, orb.VARIANTS[variant])
            _orb_trades.setdefault(epic, {})[variant] = t
            logger.info(f"[ORB] {market_config.name} {orb.VARIANTS[variant]} #{t.row_id}: would "
                        f"{'BUY' if t.side == 1 else 'SELL'} @ {t.entry:.1f}, stop {t.stop:.1f}, target {t.target:.1f}")
        dirty = True
    for variant, t in list(_orb_trades.get(epic, {}).items()):
        was_be = t.be_done
        ex = t.on_tick(bid, offer, now, cutoff=(minute >= cfg.cutoff_min or orb.ny_minute(
            datetime.fromisoformat(t.entry_ts))[0] != date))
        if ex:
            _orb_close(epic, market_config, variant, t, ex)
            dirty = True
        elif t.be_done and not was_be:
            dirty = True
    if dirty:
        _orb_save_state()


# =============================================================================
# PULLBACK-IN-UPTREND strategy (2026-09-09, sweep 2) — src/pullback.py + src/session_bars.py
# =============================================================================

def _pullback_mode(market_config) -> str:
    """/pullback override (telegram.pullback_modes) > MarketConfig.pullback > off.
    Keep in sync with telegram_bot._effective_pullback_mode (pinned by a test)."""
    override = getattr(telegram, "pullback_modes", {}).get(market_config.epic)
    if override in pullback.VALID_PULLBACK_MODES:
        return override
    cfg = getattr(market_config, "pullback", None)
    return cfg if cfg in pullback.VALID_PULLBACK_MODES else "off"


def _pullback_markets() -> list:
    return [m for m in MARKETS if pullback.has_pullback_config(m.epic) and _pullback_mode(m) != "off"]


def _pullback_open_position(epic: str):
    for deal_id, p in known_positions.items():
        if p.epic == epic and deal_id in pullback_deals:
            return p
    return None


def _load_pullback_state() -> dict:
    try:
        if PULLBACK_STATE_FILE.exists():
            return json.loads(PULLBACK_STATE_FILE.read_text())
    except Exception as e:
        logger.warning(f"[PULLBACK] state unreadable ({e}); treating every session as unevaluated")
    return {}


def _save_pullback_state(state: dict) -> None:
    try:
        PULLBACK_STATE_FILE.write_text(json.dumps(state, indent=1))
    except Exception as e:
        logger.warning(f"[PULLBACK] could not persist state: {e}")


def _pullback_frames(market_config):
    """Cash-session bars (archive + live stream deque) and the IG DAY closes the
    SMA200 is built on. The stream deque holds ~8h of 5m candles, so today's full
    session is present at 21:05 even before the 15-min archive job flushes it."""
    import pandas as pd
    ms = stream_service.markets.get(market_config.epic) if stream_service else None
    stream_df = None
    if ms is not None:
        try:
            stream_df = ms.to_dataframe()
        except Exception:
            stream_df = None
    sess = session_bars.build_session_bars(market_config.epic, stream_df)
    store = daily_bars.load_daily_bars(market_config.epic)
    sma_closes = pd.Series(store["close"].values, index=store["date"].values) if len(store) else None
    return sess, sma_closes, ms


def run_pullback() -> None:
    """21:05 London Mon-Fri (+21:35 retry): decide on TODAY's cash-session bar and
    act while IG's US index bets still trade (to 22:00 London). No session bar for
    today (NYSE holiday, outage) -> nothing to do. Idempotent per session date via
    PULLBACK_STATE_FILE, marked only when the action completed."""
    import pandas as pd
    if not client:
        return
    now = datetime.now()
    if now.weekday() >= 5:
        return
    state = _load_pullback_state()
    for m in _pullback_markets():
        cfg = pullback.get_pullback_config(m.epic)
        mode = _pullback_mode(m)
        try:
            sess, sma_closes, ms = _pullback_frames(m)
            if sess.empty or pd.Timestamp(sess["date"].iloc[-1]).date() != now.date():
                logger.info(f"[PULLBACK] {m.name}: no completed session bar for {now.date()} — skip")
                continue
            last_bar = str(now.date())
            st = state.get(m.epic, {})
            if st.get("last_bar") == last_bar:
                continue
            open_pos = _pullback_open_position(m.epic)
            shadow_rows = journal.get_open_pullback_shadow(m.epic) if (journal and mode == "shadow") else []
            in_position = (open_pos is not None) if mode == "live" else bool(shadow_rows)
            if mode == "live":
                entry_date = st.get("entry_bar") if in_position else None
            else:
                entry_date = shadow_rows[0]["benched_at"][:10] if shadow_rows else None
            bars_held = int((sess["date"] > pd.Timestamp(entry_date)).sum()) if (in_position and entry_date) else 0
            lc = last_close_time.get(m.epic)
            exited_today = (lc is not None and lc.date() == now.date())   # broker stop earlier today
            sig = pullback.evaluate(sess, cfg, in_position, bars_held, sma_closes, exited_today=exited_today)
            logger.info(
                f"📉 Pullback [{m.name}] {mode} session {last_bar}: {sig.action} — {sig.reason}"
                + (f" | ATR {sig.atr:.1f} R-unit {sig.risk_unit:.1f} stop {sig.stop_distance:.1f} | "
                   f"{cfg.n_in}d lo {sig.entry_lo:.1f} {cfg.n_out}d hi {sig.exit_hi:.1f} SMA {sig.sma:.1f}"
                   if sig.action != "WAIT" else "")
            )
            if sig.action == "WAIT":
                continue
            done = True
            if mode == "live":
                if sig.action == "ENTER_LONG":
                    done = _execute_pullback_entry(m, cfg, sig)
                elif sig.action == "EXIT":
                    done = _close_pullback_position(open_pos, m, f"Pullback: {sig.reason}")
            else:
                done = _pullback_shadow(m, cfg, sig, sess, shadow_rows, ms)
            if done:
                new_state = {"last_bar": last_bar, "action": sig.action, "at": now.isoformat()}
                if sig.action == "ENTER_LONG":
                    new_state["entry_bar"] = last_bar
                elif sig.action == "HOLD" and in_position and entry_date:
                    new_state["entry_bar"] = entry_date
                state[m.epic] = new_state
                _save_pullback_state(state)
        except Exception as e:
            logger.error(f"[PULLBACK] {m.name}: run failed: {e}")


def _execute_pullback_entry(market_config, cfg, sig) -> bool:
    """Place the LIVE pullback long, sized to the £ risk unit (2xATR20) with a 3xATR20
    broker stop. Same gate order as the breakout/daily-trend entries. Returns False
    (retry at 21:35) only when the market was closed or the order failed."""
    epic = market_config.epic
    if _pullback_open_position(epic) is not None:
        return True
    info = client.get_market_info(epic)
    if not info or info.market_status != "TRADEABLE":
        logger.info(f"[PULLBACK] {market_config.name}: market_status={getattr(info, 'market_status', None)} — will retry")
        return False
    stop_distance = float(sig.stop_distance)
    if info.min_stop_distance > 0:
        stop_distance = max(stop_distance, info.min_stop_distance + 0.5)
    stop_distance = round(stop_distance, 1)
    spread = (info.offer or 0) - (info.bid or 0)
    if spread > 0 and stop_distance < spread * 1.5:
        logger.warning(f"[PULLBACK] {market_config.name}: stop {stop_distance} < 1.5x spread {spread:.1f} — skip")
        return True
    risk_gbp = float(getattr(risk_manager.config, "pullback_risk_gbp", 100.0))
    size = round(risk_gbp / float(sig.risk_unit), 2)
    if info.min_deal_size and size < info.min_deal_size:
        size = float(info.min_deal_size)
    worst = size * stop_distance
    cap = float(getattr(risk_manager.config, "daily_trend_max_risk_gbp", 250.0))
    if worst > cap:
        msg = (f"📉 Pullback {market_config.name}: signal SKIPPED — size {size} x stop {stop_distance} = "
               f"£{worst:.0f} > cap £{cap:.0f}")
        logger.warning(msg)
        try:
            journal.log_rejected_signal(epic=epic, market_name=market_config.name, direction="BUY",
                                        confidence=1.0, adx=0.0, rsi=0.0,
                                        reject_reason=f"Pullback-sizing: £{worst:.0f} > £{cap:.0f}")
        except Exception:
            pass
        _daily_trend_notify(msg)
        return True
    logger.info(f"🟢📉 Pullback OPEN BUY {market_config.name}: size={size} (£{risk_gbp:.0f} per 2xATR) "
                f"stop={stop_distance} — {sig.reason}")
    result = client.open_position(
        epic=epic, direction="BUY", size=size, stop_distance=stop_distance, limit_distance=None,
        expiry=(info.expiry if getattr(info, "expiry", "") else market_config.expiry),
    )
    if not result:
        err = client.last_error or "unknown"
        logger.warning(f"[PULLBACK] {market_config.name}: open failed ({err}) — will retry")
        _daily_trend_notify(f"⚠️ Pullback open FAILED on {market_config.name}: {err}")
        return False
    deal_id = result.get("dealId", "")
    if not deal_id:
        return False
    pullback_deals.add(deal_id)
    _save_pullback_deals()
    known_positions[deal_id] = Position(
        deal_id=deal_id, epic=epic, direction="BUY", size=size,
        open_level=result.get("level", sig.close), stop_level=result.get("stopLevel"),
        limit_level=None, profit_loss=0.0, created_date=datetime.now().isoformat(),
    )
    journal.log_entry(
        deal_id=deal_id, epic=epic, market_name=market_config.name, direction="BUY", size=size,
        entry_price=result.get("level", sig.close), stop_distance=stop_distance, limit_distance=0.0,
        confidence=1.0, reason=f"Pullback: {sig.reason}", strategy="pullback",
        atr=float(sig.atr), htf_trend=htf_trends.get(epic, "NEUTRAL"),
    )
    if telegram_loop:
        asyncio.run_coroutine_threadsafe(
            telegram.notify_trade_opened(f"{market_config.name} (pullback)", "BUY", size,
                                         float(result.get("level", sig.close)), stop_distance, 0.0),
            telegram_loop)
    return True


def _close_pullback_position(position, market_config, reason: str) -> bool:
    """Market-close a pullback long on a channel/time exit; momentum-path bookkeeping."""
    if position is None:
        return True
    result = client.close_position(position.deal_id, position.direction, position.size)
    if not result:
        logger.warning(f"[PULLBACK] {market_config.name}: close failed ({client.last_error}) — will retry")
        return False
    known_positions.pop(position.deal_id, None)
    breakeven_applied.discard(position.deal_id)
    trailing_stop_levels.pop(position.deal_id, None)
    momentum_hold.pop(position.deal_id, None)
    pullback_deals.discard(position.deal_id)
    _save_pullback_deals()
    last_close_time[position.epic] = datetime.now()
    confirmed_profit = result.get("profit")
    exit_price = float(result.get("level") or 0.0)
    if confirmed_profit is not None:
        pnl, journal_status = float(confirmed_profit), "CLOSED"
    else:
        pnl, journal_status = position.profit_loss, "PROVISIONAL"
    risk_manager.update_daily_pnl(pnl)   # telegram.daily_pnl moves in notify_trade_closed
    journal.log_exit(position.deal_id, pnl, reason, exit_price=exit_price, adx_at_exit=0.0,
                     status=journal_status)
    logger.info(f"📉 Pullback CLOSED {market_config.name} @ {exit_price:.1f} P&L £{pnl:.2f} — {reason}")
    if telegram_loop:
        asyncio.run_coroutine_threadsafe(
            telegram.notify_trade_closed(f"{market_config.name} (pullback)", position.direction, pnl, reason),
            telegram_loop)
    return True


def _pullback_shadow(market_config, cfg, sig, sess, open_rows, ms) -> bool:
    """SHADOW: resolve open episodes on the session bars, then log a new one on ENTER_LONG."""
    import pandas as pd
    if not journal:
        return True
    epic = market_config.epic
    for r in open_rows:
        res = pullback.resolve_open_episode(sess, cfg, r["benched_at"][:10], float(r["entry_price"]),
                                            float(r["stop_distance"]))
        if res:
            r_mult = (res["exit"] - float(r["entry_price"])) / float(r["stop_distance"])
            journal.resolve_pullback_shadow(r["id"], "WIN" if r_mult > 0 else "LOSS", res["reason"],
                                            res["bars"], r_mult, res["exit"])
            logger.info(f"📉 Pullback shadow [{market_config.name}] #{r['id']} resolved {res['reason']} {r_mult:+.2f}R @ {res['exit']:.1f}")
            _daily_trend_notify(f"📉 Pullback (shadow) {market_config.name}: episode #{r['id']} closed {res['reason']} {r_mult:+.2f}R")
    if sig.action == "ENTER_LONG" and not open_rows:
        mid = ms.mid_price if (ms and ms.mid_price) else float(sig.close)
        spread = ((ms.offer or 0) - (ms.bid or 0)) if ms else 0.0
        journal.log_pullback_shadow(epic, market_config.name, float(mid), float(sig.stop_distance),
                                    pd.Timestamp(sig.bar_date).isoformat(), spread)
        _daily_trend_notify(f"📉 Pullback (shadow) {market_config.name}: would BUY @ {mid:.1f}, stop {sig.stop_distance:.1f} — {sig.reason}")
    return True


def analyze_market_from_stream(epic: str, market: MarketStream) -> None:
    """Analyze a market using streaming data."""
    try:
        market_config = next((m for m in MARKETS if m.epic == epic), None)
        if not market_config:
            return

        # Per-market strategy mode (/mode toggle, 2026-07-24). Governs forex pairs
        # too since 2026-09-09, when the separate global /forex toggle — with its own
        # vocabulary, in which "shadow" meant BREAKOUT observed — was folded in:
        #   off             → stream/archive only, no analysis.
        #   breakout        → Donchian breakout LIVE (needs a BREAKOUT_CONFIGS entry).
        #   breakout-shadow → the same breakout pipeline, observe-only (log + journal).
        #   momentum/shadow → fall through to the momentum pipeline, with "shadow"
        #                     honoured at the shadow-only branch further down.
        # Markets stay subscribed regardless so candles keep archiving.
        mkt_mode = _market_mode(market_config)
        if mkt_mode == "off":
            return
        if mkt_mode in ("breakout", "breakout-shadow"):
            if breakout.has_breakout_config(epic):
                analyze_forex_breakout(
                    epic, market, market_config,
                    "breakout" if mkt_mode == "breakout" else "shadow",
                )
            else:
                logger.debug(f"{market.name}: mode {mkt_mode} but no breakout config")
            return
        # momentum / shadow: the always-on observer ALSO logs 1h Donchian
        # breakout signals for this market (shadow-only, hourly-capped) so
        # every EPIC accumulates breakout evidence without touching trading.
        _observe_breakout_shadow(epic, market, market_config)

        # Skip if market not tradeable
        if market.market_state != "TRADEABLE":
            logger.debug(f"{market.name} not tradeable: {market.market_state}")
            return

        # Get candle DataFrame
        df = market.to_dataframe()
        if df is None or len(df) < 50:
            logger.debug(f"Insufficient candles for {market.name}: {len(df) if df is not None else 0}")
            return

        # Calculate current price from stream
        current_price = market.mid_price

        # Get higher timeframe trend for this market
        htf_trend = htf_trends.get(epic, "NEUTRAL")

        # Analyze with multi-timeframe context
        trade_signal = strategy.analyze(df, market_config, current_price, htf_trend)

        # Resolve any prior screener-benched snapshots for this market against the
        # candles that have since arrived (E1 instrumentation; no-op when none open).
        _resolve_benched(market_config, df)

        # Screener gate (instrumented). The strategy is now evaluated for ALL
        # markets — including screener-inactive ones — so we can measure what
        # the top-N cap is actually vetoing. Trading behaviour is unchanged:
        # inactive markets still never open a position (the return below).
        # Common case (inactive + HOLD) stays on the old quiet fast path.
        screener_inactive = bool(screener and not screener.is_active(epic))
        if screener_inactive and trade_signal.signal == Signal.HOLD:
            return

        logger.info(
            f"[STREAM] {market.name}: {trade_signal.signal.value} "
            f"(confidence: {trade_signal.confidence:.0%}) - {trade_signal.reason}"
        )

        # MTF pullback-entry resolution (StrategyConfig.pullback_entry_*). Runs
        # BEFORE the HOLD return so a pending order resolves on price action even
        # when the current candle produces no fresh signal (it's a resting limit,
        # not a re-evaluation). Gold opts in; every other profile has frac=0 and
        # skips this whole block. See scripts/backtest_gold_pullback.py.
        strategy_cfg = get_strategy_for_market(market_config)
        pb_frac = getattr(strategy_cfg, "pullback_entry_atr_frac", 0.0)
        pb_window = getattr(strategy_cfg, "pullback_entry_window", 0)
        pullback_enabled = pb_frac > 0 and pb_window > 0
        pullback_resolved = False
        if pullback_enabled and epic in pending_pullback:
            pend = pending_pullback[epic]
            if datetime.now() > pend["deadline"]:
                logger.info(
                    f"🔬 Pullback [{market.name}]: no {pb_frac}xATR retrace within "
                    f"{pb_window} candles — signal dropped (runaway avoided)"
                )
                _log_suppressed_signal(
                    market_config, df, pend["signal"],
                    f"Pullback-entry-expired ({pb_frac}xATR/{pb_window}c)",
                )
                del pending_pullback[epic]
                # fall through — a fresh signal this candle may re-arm below
            else:
                pend_dir = pend["signal"].signal.value
                reached = (current_price >= pend["target"]) if pend_dir == "SELL" \
                    else (current_price <= pend["target"])
                if reached:
                    logger.info(
                        f"✅ Pullback [{market.name}]: {pend_dir} retrace reached "
                        f"(price {current_price:.1f} vs target {pend['target']:.1f}) — "
                        f"releasing to entry gates"
                    )
                    trade_signal = pend["signal"]
                    del pending_pullback[epic]
                    pullback_resolved = True
                else:
                    logger.debug(
                        f"Pullback [{market.name}]: waiting, {current_price:.1f} "
                        f"not yet at {pend['target']:.1f}"
                    )
                    return

        if trade_signal.signal == Signal.HOLD:
            return

        # Hard direction restriction (MarketConfig.allowed_direction). For
        # markets with a one-sided edge (e.g. US 10-Year T-Note long-only,
        # 2026-06-11 cull review) — block the disallowed side outright.
        if (market_config.allowed_direction
                and trade_signal.signal.value != market_config.allowed_direction):
            logger.info(
                f"{market.name}: {trade_signal.signal.value} blocked — "
                f"market is {market_config.allowed_direction}-only"
            )
            _log_suppressed_signal(
                market_config, df, trade_signal,
                f"Direction-restricted ({market_config.allowed_direction}-only)",
            )
            return

        # MTF pullback-entry ARM. A fresh, valid signal does NOT enter immediately
        # when pullback is enabled — it arms a pending order and waits for price to
        # retrace frac×ATR toward the EMA (resolved at the top of a later call). If
        # ATR is unavailable we fall through to immediate entry (safe default).
        if pullback_enabled and not pullback_resolved:
            atr_val = getattr(trade_signal, "atr", 0.0) or 0.0
            if atr_val > 0:
                offset = pb_frac * atr_val
                if trade_signal.signal.value == "SELL":
                    target = current_price + offset   # wait for a bounce UP to short into
                else:
                    target = current_price - offset   # wait for a dip DOWN to buy
                pending_pullback[epic] = {
                    "signal": trade_signal,
                    "target": target,
                    "deadline": datetime.now() + timedelta(
                        minutes=pb_window * market_config.candle_interval
                    ),
                }
                logger.info(
                    f"🔬 Pullback [{market.name}]: {trade_signal.signal.value} armed @ "
                    f"{trade_signal.confidence:.0%} — wait ≤{pb_window} candles for price "
                    f"to reach {target:.1f} ({pb_frac}xATR={offset:.1f} from {current_price:.1f})"
                )
                return

        # Leg-size (exhaustion) filter — OBSERVATIONAL (log + journal only) for
        # markets that opt in via MarketConfig.leg_filter_lookback (currently
        # NASDAQ 100). Records entries an enforced filter WOULD block so we can
        # measure their realised P&L before turning enforcement on. The trade
        # still proceeds; query journal rejected_signals LIKE 'Leg-filter%'.
        if trade_signal.leg_would_block:
            logger.info(
                f"🔬 Leg filter [{market.name}]: {trade_signal.signal.value} @ "
                f"{trade_signal.confidence:.0%} would be BLOCKED "
                f"(legATR={trade_signal.leg_atr:.1f} > {market_config.leg_filter_threshold}, "
                f"lookback={market_config.leg_filter_lookback}) — observational, trade proceeds"
            )
            _log_suppressed_signal(
                market_config, df, trade_signal,
                f"Leg-filter-would-block (legATR={trade_signal.leg_atr:.1f})",
            )

        # ADX-ceiling (exhaustion) filter — OBSERVATIONAL (log + journal only)
        # for markets that opt in via MarketConfig.adx_ceiling (currently
        # NASDAQ 100, ceiling 55). Records entries an enforced filter WOULD block
        # so we can measure their realised P&L before turning enforcement on. The
        # trade still proceeds; query journal rejected_signals LIKE 'ADX-ceiling%'.
        if trade_signal.adx_ceiling_would_block:
            logger.info(
                f"🔬 ADX ceiling [{market.name}]: {trade_signal.signal.value} @ "
                f"{trade_signal.confidence:.0%} would be BLOCKED "
                f"(ADX={trade_signal.adx:.1f} > {market_config.adx_ceiling}) "
                f"— observational, trade proceeds"
            )
            _log_suppressed_signal(
                market_config, df, trade_signal,
                f"ADX-ceiling-would-block (ADX={trade_signal.adx:.1f})",
            )

        if screener_inactive:
            # Actionable signal on a market the screener benched. Log + journal
            # it (log-only, no trade) so the veto cost is measurable. sc.reason
            # distinguishes "Below top 8" (cap veto) from "Score too low (N)".
            sc = screener.get_score(epic)
            detail = f"score {sc.score}, {sc.reason}" if sc else "no score"
            logger.info(
                f"📋 Screener veto: {market.name} {trade_signal.signal.value} "
                f"@ {trade_signal.confidence:.0%} would have traded but inactive ({detail})"
            )
            _log_suppressed_signal(
                market_config, df, trade_signal, f"Screener-inactive ({detail})"
            )
            # Snapshot for counterfactual outcome-tracking (E1 review instrumentation):
            # would this benched signal have hit its limit or its stop? entry/stop/limit
            # are exactly what the entry would have used. Dedup one row per (epic,
            # direction) per 30-min window (a setup benched every candle = one
            # opportunity). benched_at uses the candle clock so the resolver is tz-safe.
            try:
                if journal and not df.empty and "date" in df.columns:
                    cand_ts = df.iloc[-1]["date"]
                    since = (cand_ts - timedelta(minutes=30)).isoformat()
                    sig_dir = trade_signal.signal.value
                    if not journal.has_open_benched(epic, sig_dir, since):
                        bench_type = "cap" if (sc and "Below top" in sc.reason) else "quality"
                        journal.log_benched(
                            epic, market.name, sig_dir,
                            float(trade_signal.entry_price),
                            float(trade_signal.stop_distance),
                            float(trade_signal.limit_distance),
                            int(sc.score) if sc else 0, bench_type,
                            cand_ts.isoformat(),
                        )
            except Exception as e:
                logger.debug(f"Benched snapshot failed for {epic}: {e}")
            return

        # Market regime filter: only applied to indices (S&P, NASDAQ)
        # Commodities and forex have independent drivers and don't correlate with S&P
        if market_config.strategy == "indices":
            if market_regime == "NEUTRAL":
                logger.info(f"Market regime NEUTRAL (S&P sideways) - no trades allowed")
                _log_suppressed_signal(market_config, df, trade_signal, "Regime NEUTRAL (S&P sideways)")
                return
            elif market_regime == "BULLISH" and trade_signal.signal == Signal.SELL:
                logger.info(f"Market regime BULLISH - blocking SELL on {market.name}")
                _log_suppressed_signal(market_config, df, trade_signal, "Regime BULLISH blocks SELL")
                return
            elif market_regime == "BEARISH" and trade_signal.signal == Signal.BUY:
                logger.info(f"Market regime BEARISH - blocking BUY on {market.name}")
                _log_suppressed_signal(market_config, df, trade_signal, "Regime BEARISH blocks BUY")
                return

        # Per-market regime filter: check if regime allows trading
        per_market_regime = market_regimes.get(epic)
        if per_market_regime:
            if not per_market_regime.is_tradeable:
                logger.info(
                    f"{market.name}: Regime {per_market_regime.code} not tradeable - skipping"
                )
                _log_suppressed_signal(
                    market_config, df, trade_signal,
                    f"Regime {per_market_regime.code} not tradeable",
                )
                return

            # Note: Removed regime-based trend-follow blocking.
            # The per-market strategy profiles already have ADX thresholds built into
            # signal generation (ADX 20 for indices, ADX 25 for others).
            # The regime system was using hourly data with insufficient points,
            # causing ADX=NaN and false RANGING classification that blocked valid signals.

        # Get balance and positions (REST API calls)
        balance = client.get_balance()
        if not balance:
            return

        # Use both API positions AND local known_positions to catch duplicates
        # This fixes race condition where API doesn't return newly opened positions immediately
        api_positions = client.get_positions()
        local_positions = list(known_positions.values())

        # Merge: use API positions but add any local positions not in API response
        api_deal_ids = {p.deal_id for p in api_positions}
        positions = api_positions + [p for p in local_positions if p.deal_id not in api_deal_ids]

        trading_config = load_trading_config()

        # Validate trade
        is_valid, reason = risk_manager.validate_trade(
            positions,
            epic,
            trade_signal.signal.value,
            balance,
        )

        if not is_valid:
            logger.info(f"Trade not validated: {reason}")
            journal.log_rejected_signal(
                epic, market_config.name, trade_signal.signal.value,
                trade_signal.confidence, trade_signal.adx,
                trade_signal.rsi, reason,
            )
            return

        # Check confidence (market-specific threshold, regime-adjusted)
        min_confidence = market_config.min_confidence
        if per_market_regime:
            regime_params = get_regime_params(per_market_regime)
            # Use the higher of market config or regime requirement
            min_confidence = max(min_confidence, regime_params.min_confidence)

        if trade_signal.confidence < min_confidence:
            logger.info(
                f"Confidence too low for {market_config.name}: {trade_signal.confidence:.0%} < {min_confidence:.0%}"
            )
            journal.log_rejected_signal(
                epic, market_config.name, trade_signal.signal.value,
                trade_signal.confidence, trade_signal.adx,
                trade_signal.rsi, f"Confidence {trade_signal.confidence:.0%} < {min_confidence:.0%}",
            )
            return

        # Time-of-day filter: only trade during active sessions
        # Per-market hours: indices 04-20 UTC, forex/commodities 23-21 UTC (nearly 24h)
        current_hour = utc_hour()
        t_start = market_config.trading_start
        t_end = market_config.trading_end
        if t_start < t_end:
            # Normal range (e.g. 04-20)
            outside_hours = current_hour < t_start or current_hour >= t_end
        else:
            # Wrap-around range (e.g. 23-21 means trade from 23:00 to 20:59)
            outside_hours = t_end <= current_hour < t_start
        if outside_hours:
            logger.info(
                f"Outside trading hours for {market_config.name}: "
                f"{current_hour:02d}:00 UTC (active: {t_start:02d}:00-{t_end:02d}:00)"
            )
            _log_suppressed_signal(
                market_config, df, trade_signal,
                f"Outside hours ({current_hour:02d} UTC, active {t_start:02d}-{t_end:02d})",
            )
            return

        # Post-restart cooldown: let indicators stabilise with fresh streaming data
        mins_since_start = (datetime.now() - bot_start_time).total_seconds() / 60
        if mins_since_start < STARTUP_COOLDOWN_MINUTES:
            logger.info(
                f"Startup cooldown for {market_config.name}: "
                f"{mins_since_start:.0f}/{STARTUP_COOLDOWN_MINUTES} mins elapsed"
            )
            _log_suppressed_signal(
                market_config, df, trade_signal,
                f"Startup cooldown ({mins_since_start:.0f}/{STARTUP_COOLDOWN_MINUTES}m)",
            )
            return

        # Check loss cooldown - 1 hour after a losing trade
        if epic in loss_cooldown_until:
            if datetime.now() < loss_cooldown_until[epic]:
                remaining = (loss_cooldown_until[epic] - datetime.now()).total_seconds() / 60
                logger.info(
                    f"Loss cooldown active for {market_config.name}: "
                    f"{remaining:.0f} mins remaining"
                )
                _log_suppressed_signal(
                    market_config, df, trade_signal,
                    f"Loss cooldown ({remaining:.0f}m left)",
                )
                return
            else:
                # Cooldown expired, remove it
                del loss_cooldown_until[epic]

        # Check general cooldown - don't re-enter same market too quickly after closing
        # Increased from 3 to 6 candles to prevent chasing exhausted moves. A market
        # may override the candle count via reentry_cooldown_candles (Wall St trials
        # 12 = 60min on 5m; backtest_reentry_cooldown_epics.py 2026-06-25).
        cooldown_candles = market_config.reentry_cooldown_candles or REENTRY_COOLDOWN_CANDLES
        cooldown_mins = market_config.candle_interval * cooldown_candles

        # Apply regime cooldown multiplier (longer cooldowns in uncertain regimes)
        if per_market_regime:
            regime_params = get_regime_params(per_market_regime)
            cooldown_mins = cooldown_mins * regime_params.cooldown_multiplier

        if epic in last_close_time:
            elapsed = (datetime.now() - last_close_time[epic]).total_seconds() / 60
            if elapsed < cooldown_mins:
                logger.info(
                    f"Cooldown active for {market_config.name}: "
                    f"{elapsed:.0f}/{cooldown_mins:.0f} mins elapsed"
                )
                _log_suppressed_signal(
                    market_config, df, trade_signal,
                    f"Re-entry cooldown ({elapsed:.0f}/{cooldown_mins:.0f}m)",
                )
                return

        # Economic calendar — log-only unless CALENDAR_ENFORCE (see its definition).
        if _calendar_blocks_momentum(epic, market_config, df, trade_signal):
            return

        # Shadow-mode markets (2026-07-24 review; mode source = _market_mode, i.e.
        # /mode override > default_mode > shadow_only flag): the signal has now
        # cleared every gate a live trade clears — regime, risk validation,
        # regime-adjusted confidence, hours, cooldowns, calendar — so this is
        # exactly the order live would have placed. Journal it and snapshot into
        # benched_outcomes (bench_type='shadow'); the E1 resolver replays it to
        # WIN/LOSS off subsequent candles. No order, no Telegram. Demoted: FTSE
        # 100, AI Index. E2 thesis test: US Russell 2000. Sits before the
        # order-mechanics blocks (IG stop clamp, sizing, spread/cluster checks)
        # — those model execution, not signal quality.
        if mkt_mode == "shadow":
            logger.info(
                f"👻 Shadow [{market.name}]: {trade_signal.signal.value} @ "
                f"{trade_signal.confidence:.0%} passed all gates — logged, no order"
            )
            _log_suppressed_signal(
                market_config, df, trade_signal,
                f"Shadow-only ({trade_signal.confidence:.0%}, ADX {trade_signal.adx:.0f})",
            )
            try:
                if journal and not df.empty and "date" in df.columns:
                    cand_ts = df.iloc[-1]["date"]
                    since = (cand_ts - timedelta(minutes=30)).isoformat()
                    sig_dir = trade_signal.signal.value
                    if not journal.has_open_benched(epic, sig_dir, since):
                        journal.log_benched(
                            epic, market.name, sig_dir,
                            float(trade_signal.entry_price),
                            float(trade_signal.stop_distance),
                            float(trade_signal.limit_distance),
                            0, "shadow",
                            cand_ts.isoformat(),
                        )
            except Exception as e:
                logger.debug(f"Shadow snapshot failed for {epic}: {e}")
            return

        # Clamp stop/limit to IG's live minNormalStopOrLimitDistance.
        # Why: config.py min_stop_distance is the strategy floor, but IG's actual
        # minimum varies by account tier / region / CFD-vs-spreadbet. If our value
        # is below IG's, the order is rejected with ATTACHED_ORDER_LEVEL_ERROR.
        live_market_info = client.get_market_info(epic)
        if live_market_info:
            if live_market_info.market_status != "TRADEABLE":
                logger.info(
                    f"[{market.name}] SKIP open: market_status={live_market_info.market_status} "
                    f"(signal={trade_signal.signal.value}, confidence={trade_signal.confidence:.0%})"
                )
                _log_suppressed_signal(
                    market_config, df, trade_signal,
                    f"market_status={live_market_info.market_status}",
                )
                return
            if live_market_info.min_stop_distance > 0:
                ig_min = live_market_info.min_stop_distance + 0.5  # 0.5pt buffer
                if trade_signal.stop_distance < ig_min:
                    # The limit is NOT rescaled with the stop, so widening the stop
                    # here shrinks realised R:R below the configured reward_risk.
                    # Deliberate, not an oversight: rescaling would push the target
                    # further out on live orders, changing which trades win, and
                    # target placement is the family this book has refuted over and
                    # over (Gold profit-protection: every variant lost). Measured
                    # exposure is one trade in the bot's history that actually
                    # exited at a clamp-degraded target (NASDAQ 2026-04-30, +£8.28);
                    # 9 of 290 TP trades reached a degraded target at all and 8 of
                    # those were Gold running the R:R 2.0 of its own era, not this.
                    # Revisit only with a backtest, never on the arithmetic alone.
                    degraded = (trade_signal.limit_distance / ig_min) if ig_min else 0
                    logger.info(
                        f"[{market.name}] Raising stop {trade_signal.stop_distance:.2f} "
                        f"-> {ig_min:.2f} (IG min {live_market_info.min_stop_distance:.2f}); "
                        f"limit held at {trade_signal.limit_distance:.2f} "
                        f"=> realised R:R {degraded:.2f}"
                    )
                    trade_signal.stop_distance = ig_min
                if trade_signal.limit_distance < ig_min:
                    trade_signal.limit_distance = ig_min

        # Calculate position size (regime-adjusted)
        position_size = risk_manager.calculate_position_size(
            balance,
            trade_signal.stop_distance,
            market_config,
            regime=per_market_regime,
            ig_min_size=live_market_info.min_deal_size if live_market_info else None,
        )

        if not position_size.approved:
            logger.warning(f"Position size not approved: {position_size.reason}")
            _log_suppressed_signal(
                market_config, df, trade_signal,
                f"Position sizing: {position_size.reason}",
            )
            return

        # Send signal notification
        if telegram_loop:
            asyncio.run_coroutine_threadsafe(
                telegram.notify_signal(
                    market.name,
                    trade_signal.signal.value,
                    trade_signal.confidence,
                    trade_signal.reason,
                ),
                telegram_loop,
            )

        # Final safety check: reject absurd stop/limit distances. Price-relative
        # to match the strategy ceiling (close*0.05): the old flat min_stop*25
        # would reject legitimate full-ATR index stops once strategy.py stopped
        # truncating them (e.g. NASDAQ ~190 > 4*25=100). current_price*0.0625
        # keeps the same 20:25 ratio vs the strategy cap while still rejecting
        # genuine corruption. min_stop*25 stays as the floor for low-priced markets.
        max_safe_stop = max(market_config.min_stop_distance * 25, current_price * 0.0625)
        if trade_signal.stop_distance > max_safe_stop:
            logger.error(
                f"[{market.name}] BLOCKED: stop_distance={trade_signal.stop_distance:.2f} "
                f"exceeds safety limit {max_safe_stop:.1f}. Likely corrupted data."
            )
            _log_suppressed_signal(
                market_config, df, trade_signal,
                f"Stop {trade_signal.stop_distance:.1f} > safety {max_safe_stop:.1f} (likely bad data)",
            )
            return

        # Spread check: reject if stop distance is too close to current spread
        # (e.g. overnight sessions with wide spreads would trigger stop immediately)
        if market.bid and market.offer:
            spread = market.offer - market.bid
            if spread > 0 and trade_signal.stop_distance < spread * 1.5:
                logger.warning(
                    f"[{market.name}] BLOCKED: stop_distance={trade_signal.stop_distance:.2f} "
                    f"< 1.5x spread ({spread:.2f}). Spread too wide for safe entry."
                )
                _log_suppressed_signal(
                    market_config, df, trade_signal,
                    f"Stop {trade_signal.stop_distance:.1f} < 1.5x spread ({spread:.1f})",
                )
                return

        # Correlation-cluster filter — ENFORCED (CLUSTER_FILTER_ENFORCE, on since
        # 2026-07-06). When a correlated group member already opened the SAME
        # direction within the window, this 2nd entry is a doubled bet that
        # historically whipsaws (cluster avg -£8.23 vs solo +£2.62, journal
        # 2026-06-11). The first member is let through; only the 2nd+ is blocked.
        # Placed last so only trades that would actually open are counted.
        #
        # The scan AND the reservation happen together under _cluster_lock: a
        # concurrent peer must not be able to scan between our scan and our write.
        # Logging and journalling are deliberately OUTSIDE the lock — they do disk
        # I/O, and nothing else may block on this lock while that happens.
        cluster_reserved = False
        cluster_peer = None
        if market_config.correlation_group:
            with _cluster_lock:
                now_t = datetime.now()
                for o_epic, (o_time, o_dir) in recent_group_entries.items():
                    if o_epic == epic or o_dir != trade_signal.signal.value:
                        continue
                    o_cfg = next((m for m in MARKETS if m.epic == o_epic), None)
                    if not o_cfg or o_cfg.correlation_group != market_config.correlation_group:
                        continue
                    age_min = (now_t - o_time).total_seconds() / 60
                    if 0 <= age_min <= CLUSTER_FILTER_WINDOW_MIN:
                        cluster_peer = (o_cfg.name, age_min)
                        break
                if cluster_peer is None or not CLUSTER_FILTER_ENFORCE:
                    # Claim the slot NOW, before the order leaves. Released in the
                    # finally below if the order does not open.
                    recent_group_entries[epic] = (now_t, trade_signal.signal.value)
                    cluster_reserved = True
            if cluster_peer:
                peer_name, peer_age = cluster_peer
                verb = "BLOCKED" if CLUSTER_FILTER_ENFORCE else "would be BLOCKED"
                tail = "enforced" if CLUSTER_FILTER_ENFORCE else "observational, trade proceeds"
                logger.info(
                    f"🔬 Cluster filter [{market.name}]: {trade_signal.signal.value} @ "
                    f"{trade_signal.confidence:.0%} {verb} — correlated {peer_name} "
                    f"opened {trade_signal.signal.value} {peer_age:.0f}m ago "
                    f"(window {CLUSTER_FILTER_WINDOW_MIN}m) — {tail}"
                )
                _log_suppressed_signal(
                    market_config, df, trade_signal,
                    f"Cluster-filter-would-block (corr {peer_name} "
                    f"{trade_signal.signal.value} {peer_age:.0f}m ago)",
                )
                if CLUSTER_FILTER_ENFORCE:
                    return

        # Open position
        logger.info(
            f"Opening {trade_signal.signal.value} position on {market.name}: "
            f"size={position_size.size}, stop={trade_signal.stop_distance}, "
            f"limit={trade_signal.limit_distance}"
        )

        result = None
        try:
            result = client.open_position(
                epic=epic,
                direction=trade_signal.signal.value,
                size=position_size.size,
                stop_distance=trade_signal.stop_distance,
                limit_distance=trade_signal.limit_distance,
                expiry=market_config.expiry,
            )
        finally:
            # No position opened (rejected, None, or an exception on the way out)
            # => give the cluster slot back, or this epic silently blocks its
            # correlated peers for the rest of the window on a trade that never
            # existed. finally, not except: an exception must release it too.
            if cluster_reserved and not result:
                with _cluster_lock:
                    recent_group_entries.pop(epic, None)

        if result:
            # trades_today incremented in notify_trade_opened()

            # Re-anchor the reserved slot to the ACTUAL open time (the reservation
            # above was stamped pre-order). Seconds of difference on a 15-min
            # window, but the window should measure from the fill.
            if market_config.correlation_group:
                with _cluster_lock:
                    recent_group_entries[epic] = (datetime.now(), trade_signal.signal.value)

            # Track in known_positions for external close detection
            deal_id = result.get("dealId", "")
            if deal_id:
                known_positions[deal_id] = Position(
                    deal_id=deal_id,
                    epic=epic,
                    direction=trade_signal.signal.value,
                    size=position_size.size,
                    open_level=result.get("level", current_price),
                    stop_level=result.get("stopLevel"),
                    limit_level=result.get("limitLevel"),
                    profit_loss=0.0,
                    created_date=datetime.now().isoformat(),
                )

                # Tag the entry candle for the momentum-exit minimum-hold guard
                # so the MACD-3 / ranging-3 exit can't fire until a fresh candle
                # closes. Breakout positions use the Donchian trail (not this
                # path), so they're unaffected.
                try:
                    if df is not None and not df.empty:
                        momentum_hold[deal_id] = df.iloc[-1]["date"]
                except Exception as e:
                    logger.warning(f"momentum_hold tag skipped for {deal_id}: {e}")

                # Journal entry with indicator snapshot. Read indicators from
                # the signal, not from df — main.py's df has no indicator
                # columns (they're computed inside strategy.analyze() on a
                # copy), so latest.get(...) used to silently store 0.0.
                journal.log_entry(
                    deal_id=deal_id,
                    epic=epic,
                    market_name=market_config.name,
                    direction=trade_signal.signal.value,
                    size=position_size.size,
                    entry_price=result.get("level", current_price),
                    stop_distance=trade_signal.stop_distance,
                    limit_distance=trade_signal.limit_distance,
                    confidence=trade_signal.confidence,
                    reason=trade_signal.reason,
                    strategy=market_config.strategy,
                    adx=trade_signal.adx,
                    rsi=trade_signal.rsi,
                    atr=trade_signal.atr,
                    ema_fast=trade_signal.ema_fast,
                    ema_medium=trade_signal.ema_medium,
                    ema_slow=trade_signal.ema_slow,
                    htf_trend=htf_trends.get(epic, "NEUTRAL"),
                )

            if telegram_loop:
                asyncio.run_coroutine_threadsafe(
                    telegram.notify_trade_opened(
                        market.name,
                        trade_signal.signal.value,
                        position_size.size,
                        trade_signal.entry_price,
                        trade_signal.stop_distance,
                        trade_signal.limit_distance,
                    ),
                    telegram_loop,
                )
        else:
            error_reason = client.last_error or "Unknown error"

            # Auto-roll: detect expired futures and update expiry in-memory
            if "MARKET_ROLLED" in str(error_reason).upper() or "MARKET ROLLED" in str(error_reason).upper():
                _auto_roll_contract(market_config)

            if telegram_loop:
                asyncio.run_coroutine_threadsafe(
                    telegram.notify_error(
                        f"Failed to open position on {market.name}: {error_reason}"
                    ),
                    telegram_loop,
                )

    except Exception as e:
        logger.exception(f"Error analyzing {epic}: {e}")


def check_positions_from_stream() -> None:
    """Check open positions using streaming data for exit signals."""
    if not telegram.trading_enabled:
        return

    if not stream_service or not stream_service.connected:
        return

    positions = client.get_positions()
    current_deal_ids = {p.deal_id for p in positions}

    # Drop expired entries from the recently-closed guard
    now = datetime.now()
    ttl = timedelta(minutes=RECENTLY_CLOSED_TTL_MINUTES)
    for deal_id in list(recently_closed_deals.keys()):
        if now - recently_closed_deals[deal_id] > ttl:
            del recently_closed_deals[deal_id]

    # Detect positions closed externally (stop/limit hit by IG)
    for deal_id, known_pos in list(known_positions.items()):
        if deal_id not in current_deal_ids:
            # Already fired close for this deal recently — IG's positions API
            # is flickering. Just clean up local state and skip notification.
            if deal_id in recently_closed_deals:
                logger.debug(
                    f"Suppressed duplicate close detection for {deal_id} "
                    f"(already fired {(now - recently_closed_deals[deal_id]).total_seconds():.0f}s ago)"
                )
                breakeven_applied.discard(deal_id)
                trailing_stop_levels.pop(deal_id, None)
                momentum_hold.pop(deal_id, None)
                if deal_id in breakout_deals:
                    breakout_deals.discard(deal_id)
                    _save_breakout_deals()
                if deal_id in daily_trend_deals:
                    daily_trend_deals.discard(deal_id)
                    _save_daily_trend_deals()
                if deal_id in pullback_deals:
                    pullback_deals.discard(deal_id)
                    _save_pullback_deals()
                missing_poll_counts.pop(deal_id, None)
                del known_positions[deal_id]
                continue

            # Debounce: require CLOSE_CONFIRM_POLLS consecutive polls with the deal
            # absent before declaring a close. A single missing poll is usually an
            # IG /positions flicker (partial response, or [] on an auth/non-200
            # blip); firing on it orphaned a still-open position (2026-06-24). Keep
            # managing the position until the absence is confirmed.
            missing_poll_counts[deal_id] = missing_poll_counts.get(deal_id, 0) + 1
            if missing_poll_counts[deal_id] < CLOSE_CONFIRM_POLLS:
                logger.warning(
                    f"Deal {deal_id} absent from positions poll "
                    f"({missing_poll_counts[deal_id]}/{CLOSE_CONFIRM_POLLS}) — "
                    f"deferring close one cycle (still managing)"
                )
                continue

            # Absence confirmed across CLOSE_CONFIRM_POLLS polls — a real close.
            missing_poll_counts.pop(deal_id, None)

            # Position disappeared - closed by IG (stop or limit hit)
            market_config = next((m for m in MARKETS if m.epic == known_pos.epic), None)
            market_name = market_config.name if market_config else known_pos.epic

            logger.info(f"Position {deal_id} closed externally (stop/limit hit): {market_name}")
            recently_closed_deals[deal_id] = now

            # Clean up break-even and trailing stop tracking
            breakeven_applied.discard(deal_id)
            trailing_stop_levels.pop(deal_id, None)
            momentum_hold.pop(deal_id, None)
            if deal_id in breakout_deals:
                breakout_deals.discard(deal_id)
                _save_breakout_deals()
            if deal_id in daily_trend_deals:
                daily_trend_deals.discard(deal_id)
                _save_daily_trend_deals()
            if deal_id in pullback_deals:
                pullback_deals.discard(deal_id)
                _save_pullback_deals()

            # Record close time for cooldown
            last_close_time[known_pos.epic] = datetime.now()

            # Try to match the close against IG transaction history (1 API call).
            # IG often hasn't published the txn yet at this exact moment, so on a miss
            # we record PROVISIONAL with the cached pnl and let the reconciliation task
            # in periodic_tasks() correct it once IG settles.
            txn = client.find_close_transaction(
                known_pos.open_level, known_pos.direction
            )
            if txn is not None:
                actual_pnl = client._parse_pnl(txn.get("profitAndLoss", "0"))
                exit_price = float(txn.get("closeLevel") or 0.0)
                journal_status = "CLOSED"
                logger.info(
                    f"Actual P&L for {market_name}: £{actual_pnl:.2f} "
                    f"(cached was £{known_pos.profit_loss:.2f}), exit={exit_price}"
                )
            else:
                actual_pnl = known_pos.profit_loss
                exit_price = 0.0
                journal_status = "PROVISIONAL"
                logger.warning(
                    f"Provisional P&L for {market_name}: £{actual_pnl:.2f} (cached) "
                    f"— will reconcile against IG transactions"
                )

            # If it was a loss, set extended loss cooldown
            if actual_pnl < 0:
                loss_cooldown_until[known_pos.epic] = datetime.now() + timedelta(minutes=LOSS_COOLDOWN_MINUTES)
                logger.info(f"Loss cooldown set for {market_name}: {LOSS_COOLDOWN_MINUTES} mins")

            risk_manager.update_daily_pnl(actual_pnl)

            # Journal exit
            journal.log_exit(
                deal_id, actual_pnl, "Stop/limit hit",
                exit_price=exit_price, status=journal_status,
            )

            if telegram_loop:
                asyncio.run_coroutine_threadsafe(
                    telegram.notify_trade_closed(
                        market_name,
                        known_pos.direction,
                        actual_pnl,
                        "Stop/limit hit",
                        provisional=(journal_status == "PROVISIONAL"),
                    ),
                    telegram_loop,
                )

            del known_positions[deal_id]

    # Update known positions with current state. Skip deals we've recently
    # fired a close for — IG sometimes briefly re-shows closed positions and
    # we don't want to start tracking them again only to fire another close.
    for position in positions:
        # Deal is present this poll → clear any pending missing-poll debounce.
        missing_poll_counts.pop(position.deal_id, None)
        if position.deal_id in recently_closed_deals:
            continue
        known_positions[position.deal_id] = position

    # Break-even and ATR trailing stop now handled in on_price_update()
    # (runs on every streaming tick instead of every 60 seconds)

    for position in positions:
        market = stream_service.get_market_data(position.epic)
        if not market:
            continue

        df = market.to_dataframe()
        if df is None or df.empty:
            continue

        # Get market config for strategy-specific exit rules
        market_config = next((m for m in MARKETS if m.epic == position.epic), None)

        # Breakout position → Donchian-trail exit; skip the momentum MACD/ranging
        # close logic entirely. The broker stop (ratcheted to the Donchian-M channel)
        # does the exit; external-close detection cleans up. (Momentum forex positions
        # are NOT in breakout_deals and fall through to should_close below.)
        # Daily-trend positions are managed ONLY by the once-a-day run_daily_trend
        # (channel exit on the daily close; the broker stop does the rest). No
        # per-candle exit may touch them — neither the Donchian trail below nor
        # should_close_position's MACD/ranging/HTF exits.
        if _daily_managed(position.deal_id):
            continue
        if position.deal_id in breakout_deals:
            _update_breakout_trail(position, df)
            continue

        # Get current HTF trend for dynamic exit decisions
        current_htf_trend = htf_trends.get(position.epic, "NEUTRAL")

        # Minimum-hold guard: suppress the MACD-3 / ranging-3 momentum exit until
        # a candle NEWER than the entry candle has closed. Prevents the open-then-
        # instant-close race (FTSE #205). Released (and the tag dropped) the moment
        # a fresh candle appears, so a position is gated for at most one candle.
        suppress_momentum_exit = False
        entry_ts = momentum_hold.get(position.deal_id)
        if entry_ts is not None:
            try:
                if df.iloc[-1]["date"] <= entry_ts:
                    suppress_momentum_exit = True
                else:
                    momentum_hold.pop(position.deal_id, None)
            except Exception:
                momentum_hold.pop(position.deal_id, None)

        should_close, reason = should_close_position(
            df, position.direction, STRATEGY_PARAMS, market=market_config,
            htf_trend=current_htf_trend,
            suppress_momentum_exit=suppress_momentum_exit,
        )

        if should_close:
            logger.info(f"Closing position {position.deal_id}: {reason}")

            result = client.close_position(
                position.deal_id,
                position.direction,
                position.size,
            )

            if result:
                market_config = next((m for m in MARKETS if m.epic == position.epic), None)
                market_name = market_config.name if market_config else position.epic

                # Remove from known_positions so it's not flagged as external close
                known_positions.pop(position.deal_id, None)

                # Clean up break-even and trailing stop tracking
                breakeven_applied.discard(position.deal_id)
                trailing_stop_levels.pop(position.deal_id, None)
                momentum_hold.pop(position.deal_id, None)
                if position.deal_id in breakout_deals:
                    breakout_deals.discard(position.deal_id)
                    _save_breakout_deals()
                if position.deal_id in daily_trend_deals:
                    daily_trend_deals.discard(position.deal_id)
                    _save_daily_trend_deals()
                if position.deal_id in pullback_deals:
                    pullback_deals.discard(position.deal_id)
                    _save_pullback_deals()

                # Record close time for cooldown
                last_close_time[position.epic] = datetime.now()

                # Get P&L + close fill level from deal confirmation (broker-authoritative).
                # `profit` may legitimately be 0 (BE close), so distinguish "missing" via None.
                confirmed_profit = result.get("profit")
                exit_price = float(result.get("level") or 0.0)
                if confirmed_profit is not None:
                    pnl = float(confirmed_profit)
                    journal_status = "CLOSED"
                else:
                    pnl = position.profit_loss
                    journal_status = "PROVISIONAL"

                # If it was a loss, set extended loss cooldown
                if pnl < 0:
                    loss_cooldown_until[position.epic] = datetime.now() + timedelta(minutes=LOSS_COOLDOWN_MINUTES)
                    logger.info(f"Loss cooldown set for {market_name}: {LOSS_COOLDOWN_MINUTES} mins")

                # daily_pnl incremented in notify_trade_closed()
                risk_manager.update_daily_pnl(pnl)

                # Journal exit with current ADX + actual close fill level
                exit_adx = 0.0
                if df is not None and len(df) > 0 and "adx" in df.columns:
                    exit_adx = float(df.iloc[-1]["adx"])
                journal.log_exit(
                    position.deal_id, pnl, reason,
                    exit_price=exit_price, adx_at_exit=exit_adx,
                    status=journal_status,
                )

                if telegram_loop:
                    asyncio.run_coroutine_threadsafe(
                        telegram.notify_trade_closed(
                            market_name,
                            position.direction,
                            pnl,
                            reason,
                        ),
                        telegram_loop,
                    )


def _readopt_position(row: dict, live_pos) -> None:
    """Re-adopt a position falsely flagged closed but in fact still open at IG.

    Reverses a provisional close caused by a transient /positions flicker: restore
    active management (known_positions + breakout-exit routing), back out the
    booked daily P&L (session-gated, lockstep across risk_manager + telegram),
    reopen the journal row, and alert. Called from reconcile_provisional_trades
    once the deal is confirmed present in a fresh get_positions() snapshot.
    """
    deal_id = row["deal_id"]
    market_name = row["market_name"]
    booked_pnl = row["pnl"] or 0.0

    # Resume management and drop the stale close-tracking state.
    known_positions[deal_id] = live_pos
    recently_closed_deals.pop(deal_id, None)
    missing_poll_counts.pop(deal_id, None)
    # Restore breakout-exit routing if this epic's CURRENT /mode is live breakout —
    # else the re-adopted position would fall through to the momentum exit instead
    # of its Donchian trail (item 11). Until 2026-09-09 this keyed on the GLOBAL
    # forex toggle, so a re-adopted Gold breakout position depended on the forex
    # setting; it now reads the epic's own mode.
    readopt_cfg = next((m for m in MARKETS if m.epic == live_pos.epic), None)
    if readopt_cfg is not None and breakout.has_breakout_config(live_pos.epic) and \
            _market_mode(readopt_cfg) == "breakout":
        breakout_deals.add(deal_id)
        _save_breakout_deals()
    if row.get("strategy") == "daily-trend":
        daily_trend_deals.add(deal_id)
        _save_daily_trend_deals()
    if row.get("strategy") == "pullback":
        pullback_deals.add(deal_id)
        _save_pullback_deals()

    # Back out the provisional P&L booked at the false close — but only if it
    # belongs to the current 21:00 session (a prior-session reversal must not move
    # today's live total; mirrors reconcile's same_session gate). Keep the two
    # daily counters in lockstep: risk_manager here, telegram in the coroutine.
    same_session = True
    exit_ref = row.get("exit_time") or row.get("entry_time")
    if exit_ref:
        try:
            same_session = (
                _session_date(datetime.fromisoformat(exit_ref)) == _session_date()
            )
        except (TypeError, ValueError):
            same_session = True
    if same_session and abs(booked_pnl) > 0.01:
        risk_manager.update_daily_pnl(-booked_pnl)

    journal.reopen_position(deal_id)

    logger.warning(
        f"Re-adopted {market_name} ({deal_id}) — false close reverted, position "
        f"still open at IG; reversed provisional £{booked_pnl:.2f}"
    )
    if telegram_loop:
        asyncio.run_coroutine_threadsafe(
            telegram.notify_position_readopted(
                market_name, booked_pnl, adjust_counter=same_session
            ),
            telegram_loop,
        )


def reconcile_provisional_trades(closing_books: bool = False) -> None:
    """Match PROVISIONAL journal rows against IG transaction history.

    closing_books=True is called ONCE from send_daily_summary at 21:00, before
    the reset, to make the summary reconciliation-aware: it bypasses the session
    gate (so a trade that closed in the session being summarised but whose IG
    transaction only posted around the 21:00 boundary is still pulled into the
    summary figure) and updates risk_manager.daily_pnl IN PLACE — which the
    summary reads. It deliberately skips the per-trade Telegram messages and the
    telegram.daily_pnl coroutine adjustment: a deferred coroutine could land
    after reset_daily_stats and re-introduce the cross-session leak, and the
    summary itself already reports the corrected total.

    Runs every minute. Gated by has_provisional() so we make zero API calls
    on minutes where there's nothing to reconcile (the common case).

    Rows older than 3h with still no match are flagged UNMATCHED so we stop
    retrying — their cached pnl is the best we'll get. (3h, raised from 2h on
    2026-06-10: overnight commodity bookings can post >2h late, causing false
    UNMATCHED warnings on trades that did reconcile fine — e.g. Gold £21.31.)
    """
    if not journal.has_provisional():
        return

    txns = client.get_recent_transactions(hours=24)
    if not txns:
        return

    rows = journal.get_provisional_rows(max_age_hours=24)
    stale_cutoff = datetime.now() - timedelta(hours=3)
    matched = 0
    aged_out = 0
    readopted = 0
    live_positions: Optional[dict] = None  # lazy get_positions() snapshot
    for row in rows:
        txn = client.find_close_transaction(
            row["entry_price"], row["direction"], transactions=txns
        )
        if txn is not None:
            actual_pnl = IGClient._parse_pnl(txn.get("profitAndLoss", "0"))
            exit_price = float(txn.get("closeLevel") or 0.0)
            provisional_pnl = row["pnl"] or 0.0
            journal.confirm_provisional(row["deal_id"], actual_pnl, exit_price)
            matched += 1
            logger.info(
                f"Reconciled {row['market_name']} ({row['deal_id']}): "
                f"pnl £{provisional_pnl:.2f} -> £{actual_pnl:.2f}, exit_price -> {exit_price}"
            )
            # Correct risk_manager's running daily P&L by the delta and notify
            # the user. notify_trade_reconciled corrects telegram.daily_pnl too.
            # BUT only touch the LIVE daily counters when this trade's close
            # belongs to the current 21:00-reset session. A trade reconciled
            # after the daily summary + reset belongs to the already-summarised
            # prior session; applying its delta leaks a phantom P&L (with 0
            # trades) into the fresh session. The journal correction above
            # (confirm_provisional) is unconditional, so history stays accurate.
            delta = actual_pnl - provisional_pnl
            exit_ref = row.get("exit_time") or row.get("entry_time")
            same_session = True
            if exit_ref:
                try:
                    same_session = (
                        _session_date(datetime.fromisoformat(exit_ref))
                        == _session_date()
                    )
                except (TypeError, ValueError):
                    same_session = True
            apply = same_session or closing_books
            if abs(delta) > 0.01 and apply:
                risk_manager.update_daily_pnl(delta)
            # In closing_books mode the summary reports the correction itself, so
            # skip the per-trade message + the deferred telegram.daily_pnl bump
            # (which could land post-reset and re-leak into the new session).
            if telegram_loop and not closing_books:
                asyncio.run_coroutine_threadsafe(
                    telegram.notify_trade_reconciled(
                        row["market_name"], provisional_pnl, actual_pnl,
                        adjust_counter=same_session,
                    ),
                    telegram_loop,
                )
        else:
            # No matching IG transaction. Before letting this age out to
            # UNMATCHED, check whether the deal is in fact STILL OPEN at IG — if
            # so the "close" was a positions-API flicker and the position is
            # orphaned (unmanaged, on its static stop only). Re-adopt it for
            # management instead (2026-06-24 bug). One get_positions() call (a free
            # snapshot, not a historical fetch), made only when a no-txn
            # provisional needs adjudicating, and cached for the rest of the run.
            deal_id = row["deal_id"]
            if live_positions is None:
                live_positions = {
                    p.deal_id: p for p in (client.get_positions() or [])
                }
            if deal_id in live_positions:
                _readopt_position(row, live_positions[deal_id])
                readopted += 1
                continue
            # Age out from EXIT time, not entry time: a breakout trade held >3h
            # would otherwise be declared stale the minute it closed, before the
            # reconciler ever got a window to match its close transaction.
            try:
                exit_dt = datetime.fromisoformat(
                    row.get("exit_time") or row["entry_time"]
                )
            except (TypeError, ValueError):
                continue
            if exit_dt < stale_cutoff:
                journal.mark_unmatched(deal_id)
                aged_out += 1
                logger.warning(
                    f"Marking {row['market_name']} ({deal_id}) UNMATCHED — "
                    f"no IG transaction after 3h"
                )
    if matched or aged_out or readopted:
        logger.info(
            f"Reconciliation: {matched} confirmed, {aged_out} aged out, "
            f"{readopted} re-adopted"
        )


def _log_suppressed_signal(
    market_config, df, trade_signal, reason: str
) -> None:
    """Journal a non-HOLD signal blocked downstream of strategy.analyze().

    Without this, post-mortems can't tell whether a setup was filtered out
    by the strategy itself (HOLD with a stream-log explanation) or by an
    env/risk gate further down (silent return). The 2026-05-07 EUR/USD
    investigation hit this gap: BUY 76% at 03:05 with no record of why we
    didn't act.
    """
    try:
        if not journal or df is None or df.empty:
            return
        journal.log_rejected_signal(
            market_config.epic,
            market_config.name,
            trade_signal.signal.value,
            trade_signal.confidence,
            # From the signal, not df — df here has no indicator columns.
            float(getattr(trade_signal, "adx", 0) or 0),
            float(getattr(trade_signal, "rsi", 0) or 0),
            reason,
        )
    except Exception as e:
        logger.debug(f"Journal: failed to log suppressed signal: {e}")


def _breakout_shadow_spread(epic: str) -> float:
    """Spread estimate for a breakout-shadow snapshot, from the screener's cached
    score (atr / atr_spread_ratio, re-scored every 30 min). Free — in-memory, no
    API call. 0.0 when unknown, which the review reads as 'cost unmeasured'."""
    try:
        if not screener:
            return 0.0
        s = screener.get_score(epic)
        if not s or not getattr(s, "atr_spread_ratio", 0):
            return 0.0
        return round(float(s.atr) / float(s.atr_spread_ratio), 4)
    except Exception:
        return 0.0


def _snapshot_breakout_shadow(epic, market_name, signal, hourly_df) -> None:
    """Open a breakout-shadow episode unless one is already running for this epic.

    Deduped because a Donchian break persists for as long as price holds outside
    the channel — the observer re-signals it hourly, but live that is ONE position
    held to the trail exit with no re-entry while open."""
    try:
        if not journal or hourly_df is None or hourly_df.empty:
            return
        if journal.has_open_breakout_shadow(epic):
            return
        cand_ts = hourly_df.iloc[-1]["date"]
        journal.log_breakout_shadow(
            epic=epic, market_name=market_name, direction=signal.signal.value,
            entry_price=float(signal.entry_price),
            stop_distance=float(signal.stop_distance),
            benched_at=cand_ts.isoformat(),
            spread=_breakout_shadow_spread(epic),
        )
    except Exception as e:
        logger.debug(f"Breakout-shadow snapshot failed for {epic}: {e}")


def _resolve_breakout_shadow(epic: str, hourly_df) -> None:
    """Replay OPEN breakout-shadow episodes against subsequent CLOSED 1h bars.

    Breakout has no take-profit, so the momentum resolver (_resolve_benched, with
    its limit barrier and MACD/RSI exits) would answer the wrong question entirely.
    The only exit here is the one the live engine uses: a k×ATR initial stop that
    ratchets to the Donchian-M trail (breakout.exit_channel) as the trade runs —
    which is what lets fat-tail winners run and is the whole point of the edge.

    Instrumentation only: reads the 1h frame the caller already built (no extra
    archive read, zero API), never places or affects a trade."""
    try:
        if not journal or hourly_df is None or hourly_df.empty:
            return
        if "date" not in hourly_df.columns:
            return
        rows = journal.get_open_breakout_shadow(epic)
        if not rows:
            return
        import pandas as pd

        MAX_BARS = 240  # ~10 trading days: breakout winners must be free to run

        # Frame-ownership guard. The rows and the frame arrive from two independent
        # sources (a DB query and the caller's resampled candles) and NOTHING else
        # checks they describe the same instrument. On 2026-08-20 they did not: NASDAQ
        # episode #134 (entry 29837.3) was resolved against GOLD's frame and stamped
        # exit_price=4406.77 — a real Gold high from 2026-08-18T14:40 — for +211.39R,
        # which single-handedly flipped the pooled breakout-shadow readout from -15.27R
        # to +196.12R. The suspected cause is that journal.db is ONE sqlite3 connection
        # opened check_same_thread=False and shared by a thread-per-market with no
        # serialisation, so one thread can be handed another's result set. That is a
        # separate fix in the ledger write path; this guard is cheap, independent of
        # the cause, and turns a silent 200R corruption into a loud skip.
        ref_close = float(hourly_df["close"].iloc[-1]) if len(hourly_df) else 0.0

        for r in rows:
            entry = r["entry_price"]
            risk = r["stop_distance"]
            if not risk or risk <= 0 or entry is None:
                continue
            # These instruments cannot move 50% within MAX_BARS (~10 trading days), so
            # this only ever fires on cross-instrument contamination, never on a real
            # runner. Leave the row OPEN — it resolves correctly on a later clean pass.
            if ref_close > 0 and abs(ref_close - float(entry)) / float(entry) > 0.5:
                logger.warning(
                    f"[{r['market_name']}] breakout-shadow row #{r['id']} SKIPPED: frame "
                    f"does not belong to this episode (frame close {ref_close:.1f} vs "
                    f"entry {float(entry):.1f}). Resolver was handed another market's "
                    f"candles — row left OPEN."
                )
                continue
            is_buy = r["direction"] == "BUY"
            b_at = pd.to_datetime(r["benched_at"])
            fwd = hourly_df[hourly_df["date"] > b_at].reset_index(drop=True)
            if fwd.empty:
                continue
            # Index of the snapshot bar in the full frame, so the trail can see the
            # channel history that preceded entry (exit_channel needs M+2 bars).
            base = len(hourly_df) - len(fwd)
            stop = entry - risk if is_buy else entry + risk
            initial_stop = stop
            status = outcome = None
            exit_px = None
            ncdl = 0

            for i in range(len(fwd)):
                ncdl = i + 1
                bar = fwd.iloc[i]
                # The stop in force on this bar was set by bars that closed BEFORE
                # it — check the cross first, then ratchet for the next bar.
                if is_buy and float(bar["low"]) <= stop:
                    exit_px = stop
                elif (not is_buy) and float(bar["high"]) >= stop:
                    exit_px = stop
                if exit_px is not None:
                    outcome = "stop" if stop == initial_stop else "trail"
                    break
                level = breakout.exit_channel(
                    hourly_df.iloc[:base + i + 1], epic, r["direction"])
                if level is not None:
                    stop = max(stop, level) if is_buy else min(stop, level)
                if ncdl >= MAX_BARS:
                    break

            if exit_px is None:
                # Still running past the horizon (or still open) — only record a
                # verdict once it has actually exceeded MAX_BARS; otherwise leave
                # it OPEN so a live winner keeps running.
                if ncdl < MAX_BARS:
                    continue
                exit_px = float(fwd.iloc[-1]["close"])
                outcome = "expired"

            r_mult = ((exit_px - entry) if is_buy else (entry - exit_px)) / risk
            if outcome == "expired":
                status = "EXPIRED"
            else:
                status = "WIN" if r_mult > 0 else "LOSS"
            journal.resolve_breakout_shadow(
                r["id"], status, outcome, ncdl, round(r_mult, 3), round(exit_px, 2))
            logger.info(
                f"🔬 Breakout-shadow resolved [{r['market_name']}]: {r['direction']} "
                f"{status} via {outcome} @ {exit_px:.1f} "
                f"({r_mult:+.2f}R over {ncdl} 1h bars)"
            )
    except Exception as e:
        logger.debug(f"Breakout-shadow resolution failed for {epic}: {e}")


def _resolve_benched(market_config, df) -> None:
    """Resolve OPEN screener-benched snapshots against subsequent candles: would the
    counterfactual trade have hit its limit (WIN) or its stop (LOSS) first — or been
    closed by the same MACD-3 / RSI / ranging exit the live engine uses?

    Instrumentation only: reads candles already in memory (zero API), never places or
    affects a trade. Faithful to the offline E1 sim (identical stop/limit + exit rules,
    htf treated NEUTRAL). Cheap in the common case — get_open_benched returns [] (the
    screener is near-inert) and indicators are only computed when a row is open. Feeds
    the 2026-07 review's "does the screener earn its keep?" question with live data."""
    try:
        if not journal or df is None or df.empty or "date" not in df.columns:
            return
        epic = market_config.epic
        open_rows = journal.get_open_benched(epic)
        if not open_rows:
            return
        import pandas as pd
        from src.indicators import add_all_indicators

        strat = get_strategy_for_market(market_config)
        ip = {
            "ema_fast": strat.ema_fast, "ema_medium": strat.ema_medium,
            "ema_slow": strat.ema_slow, "rsi_period": strat.rsi_period,
        }
        ind = add_all_indicators(df.copy(), ip)
        use_macd = getattr(strat, "use_macd_exit", True)
        ob = getattr(strat, "rsi_overbought", 70)
        os_ = getattr(strat, "rsi_oversold", 30)
        adx_exit = getattr(strat, "adx_threshold", 25) - 10
        MAX_FWD = 96  # ~8h at 5m: neither barrier nor a momentum exit fired -> EXPIRED

        for r in open_rows:
            b_at = pd.to_datetime(r["benched_at"])
            fwd = ind[ind["date"] > b_at]
            if fwd.empty:
                continue
            entry = r["entry_price"]; stop = r["stop_distance"]; lim = r["limit_distance"]
            if not stop or stop <= 0:
                continue
            is_buy = r["direction"] == "BUY"
            hh = fwd["high"].values; ll = fwd["low"].values; cc = fwd["close"].values
            mh = fwd["macd_hist"].values if "macd_hist" in fwd.columns else None
            rs = fwd["rsi"].values if "rsi" in fwd.columns else None
            ax = fwd["adx"].values if "adx" in fwd.columns else None
            status = outcome = None; rmult = None; ncdl = 0
            for i in range(len(fwd)):
                ncdl = i + 1
                # Broker barriers (intra-candle). If both touch in one candle assume
                # stop first (conservative), matching the offline sim.
                if is_buy:
                    if ll[i] <= entry - stop:
                        status, outcome, rmult = "LOSS", "stop", -1.0; break
                    if hh[i] >= entry + lim:
                        status, outcome, rmult = "WIN", "limit", lim / stop; break
                else:
                    if hh[i] >= entry + stop:
                        status, outcome, rmult = "LOSS", "stop", -1.0; break
                    if ll[i] <= entry - lim:
                        status, outcome, rmult = "WIN", "limit", lim / stop; break
                # RSI-extreme exit (always active in the live engine)
                if rs is not None:
                    if is_buy and rs[i] > ob:
                        d = (cc[i] - entry) / stop
                        status, outcome, rmult = ("WIN" if d >= 0 else "LOSS"), "rsi", d; break
                    if (not is_buy) and rs[i] < os_:
                        d = (entry - cc[i]) / stop
                        status, outcome, rmult = ("WIN" if d >= 0 else "LOSS"), "rsi", d; break
                # MACD-3 momentum exit (indices)
                if use_macd and mh is not None and i >= 2:
                    win3 = mh[i - 2:i + 1]
                    if is_buy and all(h < 0 for h in win3):
                        d = (cc[i] - entry) / stop
                        status, outcome, rmult = ("WIN" if d >= 0 else "LOSS"), "macd", d; break
                    if (not is_buy) and all(h > 0 for h in win3):
                        d = (entry - cc[i]) / stop
                        status, outcome, rmult = ("WIN" if d >= 0 else "LOSS"), "macd", d; break
                # ADX-ranging-3 exit (non-MACD strategies, e.g. Gold)
                if (not use_macd) and ax is not None and i >= 2:
                    if all(a < adx_exit for a in ax[i - 2:i + 1]):
                        d = ((cc[i] - entry) if is_buy else (entry - cc[i])) / stop
                        status, outcome, rmult = ("WIN" if d >= 0 else "LOSS"), "ranging", d; break
            if status:
                journal.resolve_benched(r["id"], status, outcome, ncdl, round(float(rmult), 3))
            elif len(fwd) >= MAX_FWD:
                d = ((cc[-1] - entry) if is_buy else (entry - cc[-1])) / stop
                journal.resolve_benched(r["id"], "EXPIRED", "expired", len(fwd), round(float(d), 3))
            # else: still OPEN — resolve on a later cycle as more candles arrive
    except Exception as e:
        logger.debug(f"Benched resolver failed: {e}")


def _maybe_rotate_daily_stats() -> None:
    """Re-save daily_stats.json when the calendar date changes.

    The 21:00 daily summary already rotates state at the operational boundary.
    This handles the calendar boundary so the on-disk file's date field
    matches today even on a no-trade day, which makes diagnostics less
    confusing (file last touched yesterday vs. today).
    """
    if not telegram:
        return
    today = datetime.now().strftime("%Y-%m-%d")
    if getattr(_maybe_rotate_daily_stats, "_last_date", None) == today:
        return
    try:
        telegram.save_daily_stats()
        _maybe_rotate_daily_stats._last_date = today
    except Exception as e:
        logger.debug(f"Failed to rotate daily stats: {e}")


def _notify_streaming_problem(message: str) -> None:
    """Telegram on a streaming fault. Fire-and-forget; never raises.

    Previously only the terminal os._exit(1) notified, so an outage that never
    reached the exit — exactly the 2026-09-18 case — was entirely silent.
    """
    if not (telegram and telegram_loop):
        return
    try:
        asyncio.run_coroutine_threadsafe(telegram.notify_error(message), telegram_loop)
    except Exception:
        pass


def _tradeable_count_for_watchdog() -> int:
    """How many markets are open, trusting REST when the stream can't be trusted.

    stream_service.tradeable_market_count() reads MARKET_STATE out of the last
    tick, so it returns 0 both on a genuine weekend and on a dead feed. Using it
    alone is what let the weekend suppressor silence a Friday-evening outage for
    62 hours.

    So: if any tick has arrived since the subscribe, the stream's own count is
    authoritative and free. If NOTHING has ticked, that number carries no
    information and we ask the broker instead — a REST snapshot, cached, and
    capped at a small sample because get_market_info shares IG's per-key
    per-minute non-trading limit with the live bot.
    """
    global _watchdog_rest_tradeable, _watchdog_rest_probed_at

    if not stream_service:
        return 0
    if stream_service.has_ever_ticked():
        return stream_service.tradeable_market_count()
    if not client:
        return 0

    now = datetime.now()
    if (
        _watchdog_rest_probed_at is not None
        and now - _watchdog_rest_probed_at < WATCHDOG_REST_PROBE_TTL
    ):
        return _watchdog_rest_tradeable

    open_count = 0
    for m in MARKETS[:WATCHDOG_REST_PROBE_SAMPLE]:
        try:
            info = client.get_market_info(m.epic)
            if info and info.market_status == "TRADEABLE":
                open_count += 1
        except Exception as e:
            logger.debug(f"Watchdog REST tradeable probe failed for {m.epic}: {e}")
    _watchdog_rest_tradeable = open_count
    _watchdog_rest_probed_at = now
    logger.info(
        f"Watchdog REST probe: {open_count}/{WATCHDOG_REST_PROBE_SAMPLE} sampled markets "
        f"TRADEABLE while the stream has delivered no ticks since subscribe"
    )
    return open_count


def _alert_subscription_entitlement(now: datetime, reason: str) -> None:
    """Nag about a refused subscription without crash-looping the container."""
    global _subscription_alert_last
    if (
        _subscription_alert_last is not None
        and now - _subscription_alert_last < SUBSCRIPTION_ALERT_INTERVAL
    ):
        return
    _subscription_alert_last = now
    groups = [
        getattr(s, "name", s)
        for s in getattr(stream_service, "SUBSCRIPTION_GROUPS", ())
    ]
    logger.critical(
        f"Streaming watchdog: {reason}. Tried {groups}. NOT restarting — a restart "
        f"cannot fix an entitlement. Check the API key at labs.ig.com."
    )
    _notify_streaming_problem(
        f"🔴 Market feed DEAD: every subscription group {groups} refused by IG.\n"
        f"The bot is up and positions are still polled, but NO new prices are "
        f"arriving and no signals can fire.\n"
        f"A restart will not fix this — the API key needs checking at labs.ig.com."
    )


def _streaming_watchdog() -> None:
    """Detect dead/stalled streaming and recover.

    Three failure modes get tripped:
      1. status flips to DISCONNECTED for >= STREAM_DISCONNECT_GRACE
      2. connected but the feed has been silent for >= STREAM_STALE_GRACE while
         at least one market is open (suppresses weekend silence)
      3. every subscription group was refused — the socket is up, the feed is dead

    Recovery ladder:
      - First trip: call refresh_session() to logout/login/resubscribe
      - Still bad >= STREAM_POST_RECOVERY_GRACE after that attempt: os._exit(1)
        so Docker restarts us clean

    2026-09-18 post-mortem — why this sat silent through a 62-hour outage, and
    what each guard below now does differently:

      * Signal 1 never fired: a REFUSED SUBSCRIPTION leaves the socket connected.
      * Signal 2 disarmed itself. resubscribing rebuilds every MarketStream, so
        `last_update` went back to None and `most_recent_tick_age()` returned
        None — which the old code read as "not started yet, benign". Worse, the
        same reset put `market_state` back to its "CLOSED" default, so
        `tradeable_market_count()` read 0 and the weekend suppressor engaged.
        Both inputs were derived from the very feed being diagnosed, so the one
        recovery attempt destroyed the evidence needed to justify a second one.
      * There was no signal 3: the [21] error was logged and read by nothing.

    The rule this encodes: NEVER infer feed liveness solely from feed data.
    Silence is measured from the subscribe (feed_silence), and "is the market
    open?" is answered by REST when the stream cannot be trusted to say.
    """
    global _streaming_disconnect_since, _streaming_stale_since
    global _streaming_recovery_attempted_at

    if not stream_service:
        return

    now = datetime.now()

    # Signal 1: disconnected for too long
    if not stream_service.connected:
        if _streaming_disconnect_since is None:
            _streaming_disconnect_since = now
        disconnect_age = now - _streaming_disconnect_since
    else:
        _streaming_disconnect_since = None
        disconnect_age = timedelta(0)

    # Signal 3: the subscription itself was refused. Checked before signal 2
    # because it is a definite fact rather than an inference from silence.
    subscription_refused = bool(getattr(stream_service, "subscription_failed", False))

    # Signal 2: connected but no ticks while markets are open. feed_silence()
    # counts from the subscribe, so "never ticked" is a failure, not an excuse.
    tick_age = stream_service.most_recent_tick_age()
    silence = stream_service.feed_silence()
    tradeable = _tradeable_count_for_watchdog()
    is_stale = (
        stream_service.connected
        and silence is not None
        and tradeable > 0
        and silence > STREAM_STALE_GRACE
    )
    if is_stale:
        if _streaming_stale_since is None:
            _streaming_stale_since = now
        stale_duration = now - _streaming_stale_since
    else:
        _streaming_stale_since = None
        stale_duration = timedelta(0)

    tripped = (
        disconnect_age > STREAM_DISCONNECT_GRACE
        or stale_duration > timedelta(0)
        or subscription_refused
    )

    if not tripped:
        # Recovery succeeded — clear the attempt marker once we see a fresh tick
        if _streaming_recovery_attempted_at is not None and tick_age is not None:
            if tick_age < STREAM_STALE_GRACE:
                logger.info("Streaming watchdog: recovery confirmed, ticks flowing again")
                _streaming_recovery_attempted_at = None
        return

    if subscription_refused:
        reason = "every subscription group refused (feed dead, socket up)"
    elif disconnect_age > STREAM_DISCONNECT_GRACE:
        reason = f"disconnected for {disconnect_age}"
    else:
        reason = f"no ticks for {silence} ({tradeable} markets tradeable)"

    if _streaming_recovery_attempted_at is None:
        logger.warning(f"Streaming watchdog tripped: {reason} — attempting refresh_session()")
        _streaming_recovery_attempted_at = now
        _notify_streaming_problem(
            f"Streaming watchdog tripped: {reason}. Attempting in-process recovery."
        )
        try:
            refresh_session()
        except Exception as e:
            logger.error(f"refresh_session() raised during watchdog recovery: {e}")
        return

    # Recovery already attempted — wait the grace window before exiting
    since_attempt = now - _streaming_recovery_attempted_at
    if since_attempt < STREAM_POST_RECOVERY_GRACE:
        logger.warning(
            f"Streaming watchdog: still bad ({reason}) "
            f"{since_attempt.total_seconds():.0f}s after recovery — "
            f"giving it until {STREAM_POST_RECOVERY_GRACE.total_seconds():.0f}s"
        )
        return

    # An entitlement refusal does not heal by restarting: the container would
    # come back, be refused again, and crash-loop — burning ~680 API points on
    # every cold start while a human is the only thing that can actually fix it.
    # Alert loudly on a slow cadence and keep the process up so positions stay
    # managed and Telegram stays answerable.
    if subscription_refused:
        _alert_subscription_entitlement(now, reason)
        return

    logger.critical(
        f"Streaming watchdog: refresh_session() did not recover ({reason}). "
        f"Exiting so Docker restarts the container."
    )
    if telegram and telegram_loop:
        try:
            asyncio.run_coroutine_threadsafe(
                telegram.notify_error(
                    f"Streaming watchdog: {reason}. In-process recovery failed. "
                    f"Restarting via Docker."
                ),
                telegram_loop,
            )
        except Exception:
            pass
    if stream_service:
        try:
            stream_service.save_candles_to_disk()
        except Exception:
            pass
    os._exit(1)


_htf_xcheck_last: Optional[datetime] = None
# 5m candles to tail per HTF resolution. HOUR needs 30 closed 1h bars = 360 candles;
# DAY needs 30 daily bars ≈ 8,640. Generous slack for gaps, still far cheaper than
# re-reading an 11k-line archive per market per hour.
_HTF_XCHECK_TAIL = {"DAY": 20000}
_HTF_XCHECK_DEFAULT_TAIL = 2000


def _tail_lines(path, n: int) -> list:
    """Last n lines of a file without reading the whole thing."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        data = b""
        while size > 0 and data.count(b"\n") <= n:
            step = min(8192, size)
            size -= step
            f.seek(size)
            data = f.read(step) + data
        return data.decode("utf-8", "ignore").splitlines()[-n:]


def _observe_archive_htf(force: bool = False, tag: str = "drift") -> None:
    """OBSERVATIONAL ONLY: compute the HTF trend off the free candle archive and log
    where it disagrees with the live REST-derived value. Writes NOTHING to
    htf_trends — it cannot move an entry gate, by construction.

    Two labelled sample types, because one number cannot answer both questions:
      'at-refresh' (force=True, once/day straight after update_htf_trends) — both
        sides FRESH, so it isolates "does the archive compute the same thing as REST?"
        That is the question that decides whether the source can ever be swapped.
      'drift' (hourly) — archive-now vs a REST value up to 24h old, which measures
        how fast the daily snapshot decays. Observed 2026-08-10: 10/13 at 1.5h stale,
        6/13 at 2.5h. That is evidence about the GATE's fitness, not the source's.
    Mixing them was the flaw in the first version (shipped bd8c474, refined same day).

    Why (2026-08-10): computing HTF from the archive would make the trend refreshable
    hourly at zero API cost and would remove the dominant consumer of the 10k/week
    allowance (~390pts/day at 13 markets). But a one-off replay of 195 logged readings agreed only
    82.4% (Wall Street 60%, AI Index 67%, Gold 80%) — on 08-10 the archive said
    NEUTRAL for Gold where REST said BULLISH, which would have switched off live Gold
    breakout entries. Agreement is worst where the archive is gappiest, so the swap is
    NOT entry-neutral and is not a silent optimisation. This logs paired values every
    hour so the decision can be made on weeks of data instead of one replay.

    One compact line per hour (~24/day), parseable the same way the REST 'HTF trend ='
    lines already are."""
    global _htf_xcheck_last
    try:
        now = datetime.now()
        if not force:
            if _htf_xcheck_last and (now - _htf_xcheck_last) < timedelta(minutes=60):
                return
            _htf_xcheck_last = now

        import pandas as pd
        from src.indicators import calculate_ema
        from src.streaming import CANDLE_ARCHIVE_DIR

        rule = {"HOUR": "1h", "HOUR_2": "2h", "HOUR_3": "3h",
                "HOUR_4": "4h", "DAY": "1D"}
        agree = differ = unavailable = 0
        diffs = []
        for mc in MARKETS:
            live_val = htf_trends.get(mc.epic)
            if not live_val:
                unavailable += 1
                continue
            res = getattr(mc, "htf_resolution", "HOUR")
            path = CANDLE_ARCHIVE_DIR / f"{mc.epic}.jsonl"
            if not path.exists():
                unavailable += 1
                continue
            rows = []
            for line in _tail_lines(path, _HTF_XCHECK_TAIL.get(res, _HTF_XCHECK_DEFAULT_TAIL)):
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            if not rows:
                unavailable += 1
                continue
            d = pd.DataFrame(rows)
            d["date"] = pd.to_datetime(d["timestamp"])
            d = d.drop_duplicates(subset="date").sort_values("date").set_index("date")
            h = d.resample(rule.get(res, "1h")).agg({"close": "last"}).dropna()
            h = h.iloc[:-1]  # drop the forming bar
            if len(h) < 21:
                unavailable += 1
                continue
            df = h.tail(30)
            e9 = calculate_ema(df["close"], 9).iloc[-1]
            e21 = calculate_ema(df["close"], 21).iloc[-1]
            close = df["close"].iloc[-1]
            if e9 > e21 and close > e21:
                arch = "BULLISH"
            elif e9 < e21 and close < e21:
                arch = "BEARISH"
            else:
                arch = "NEUTRAL"
            if arch == live_val:
                agree += 1
            else:
                differ += 1
                diffs.append(f"{mc.name} REST={live_val} archive={arch}")

        total = agree + differ
        msg = f"🔬 HTF archive x-check [{tag}]: {agree}/{total} agree"
        if unavailable:
            msg += f" ({unavailable} unavailable)"
        if diffs:
            msg += " | DIFFER: " + "; ".join(diffs)
        logger.info(msg)
    except Exception as e:
        logger.debug(f"HTF archive x-check failed: {e}")


_htf_guard_last_attempt: Optional[datetime] = None


def _htf_staleness_guard() -> None:
    """Force an HTF refresh if the daily wall-clock one was missed.

    schedule.every().day.at() computes the NEXT occurrence — it does not replay a
    run the process slept through. So a container that is down or rebuilding at
    HTF_REFRESH_TIME loses that day's refresh entirely and trades on trends up to
    48h old, a worse version of the staleness the wall-clock move exists to fix.
    (The old every(24).hours could not be missed: it was relative to boot.)

    Reads the same LAST_HTF_REFRESH_FILE that update_htf_trends writes on success,
    so it is correct across restarts with no extra state. Costs nothing in the
    normal case — the file is younger than HTF_STALE_AFTER every time.

    Bounded to one forced attempt per HTF_GUARD_RETRY: the main loop calls this every
    60s, and a refresh that cannot succeed would otherwise re-run the 14-market loop
    on every tick (474 fires, 2026-09-05)."""
    global _htf_guard_last_attempt
    try:
        if not LAST_HTF_REFRESH_FILE.exists():
            return
        last = datetime.fromisoformat(LAST_HTF_REFRESH_FILE.read_text().strip())
        now = datetime.now()
        age = now - last
        if age < HTF_STALE_AFTER:
            return
        if _htf_guard_last_attempt and (now - _htf_guard_last_attempt) < HTF_GUARD_RETRY:
            return
        _htf_guard_last_attempt = now
        logger.warning(
            f"HTF trends {age.total_seconds()/3600:.1f}h old (> "
            f"{HTF_STALE_AFTER.total_seconds()/3600:.0f}h) — the {HTF_REFRESH_TIME} UTC "
            f"refresh was missed, forcing one now"
        )
        update_htf_trends(force=True)
    except Exception as e:
        logger.warning(f"HTF staleness guard failed: {e}")


def _dead_market_guard(now: Optional[datetime] = None) -> None:
    """Alert when an analysed market is stuck non-TRADEABLE while ticks flow.

    Every consumer of the stream (archive harvester, screener, HTF refresh,
    /mode) keeps reporting a market as alive as long as ticks arrive; only the
    entry paths check MARKET_STATE, and they return silently. So a market can be
    dead for weeks with every dashboard green — Crude was, 2026-08-19 -> 09-04.

    Trips when, for a market whose mode is not "off": state is in
    DEAD_MARKET_STATES, the last stream update is younger than
    DEAD_MARKET_TICK_WINDOW (a CLOSED market with a frozen quote has no recent
    update and is ignored, which also covers weekends), the UTC hour is inside
    the market's own trading window, and all of that has held for
    DEAD_MARKET_GRACE. Edge-triggered: one alert per episode, a reminder every
    DEAD_MARKET_REMINDER while it persists, one recovery notice when it clears.
    `now` is injectable for tests; production passes nothing.
    """
    if not stream_service:
        return
    now = now or datetime.now()
    try:
        h = utc_hour()
        for market_config in MARKETS:
            epic = market_config.epic
            ms = stream_service.markets.get(epic)
            if ms is None or _market_mode(market_config) == "off":
                _dead_market_since.pop(epic, None)
                continue
            ts, te = market_config.trading_start, market_config.trading_end
            outside = (h < ts or h >= te) if ts < te else (te <= h < ts)
            ticks_flowing = (
                ms.last_update is not None
                and (now - ms.last_update) < DEAD_MARKET_TICK_WINDOW
            )
            dead = (
                ms.market_state in DEAD_MARKET_STATES
                and ticks_flowing
                and not outside
            )
            if not dead:
                if epic in _dead_market_since:
                    since = _dead_market_since.pop(epic)
                    if epic in _dead_market_alerted_at:
                        _dead_market_alerted_at.pop(epic, None)
                        msg = (
                            f"✅ {market_config.name} TRADEABLE again "
                            f"(state {ms.market_state}) after {now - since}"
                        )
                        logger.info(f"Dead-market guard: {msg}")
                        _dead_market_notify(msg)
                continue
            since = _dead_market_since.setdefault(epic, now)
            if now - since < DEAD_MARKET_GRACE:
                continue
            last = _dead_market_alerted_at.get(epic)
            if last is not None and now - last < DEAD_MARKET_REMINDER:
                continue
            _dead_market_alerted_at[epic] = now
            mode = _market_mode(market_config)
            msg = (
                f"⚠️ <b>{market_config.name}</b> ({epic}) has been "
                f"<b>{ms.market_state}</b> for {now - since} while ticks keep arriving, "
                f"inside its {ts:02d}-{te:02d} UTC window. Mode <b>{mode}</b>: "
                f"{'no entries can fire' if mode in ('momentum', 'breakout') else 'observer is recording nothing'}. "
                f"Check get_market_info(expiry/status) — a dated contract that rolled?"
            )
            logger.warning(f"Dead-market guard: {msg}")
            _dead_market_notify(msg)
    except Exception as e:
        logger.warning(f"Dead-market guard failed: {e}")


def _dead_market_notify(msg: str) -> None:
    """Telegram send from the scheduler thread; silent no-op without Telegram."""
    if telegram is None or telegram_loop is None:
        return
    try:
        asyncio.run_coroutine_threadsafe(
            telegram.send_notification(msg, parse_mode="HTML"), telegram_loop
        )
    except Exception as e:
        logger.debug(f"Dead-market guard: notify failed: {e}")


def periodic_tasks() -> None:
    """Run periodic tasks (position checks, etc.)."""
    while running:
        try:
            # Check positions every minute
            check_positions_from_stream()

            # Reconcile any provisional pnl/exit_price against IG transactions
            reconcile_provisional_trades()

            # Detect dead/stalled streaming and recover (or hard-exit)
            _streaming_watchdog()

            # Keep daily_stats.json's date field current across midnight
            _maybe_rotate_daily_stats()

            # Catch a wall-clock HTF refresh the process slept through
            _htf_staleness_guard()

            # Alert on a market stuck non-TRADEABLE while ticks flow (Crude 08-19)
            _dead_market_guard()

            # Log-only: archive-derived HTF vs the live REST value (never writes
            # htf_trends — see _observe_archive_htf)
            _observe_archive_htf()

            # Log streaming status every 5 minutes
            if stream_service and stream_service.connected:
                status = stream_service.get_status()
                active_markets = sum(
                    1 for m in status["markets"].values()
                    if m["state"] == "TRADEABLE"
                )
                logger.debug(
                    f"Streaming: {status['connection_status']}, "
                    f"{active_markets}/{len(status['markets'])} markets active"
                )

        except Exception as e:
            logger.exception(f"Error in periodic tasks: {e}")

        time.sleep(60)


def send_daily_summary() -> None:
    """Send daily summary (reconciliation-aware).

    Force a final reconciliation sweep first so any trade that closed this
    session but only got booked by IG around the 21:00 boundary is reflected in
    the headline P&L (closing_books bypasses the session gate and corrects
    risk_manager.daily_pnl in place). Whatever is still PROVISIONAL afterwards
    (IG hasn't booked it yet) is reported as pending so the figure is honestly
    labelled rather than silently provisional.
    """
    try:
        reconcile_provisional_trades(closing_books=True)
    except Exception as e:
        logger.warning(f"Closing-books reconcile before daily summary failed: {e}")

    # Trades that closed this session but IG hasn't confirmed yet. Anything from
    # a prior session would already be aged-out to UNMATCHED (3h), so these are
    # all this-session closes.
    try:
        pending = journal.get_provisional_rows(max_age_hours=24)
    except Exception:
        pending = []
    pending_count = len(pending)
    pending_pnl = sum((p.get("pnl") or 0.0) for p in pending)

    balance = client.get_balance()
    positions = client.get_positions()
    # risk_manager.daily_pnl is synchronously corrected by the sweep above and
    # tracks telegram.daily_pnl in lockstep — use it as the authoritative figure.
    summary_pnl = risk_manager.daily_pnl

    if balance and telegram and telegram_loop:
        asyncio.run_coroutine_threadsafe(
            telegram.notify_daily_summary(
                balance,
                summary_pnl,
                telegram.trades_today,
                positions,
                pending_count=pending_count,
                pending_pnl=pending_pnl,
            ),
            telegram_loop,
        )

    risk_manager.reset_daily_pnl()
    telegram.reset_daily_stats()


def refresh_session() -> None:
    """Refresh IG session and reconnect streaming, preserving candle data."""
    global stream_service

    logger.info("Refreshing IG session...")

    # Preserve existing candle data before disconnecting
    preserved_candles = {}
    if stream_service:
        for market in MARKETS:
            market_data = stream_service.get_market_data(market.epic)
            if market_data:
                df = market_data.to_dataframe()
                if df is not None and not df.empty:
                    preserved_candles[market.epic] = df
                    logger.debug(f"Preserved {len(df)} candles for {market.name}")

        stream_service.disconnect()

    # Cleanly end the old session before creating a new one. IG returns a
    # misleading "api-key-invalid" when you POST /session while another
    # session for the same user is still active, so always logout first.
    try:
        client.logout()
    except Exception as e:
        logger.debug(f"Logout before refresh failed (ignoring): {e}")
    # Small pause — IG can take a moment to release the old session server-side.
    time.sleep(2)

    # Re-login (with a single retry in case of transient 403)
    if not client.login():
        logger.warning("Refresh login failed, retrying in 5s after explicit logout...")
        try:
            client.logout()
        except Exception:
            pass
        time.sleep(5)
        if not client.login():
            logger.error("Failed to refresh session after retry")
            if telegram and telegram_loop:
                asyncio.run_coroutine_threadsafe(
                    telegram.notify_error("Failed to refresh IG session"),
                    telegram_loop,
                )
            return

    # Need to switch back to SPREADBET account for streaming to work
    spreadbet_id = client.get_spreadbet_account_id()
    if spreadbet_id and spreadbet_id != client.account_id:
        client.switch_account(spreadbet_id)

    # Reconnect streaming with new tokens, restoring preserved candles
    if LIGHTSTREAMER_AVAILABLE:
        initialize_streaming(preserved_candles)


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    global running
    logger.info(f"Received signal {signum}, shutting down...")

    # Save candle data to disk so next restart doesn't need API calls
    if stream_service:
        stream_service.save_candles_to_disk()

    running = False


# --- Scheduled candle-persistence wrappers -------------------------------
# These MUST call through the *current* global stream_service. The global is
# reassigned to a brand-new IGStreamService on every session refresh
# (refresh_session_and_reconnect -> initialize_streaming, ~every 6h when IG
# tokens expire). A bound method captured at schedule-registration time
# (schedule.do(stream_service.save_candles_to_disk)) keeps pointing at the OLD,
# now-disconnected instance whose candle deque is frozen at the moment of the
# refresh — so save/archive silently persist stale data forever while live
# trading uses the fresh instance. Referencing the global by name here resolves
# it at call time, so the jobs always act on the live stream. (Bug: 2026-06-15 —
# archive froze at Fri 17:15 after a Fri-evening refresh orphaned the jobs.)
def _scheduled_save_candles():
    if stream_service:
        stream_service.save_candles_to_disk()


def _scheduled_archive_candles():
    if stream_service:
        stream_service.archive_candles_to_disk()


def _scheduled_prune_archive():
    if stream_service:
        stream_service.prune_candle_archive()


async def main_async():
    """Async main entry point."""
    global running, telegram_loop

    telegram_loop = asyncio.get_event_loop()

    # Setup logging
    setup_logging(
        log_level="INFO",
        log_file="logs/ig_bot.log",
    )

    logger.info("IG Trading Bot starting...")

    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Initialize REST client and Telegram
    if not initialize():
        logger.error("Initialization failed")
        sys.exit(1)

    # Start Telegram bot
    await telegram.start()

    # Initialize streaming (real-time prices).
    #
    # Retry before conceding: on 2026-07-18 a single transient Lightstreamer error
    # at boot ("[-2] A system error occurred") dropped the bot into polling mode for
    # 2.5 days — no screener, no candle archiving, and REST allowance burned — even
    # though the 6-hourly session refresh reconnected the stream fine minutes later.
    streaming_enabled = False
    if LIGHTSTREAMER_AVAILABLE:
        attempts = len(STREAMING_RETRY_BACKOFF)
        for attempt, backoff in enumerate(STREAMING_RETRY_BACKOFF, start=1):
            streaming_enabled = initialize_streaming()
            if streaming_enabled:
                if attempt > 1:
                    logger.info(f"Streaming initialized on attempt {attempt}/{attempts}")
                break
            if backoff:
                logger.warning(
                    f"Streaming init failed (attempt {attempt}/{attempts}) — "
                    f"retrying in {backoff}s"
                )
                await asyncio.sleep(backoff)
        if not streaming_enabled:
            logger.critical(
                f"Streaming unavailable after {attempts} attempts — DEGRADED to polling "
                "mode: no screener, no candle archiving, REST allowance in use"
            )
    else:
        logger.warning(
            "Lightstreamer not installed. Install with: pip install lightstreamer-client-lib"
        )

    # Initialize higher timeframe trends and economic calendar
    update_htf_trends()
    if calendar:
        calendar.refresh()

    # Send startup notification
    balance = client.get_balance() or 0
    market_names = [m.name for m in MARKETS]

    # Build regime summary for notification
    regime_lines = []
    for m in MARKETS:
        regime = market_regimes.get(m.epic)
        if regime:
            regime_lines.append(f"  {m.name}: {regime.code.replace('_', ' ')}")

    regime_summary = "\n".join(regime_lines) if regime_lines else "  (pending)"

    mode = "STREAMING" if streaming_enabled else "POLLING"

    # Quiet-restart guard: skip the Telegram banner if we restarted within
    # the last 30 minutes. IG demo flakiness causes the watchdog to fire
    # restart cycles; we don't want to spam the user with startup notifications.
    skip_banner = False
    try:
        if LAST_STARTUP_FILE.exists():
            last_ts = datetime.fromisoformat(LAST_STARTUP_FILE.read_text().strip())
            since = datetime.now() - last_ts
            if since < QUIET_RESTART_WINDOW:
                skip_banner = True
                logger.info(f"Quiet restart: last startup {since.total_seconds()/60:.1f} min ago, skipping Telegram banner")
    except Exception as e:
        logger.warning(f"Could not read last-startup timestamp: {e}")
    try:
        LAST_STARTUP_FILE.parent.mkdir(parents=True, exist_ok=True)
        LAST_STARTUP_FILE.write_text(datetime.now().isoformat())
    except Exception as e:
        logger.warning(f"Could not write last-startup timestamp: {e}")

    if not skip_banner:
        await telegram.send_notification(
            f"🚀 *IG Trading Bot Started*\n\n"
            f"Mode: {mode}\n"
            f"Balance: £{balance:,.2f}\n"
            f"Markets: {', '.join(market_names)}\n\n"
            f"*Regimes:*\n{regime_summary}\n\n"
            f"{'Real-time price streaming active!' if streaming_enabled else 'Using scheduled polling (API limited)'}"
        )

    # A /forex → /mode translation ran at this boot (2026-09-09 fold). Deliberately
    # IGNORES skip_banner: a persisted trading-mode translation must never hide
    # behind the quiet-restart guard — same reasoning as the POLLING alert below.
    if getattr(telegram, "mode_migration_notice", None):
        try:
            await telegram.send_notification(
                "🔁 *Forex toggle folded into /mode*\n\n"
                f"{telegram.mode_migration_notice}\n\n"
                "Check the board with /mode."
            )
        except Exception as e:
            logger.warning(f"Could not send mode-migration notice: {e}")

    if not streaming_enabled:
        # Deliberately IGNORES skip_banner. The 2026-07-18 incident hid exactly this
        # warning behind the quiet-restart guard — 44 crash-loop restarts put the boot
        # inside the 2h window, the "Mode: POLLING" banner was suppressed, and the
        # degradation ran unnoticed until it was spotted by hand. Silent fallback IS
        # the failure mode, so this alert always goes out.
        try:
            await telegram.send_notification(
                "⚠️ *DEGRADED — running in POLLING mode*\n\n"
                "Lightstreamer failed to connect at startup after "
                f"{len(STREAMING_RETRY_BACKOFF)} attempts.\n\n"
                "*Disabled until restart:*\n"
                "• Market screener (no active-set updates)\n"
                "• Candle archiving (backtest data)\n\n"
                "Trading continues, but the weekly REST allowance is being consumed. "
                "Restart once IG streaming is healthy."
            )
        except Exception as e:
            logger.error(f"Could not send degraded-mode alert: {e}")

    if streaming_enabled:
        logger.info("Bot running with real-time streaming. Analyzing on candle completion.")

        # Run initial market screen (uses streaming data already loaded)
        run_daily_screen()

        # Start periodic task thread
        periodic_thread = threading.Thread(target=periodic_tasks, daemon=True)
        periodic_thread.start()

        # Schedule session refresh, HTF trends, and daily summary
        import schedule

        schedule.every(6).hours.do(refresh_session)
        # Fixed wall clock, explicit UTC (container TZ is Europe/London — a bare
        # .at() would shift an hour at each DST boundary, the bug class already
        # fixed in c1e244f/5bcb5dd). 1x/day: 13 markets × 30pts = 390pts/day.
        _htf_job = schedule.every().day.at(HTF_REFRESH_TIME, "UTC").do(
            update_htf_trends, force=True)
        schedule.every(15).minutes.do(_scheduled_save_candles)  # Persist candles for restarts (calls CURRENT stream_service — see wrapper note)
        schedule.every(15).minutes.do(_scheduled_archive_candles)  # Durable history harvest (free, IG-native backtest source incl. AI Index)
        # Screener at each major session open — full briefings (zero API cost).
        #
        # These SIX are deliberately container-local (Europe/London), NOT "UTC" —
        # do not "fix" them to match the UTC-pinned jobs above. Market sessions are
        # defined in local exchange time, which tracks DST; London and New York shift
        # within a fortnight of each other, so Europe/London holds a stable offset to
        # both year-round. Pinning these to UTC would drift them an hour twice a year,
        # i.e. it would CREATE the bug it looks like it's fixing. The UTC-pinned jobs
        # (HTF refresh 21:30, send_daily_summary 21:00) track the bot's accounting day
        # and IG's daily candle roll instead — broker clock, not market clock.
        # Verified in-container 2026-08-12: TZ=Europe/London, .at("07:00") -> 07:00
        # local, .at("07:00","UTC") -> 08:00 local. Raised as a suspected bug 3x.
        schedule.every().day.at("23:00").do(run_daily_screen)  # Asia/forex open
        schedule.every().day.at("03:00").do(run_daily_screen)  # Pre-London
        schedule.every().day.at("07:00").do(run_daily_screen)  # London open
        schedule.every().day.at("11:00").do(run_daily_screen)  # Pre-US
        schedule.every().day.at("15:00").do(run_daily_screen)  # US open
        schedule.every().day.at("19:00").do(run_daily_screen)  # Late US/evening
        # Frequent re-screen to catch intra-cycle surgers crossing the top-N cutoff
        # between the 4-hourly briefings (2026-06-12). Silent unless the active set
        # changes — streaming-only, no API cost, no Telegram/log spam on no-change.
        schedule.every(30).minutes.do(run_daily_screen, periodic=True)
        schedule.every().day.at("21:00", "UTC").do(send_daily_summary)
        schedule.every().day.at("22:00").do(_scheduled_prune_archive)  # Bound the durable archive (HDD-safe retention, default 365d)
        # Daily-trend (2026-09-09): LOCAL clock on purpose, like the screener jobs.
        # IG's Gold DAY bar rolls at 00:00 London and Gold's daily pause is
        # 22:00-23:00 London — broker events on the London clock, not UTC.
        # 22:30 Mon-Fri fetch+store; 23:15 Sun-Thu decide+trade after the reopen
        # (Sunday acts on Friday's stored bar); 07:15 catch-up, idempotent per bar.
        schedule.every().day.at("22:30").do(refresh_daily_trend_bars)
        # Retries for a 22:30 fetch that failed: they fetch only for a market whose
        # store is missing the expected bar, so a normal day costs no allowance.
        schedule.every().day.at("22:45").do(retry_daily_trend_bars)
        schedule.every().day.at("23:00").do(retry_daily_trend_bars)
        schedule.every().day.at("07:10").do(retry_daily_trend_bars, morning=True)
        schedule.every().day.at("23:15").do(run_daily_trend)
        schedule.every().day.at("07:15").do(run_daily_trend)
        # Pullback (2026-09-09, sweep 2): US cash close is 21:00 London year-round
        # (London and New York shift DST within a fortnight); IG's US index bets
        # trade to 22:00, so 21:05 decides and fills on today's session bar and
        # 21:35 retries anything the market refused. Idempotent per session date.
        schedule.every().day.at("21:05").do(run_pullback)
        schedule.every().day.at("21:35").do(run_pullback)

        logger.info(
            f"HTF trend refresh scheduled daily at {HTF_REFRESH_TIME} UTC "
            f"(next: {_htf_job.next_run}); staleness guard forces one at "
            f"{HTF_STALE_AFTER.total_seconds()/3600:.0f}h"
        )

        # Run scheduler in background
        def run_schedule():
            while running:
                schedule.run_pending()
                time.sleep(30)

        schedule_thread = threading.Thread(target=run_schedule, daemon=True)
        schedule_thread.start()

    else:
        # Fallback to polling mode (old behavior)
        logger.warning("Running in polling mode - API rate limits apply")

        import schedule
        from src.utils import is_market_open, get_market_type

        trading_config = load_trading_config()

        def polling_cycle():
            if not running or not telegram.trading_enabled:
                return

            logger.info("=" * 50)
            logger.info(f"Polling cycle started at {datetime.now()}")

            # Analysis logic from old main.py
            balance = client.get_balance()
            if not balance:
                return

            positions = client.get_positions()

            for market in MARKETS:
                market_type = get_market_type(market.epic)
                if not is_market_open(market_type):
                    continue

                rate_limiter.wait_if_needed()

                df = client.get_historical_prices(
                    market.epic,
                    resolution="MINUTE_5",
                    num_points=trading_config.price_data_points,
                )

                # Same history floor the streaming path applies before analyze()
                # (see the len(df) < 50 check on the candle path). Without it this
                # path could hand analyze() a frame shorter than the indicators'
                # warm-up, where ADX is still NaN and the ranging filter silently
                # passes. Polling is a real degraded state, not a hypothetical.
                if df is None or len(df) < 50:
                    continue

                market_info = client.get_market_info(market.epic)
                if not market_info or market_info.market_status != "TRADEABLE":
                    continue

                current_price = (market_info.bid + market_info.offer) / 2
                trade_signal = strategy.analyze(df, market, current_price)

                logger.info(
                    f"{market.name}: {trade_signal.signal.value} "
                    f"(confidence: {trade_signal.confidence:.0%})"
                )

            logger.info("Polling cycle completed")

        schedule.every(trading_config.check_interval).minutes.do(polling_cycle)
        schedule.every(6).hours.do(refresh_session)
        schedule.every().day.at("21:00", "UTC").do(send_daily_summary)

        # Run first cycle
        polling_cycle()

        def run_schedule():
            while running:
                schedule.run_pending()
                time.sleep(1)

        schedule_thread = threading.Thread(target=run_schedule, daemon=True)
        schedule_thread.start()

    # Keep running
    while running:
        await asyncio.sleep(1)

    # Cleanup
    logger.info("Shutting down...")
    if stream_service:
        stream_service.disconnect()
    await telegram.stop()
    client.logout()
    logger.info("Goodbye!")


def main():
    """Main entry point."""
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
