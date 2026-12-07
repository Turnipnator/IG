#!/bin/bash
# daily_check.sh
# Once-a-day run of the MECHANICAL half of /healthcheck, reported to Telegram.
# Runs on the HOST from cron, like watchdog.sh, and for the same reason.
#
# WHAT IT ADDS TO watchdog.sh
# ---------------------------
# watchdog.sh (every 10 min) answers "is the bot process alive". This answers
# the questions that until now were only asked when someone ran /healthcheck:
#
#   * do the broker and the journal agree on what is open
#   * is every TRADEABLE market receiving candles, cache and archive
#   * is the journal database intact
#   * allowance / bad-data events in the last 24h
#   * dependency pins and no credentials baked into the image
#   * is watchdog.sh itself still running (its heartbeat)
#   * host disk
#
# The first five run inside the container (scripts/daily_check_probe.py, piped
# over stdin); the last two are host-side.
#
# READ-ONLY and ALERT-ONLY. Nothing here restarts, trades or writes to the
# journal. What needs judgement — reading the log, performance, strategy
# config — stays in /healthcheck.
#
# ONE MESSAGE EVERY DAY, on purpose. watchdog.sh is edge-triggered because it
# runs 144 times a day; this runs once, so the daily "OK" line is the proof it
# ran. A morning with no message at all means THIS job is dead.
#
# Plain text, no parse_mode: market names and keys contain `_` and `/`, and a
# Markdown parse error makes Telegram reject the whole message — a failed
# alert that looks exactly like a quiet day.
#
# Install (host clock is CET/CEST, so 08:30 host = 07:30 Europe/London all year):
#   30 8 * * * /bin/bash /root/ig-bot/daily_check.sh >> /root/daily_check.log 2>&1

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOT_DIR="${DAILY_CHECK_BOT_DIR:-$SCRIPT_DIR}"
CONTAINER="${DAILY_CHECK_CONTAINER:-ig-trading-bot}"
PROBE="${DAILY_CHECK_PROBE:-$BOT_DIR/scripts/daily_check_probe.py}"
HEARTBEAT_FILE="${DAILY_CHECK_WATCHDOG_HEARTBEAT:-$BOT_DIR/data/.watchdog_heartbeat}"
RESULT_FILE="${DAILY_CHECK_RESULT_FILE:-$BOT_DIR/data/.daily_check_last}"
HEARTBEAT_MAX_MIN="${DAILY_CHECK_HEARTBEAT_MAX_MIN:-25}"   # cron is */10
DISK_MAX_PCT="${DAILY_CHECK_DISK_MAX_PCT:-90}"
PROBE_TIMEOUT="${DAILY_CHECK_PROBE_TIMEOUT:-300}"

NOW=$(date +%s)

mtime_of() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null; }

# Returns non-zero if the message was NOT delivered, so the caller can say so
# in the cron log — the one place a failed send is otherwise invisible.
notify() {
    local text="$1"
    if [ -n "${DAILY_CHECK_NOTIFY_FILE:-}" ]; then      # tests capture here
        printf '%s\n' "$text" >> "$DAILY_CHECK_NOTIFY_FILE"
        return 0
    fi
    [ -f "$BOT_DIR/.env" ] || return 1
    local token chat code
    token=$(grep -E '^TELEGRAM_BOT_TOKEN=' "$BOT_DIR/.env" | head -1 | cut -d= -f2- | tr -d '"'"'"'[:space:]')
    chat=$(grep -E '^TELEGRAM_CHAT_ID=' "$BOT_DIR/.env" | head -1 | cut -d= -f2- | tr -d '"'"'"'[:space:]')
    [ -n "$token" ] && [ -n "$chat" ] || return 1
    code=$(curl -s -m 15 -o /dev/null -w '%{http_code}' \
        "https://api.telegram.org/bot${token}/sendMessage" \
        --data-urlencode "chat_id=${chat}" \
        --data-urlencode "text=${text}") || return 1
    [ "$code" = "200" ]
}

KEYS=(); MSGS=(); PASSED=()
problem() { KEYS+=("$1"); MSGS+=("$2"); }
passed()  { PASSED+=("$1"); }

# ---------------------------------------------------------- container probe

run_probe() {
    if command -v timeout >/dev/null 2>&1; then
        timeout "$PROBE_TIMEOUT" docker exec -i -w /app "$CONTAINER" python3 - < "$PROBE" 2>&1
    else
        docker exec -i -w /app "$CONTAINER" python3 - < "$PROBE" 2>&1
    fi
}

if [ ! -f "$PROBE" ]; then
    problem "probe_missing" "$PROBE is missing, nothing inside the container was checked"
else
    probe_out=$(run_probe)
    probe_done=0
    while IFS=$'\t' read -r kind a b; do
        case "$kind" in
            OK)      [ -n "$b" ] && passed "$a: $b" ;;
            PROBLEM) [ -n "$a" ] && problem "$a" "$(printf '%s' "$b" | cut -c1-400)" ;;
            DONE)    probe_done=1 ;;
        esac
    done <<< "$probe_out"
    if [ "$probe_done" -eq 0 ]; then
        # No DONE line: the container is down, python crashed, or the timeout
        # fired. Whatever was reported before that still stands; this says the
        # rest was never checked.
        last=$(printf '%s' "$probe_out" | grep -v '^$' | tail -1 | cut -c1-200)
        problem "probe_incomplete" "the in-container checks did not finish. Last output: ${last:-none}"
    fi
fi

# --------------------------------------------------------------- host checks

hb_m=$(mtime_of "$HEARTBEAT_FILE")
if [ -z "$hb_m" ]; then
    problem "watchdog_dead" "watchdog heartbeat file is missing, watchdog.sh is not running"
else
    hb_age=$(( (NOW - hb_m) / 60 ))
    if [ "$hb_age" -gt "$HEARTBEAT_MAX_MIN" ]; then
        problem "watchdog_dead" "watchdog.sh last ran ${hb_age} min ago (cron is every 10), check crontab"
    else
        passed "watchdog ran ${hb_age} min ago"
    fi
fi

disk_pct=$(df -P "$BOT_DIR" 2>/dev/null | awk 'NR==2 {gsub("%","",$5); print $5}')
case "$disk_pct" in
    ''|*[!0-9]*) problem "disk_unknown" "could not read disk usage for $BOT_DIR" ;;
    *)  if [ "$disk_pct" -ge "$DISK_MAX_PCT" ]; then
            problem "disk_full" "disk is ${disk_pct}% full (limit ${DISK_MAX_PCT}%)"
        else
            passed "disk ${disk_pct}%"
        fi ;;
esac

# -------------------------------------------------------------------- report

join_passed() {
    local out="" p
    for p in ${PASSED[@]+"${PASSED[@]}"}; do out="${out:+$out · }$p"; done
    printf '%s' "$out"
}

stamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
if [ "${#KEYS[@]}" -eq 0 ]; then
    text="✅ IG daily check OK: $(join_passed)"
    verdict="ok"
else
    text="⚠️ IG daily check: ${#KEYS[@]} problem(s)"
    for i in "${!KEYS[@]}"; do
        text="${text}"$'\n'"• ${KEYS[$i]}: ${MSGS[$i]}"
    done
    [ "${#PASSED[@]}" -gt 0 ] && text="${text}"$'\n'"Passed: $(join_passed)"
    verdict="${#KEYS[@]} problem(s): $(printf '%s,' "${KEYS[@]}" | sed 's/,$//')"
fi
# Telegram rejects anything over 4096 characters outright.
text="${text:0:3800}"

sent="sent"
notify "$text" || sent="TELEGRAM SEND FAILED"

mkdir -p "$(dirname "$RESULT_FILE")"
printf '%s %s [%s]\n' "$stamp" "$verdict" "$sent" > "$RESULT_FILE"
printf '%s %s [%s]\n' "$stamp" "$verdict" "$sent"      # cron log line

[ "$sent" = "sent" ] || exit 2
[ "${#KEYS[@]}" -eq 0 ] && exit 0 || exit 1
