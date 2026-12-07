"""Tests for daily_check.sh and scripts/daily_check_probe.py.

The host script is driven for real with `docker` and `df` stubbed onto PATH
(the same approach as test_watchdog.py); the probe's decisions are pure
functions and are tested directly. The probe's I/O — the IG login, the files
under /app — is NOT exercised here; that half is proven by running it against
the live container.

Two properties matter more than "does it detect X":
  * it sends exactly ONE message every run, healthy or not — the daily OK line
    is the proof the job ran, so a silent run is itself the failure;
  * a check that could not run is reported, never counted as a pass.
"""

import os
import pathlib
import shutil
import subprocess
import tempfile
import textwrap
import time
import unittest
from datetime import datetime, timedelta

from scripts import daily_check_probe as probe

REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO / "daily_check.sh"

HEALTHY_PROBE = (
    "2026-12-07 07:30:01 | INFO | src.client | login | Successfully logged in\n"
    "OK\tpositions\t1 open, journal agrees\n"
    "OK\tjournal\t379 trades, integrity ok\n"
    "OK\tfeed\t12/13 markets fresh, 1 closed\n"
    "OK\tlogs\tno allowance or bad-data events in 24h\n"
    "OK\timage\tpins match the lock\n"
    "DONE\n"
)


@unittest.skipUnless(SCRIPT.exists(), "daily_check.sh not present")
class DailyCheckScript(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        for d in ("bin", "data", "scripts"):
            (self.tmp / d).mkdir()
        (self.tmp / "scripts" / "daily_check_probe.py").write_text("# stub\n")
        self.heartbeat = self.tmp / "data" / ".watchdog_heartbeat"
        self.heartbeat.write_text("2026-12-07T07:20:02Z ok\n")
        self.notify_file = self.tmp / "notifications.txt"
        self.result = self.tmp / "data" / ".daily_check_last"

    def _stub(self, name, body):
        p = self.tmp / "bin" / name
        p.write_text("#!/bin/bash\n" + textwrap.dedent(body))
        p.chmod(0o755)

    def run_check(self, probe_out=HEALTHY_PROBE, probe_exit=0, disk=54, **env_over):
        (self.tmp / "probe_out.txt").write_text(probe_out)
        # Answers ONLY the exact call the script makes; anything else fails, so
        # a changed invocation cannot pass by accident. It also proves the probe
        # really is piped in on stdin.
        self._stub("docker", f"""
            case "$*" in
              "exec -i -w /app ig-trading-bot python3 -")
                 cat > "{self.tmp}/probe_stdin.txt"
                 cat "{self.tmp}/probe_out.txt"; exit {probe_exit} ;;
              *) echo "unexpected docker call: $*" >&2; exit 64 ;;
            esac
        """)
        self._stub("df", f"""
            echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
            echo "/dev/sda1 151263856 81179792 70067680 {disk}% /"
        """)
        env = dict(os.environ)
        env["PATH"] = f"{self.tmp / 'bin'}:{env['PATH']}"
        env.update({
            "DAILY_CHECK_BOT_DIR": str(self.tmp),
            "DAILY_CHECK_NOTIFY_FILE": str(self.notify_file),
        })
        env.update({f"DAILY_CHECK_{k.upper()}": str(v) for k, v in env_over.items()})
        before = self.notify_file.read_text() if self.notify_file.exists() else ""
        self.proc = subprocess.run(["/bin/bash", str(SCRIPT)], env=env,
                                   capture_output=True, text=True, check=False)
        after = self.notify_file.read_text() if self.notify_file.exists() else ""
        return after[len(before):]


class TestHealthyRun(DailyCheckScript):
    def test_sends_exactly_one_ok_line(self):
        msg = self.run_check()
        self.assertEqual(len(msg.strip().splitlines()), 1, msg)
        self.assertTrue(msg.startswith("✅ IG daily check OK"), msg)
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)

    def test_ok_line_names_every_check_that_passed(self):
        msg = self.run_check()
        for part in ("positions: 1 open, journal agrees", "journal: 379 trades",
                     "feed: 12/13 markets fresh", "logs:", "image:",
                     "watchdog ran 0 min ago", "disk 54%"):
            self.assertIn(part, msg)

    def test_every_run_sends_a_message(self):
        # NOT edge-triggered, unlike watchdog.sh: silence must mean "job dead".
        self.assertTrue(self.run_check())
        self.assertTrue(self.run_check())

    def test_probe_is_piped_in_on_stdin(self):
        self.run_check()
        self.assertEqual((self.tmp / "probe_stdin.txt").read_text(), "# stub\n")

    def test_result_file_records_the_verdict(self):
        self.run_check()
        self.assertRegex(self.result.read_text(), r"^\d{4}-\d\d-\d\dT[\d:]+Z ok \[sent\]\n$")

    def test_client_log_noise_is_ignored(self):
        noisy = "PROBLEMATIC line that is not a record\nWARNING | PROBLEM in text\n" + HEALTHY_PROBE
        self.assertTrue(self.run_check(probe_out=noisy).startswith("✅"))


class TestProblems(DailyCheckScript):
    def test_probe_problem_is_reported_with_its_key(self):
        out = HEALTHY_PROBE.replace(
            "OK\tpositions\t1 open, journal agrees\n",
            "PROBLEM\tjournal_orphan\tjournal rows open with NO broker position: #380 Gold\n")
        msg = self.run_check(probe_out=out)
        self.assertTrue(msg.startswith("⚠️ IG daily check: 1 problem(s)"), msg)
        self.assertIn("• journal_orphan: journal rows open with NO broker position: #380 Gold", msg)
        self.assertIn("Passed: journal: 379 trades", msg)
        self.assertEqual(self.proc.returncode, 1)
        self.assertIn("1 problem(s): journal_orphan", self.result.read_text())

    def test_several_problems_are_all_listed(self):
        out = "PROBLEM\tfeed_stale\tGold\nPROBLEM\tlog_events\tx\nDONE\n"
        msg = self.run_check(probe_out=out, disk=95)
        self.assertIn("3 problem(s)", msg)
        for key in ("feed_stale", "log_events", "disk_full"):
            self.assertIn(f"• {key}:", msg)

    def test_probe_that_never_finishes_is_a_problem(self):
        # Container down / python crashed / timeout: no DONE line.
        msg = self.run_check(probe_out="Error response from daemon: No such container\n",
                             probe_exit=1)
        self.assertIn("• probe_incomplete:", msg)
        self.assertIn("No such container", msg)

    def test_partial_probe_keeps_what_it_found_and_flags_the_rest(self):
        out = "OK\tpositions\t0 open, journal agrees\nTraceback (most recent call last):\n"
        msg = self.run_check(probe_out=out, probe_exit=1)
        self.assertIn("• probe_incomplete:", msg)
        self.assertIn("Passed: positions: 0 open", msg)

    def test_empty_probe_output_is_a_problem(self):
        self.assertIn("probe_incomplete", self.run_check(probe_out=""))

    def test_missing_probe_file_is_a_problem(self):
        (self.tmp / "scripts" / "daily_check_probe.py").unlink()
        self.assertIn("• probe_missing:", self.run_check())

    def test_stale_watchdog_heartbeat(self):
        old = time.time() - 40 * 60
        os.utime(self.heartbeat, (old, old))
        msg = self.run_check()
        self.assertIn("• watchdog_dead: watchdog.sh last ran 40 min ago", msg)

    def test_missing_watchdog_heartbeat(self):
        self.heartbeat.unlink()
        self.assertIn("• watchdog_dead:", self.run_check())

    def test_heartbeat_just_inside_the_limit_is_fine(self):
        old = time.time() - 24 * 60
        os.utime(self.heartbeat, (old, old))
        self.assertTrue(self.run_check().startswith("✅"))

    def test_disk_at_the_limit(self):
        self.assertIn("• disk_full: disk is 90% full", self.run_check(disk=90))
        self.assertTrue(self.run_check(disk=89).startswith("✅"))

    def test_unreadable_disk_usage_is_a_problem_not_a_pass(self):
        msg = self.run_check(disk="")
        self.assertIn("• disk_unknown:", msg)

    def test_message_stays_under_telegrams_limit(self):
        out = "".join(f"PROBLEM\tk{i}\t{'x' * 900}\n" for i in range(20)) + "DONE\n"
        self.assertLess(len(self.run_check(probe_out=out)), 4096)


class TestSendFailure(DailyCheckScript):
    def test_undelivered_message_is_recorded_and_exits_2(self):
        # No capture file and no .env: the send cannot happen.
        (self.tmp / "probe_out.txt").write_text(HEALTHY_PROBE)
        self.run_check()
        env = dict(os.environ)
        env["PATH"] = f"{self.tmp / 'bin'}:{env['PATH']}"
        env["DAILY_CHECK_BOT_DIR"] = str(self.tmp)
        env.pop("DAILY_CHECK_NOTIFY_FILE", None)
        p = subprocess.run(["/bin/bash", str(SCRIPT)], env=env, capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("TELEGRAM SEND FAILED", p.stdout)
        self.assertIn("TELEGRAM SEND FAILED", self.result.read_text())


# ------------------------------------------------------------------- probe

class TestJournalVsBroker(unittest.TestCase):
    def test_agreement(self):
        self.assertEqual(probe.journal_vs_broker(["D1"], [(7, "Gold", "D1")]), ([], []))
        self.assertEqual(probe.journal_vs_broker([], []), ([], []))

    def test_journal_row_the_broker_does_not_hold(self):
        j, b = probe.journal_vs_broker([], [(7, "Gold", "D1")])
        self.assertEqual((j, b), ([(7, "Gold", "D1")], []))

    def test_broker_position_with_no_journal_row(self):
        self.assertEqual(probe.journal_vs_broker(["D9"], []), ([], ["D9"]))

    def test_both_at_once(self):
        j, b = probe.journal_vs_broker(["D2"], [(7, "Gold", "D1")])
        self.assertEqual((j, b), ([(7, "Gold", "D1")], ["D2"]))

    def test_null_deal_id_never_matches(self):
        j, _ = probe.journal_vs_broker(["D1"], [(8, "S&P 500", None)])
        self.assertEqual(j, [(8, "S&P 500", None)])


class TestCandleAges(unittest.TestCase):
    NOW = datetime(2026, 12, 7, 13, 20)
    MARKETS = [("G", "Gold", 5), ("E", "EUR/USD", 60), ("A", "AI Index", 5), ("N", "New", 5)]

    def cache(self):
        c = lambda ts: [{"timestamp": ts}]  # noqa: E731
        return {
            "G": {"candle_interval": 5, "candles": c("2026-12-07T13:10:00")},
            "E": {"candle_interval": 60, "candles": c("2026-12-07T12:00:00")},
            "A": {"candle_interval": 5, "candles": c("2026-12-04T22:00:00")},
        }

    def test_live_readings_from_2026_12_07_are_fresh(self):
        # Gold 10 min, and a 60-min market reading 80 min: both healthy.
        ages = probe.candle_ages(self.cache(), self.MARKETS, self.NOW)
        self.assertFalse(probe.is_stale(*ages["G"][1:]))
        self.assertFalse(probe.is_stale(*ages["E"][1:]))
        self.assertAlmostEqual(ages["E"][1], 80)

    def test_weekend_old_market_is_stale(self):
        ages = probe.candle_ages(self.cache(), self.MARKETS, self.NOW)
        self.assertTrue(probe.is_stale(*ages["A"][1:]))

    def test_market_absent_from_the_cache_is_stale_not_skipped(self):
        ages = probe.candle_ages(self.cache(), self.MARKETS, self.NOW)
        self.assertIsNone(ages["N"][1])
        self.assertTrue(probe.is_stale(*ages["N"][1:]))

    def test_limit_scales_with_the_candle_interval(self):
        self.assertEqual(probe.stale_limit(5), 40)
        self.assertEqual(probe.stale_limit(60), 150)

    def test_cache_interval_wins_over_config(self):
        # The cache records what was actually streamed.
        ages = probe.candle_ages({"G": {"candle_interval": 60, "candles": []}},
                                 [("G", "Gold", 5)], self.NOW)
        self.assertEqual(ages["G"][2], 150)

    def test_legacy_list_shaped_entry(self):
        ages = probe.candle_ages({"G": [{"timestamp": "2026-12-07T13:10:00"}]},
                                 [("G", "Gold", 5)], self.NOW)
        self.assertAlmostEqual(ages["G"][1], 10)


class TestLogEvents(unittest.TestCase):
    CUTOFF = datetime(2026, 12, 6, 7, 30)

    def line(self, stamp, text):
        return f"{stamp} | ERROR    | src.client | x | {text}\n"

    def test_only_the_last_24h_counts(self):
        lines = [
            self.line("2026-12-05 09:00:00", "exceeded-account-historical-data-allowance"),
            self.line("2026-12-06 07:29:59", "exceeded-account-historical-data-allowance"),
            self.line("2026-12-06 07:30:00", "exceeded-account-historical-data-allowance"),
        ]
        counts = probe.count_log_events(lines, self.CUTOFF)
        self.assertEqual(counts["historical_allowance"], 1)
        self.assertEqual(len(probe.log_event_problems(counts)), 1)

    def test_background_rate_stays_quiet(self):
        lines = [self.line("2026-12-06 10:00:00", "exceeded-api-key-allowance")] * 2 + \
                [self.line("2026-12-06 11:00:00", "[Gold] Rejected outlier tick: 1.0")] * 9
        self.assertEqual(probe.log_event_problems(probe.count_log_events(lines, self.CUTOFF)), [])

    def test_thresholds(self):
        lines = [self.line("2026-12-06 10:00:00", "exceeded-api-key-allowance")] * 3
        self.assertEqual(len(probe.log_event_problems(probe.count_log_events(lines, self.CUTOFF))), 1)

    def test_unstamped_continuation_lines_are_skipped(self):
        lines = ["Traceback (most recent call last):\n",
                 "  Corrupted indicator data in a traceback\n", "\n"]
        self.assertEqual(probe.count_log_events(lines, self.CUTOFF)["corrupted_indicators"], 0)


class TestLockMismatches(unittest.TestCase):
    LOCK = "# header\nnumpy==2.5.2\npandas==3.0.5  # pinned\nrequests==2.32.0\n"

    def test_match(self):
        self.assertEqual(probe.lock_mismatches(self.LOCK, {"pandas": "3.0.5", "numpy": "2.5.2"}), [])

    def test_drift(self):
        out = probe.lock_mismatches(self.LOCK, {"pandas": "3.0.4", "numpy": "2.5.2"})
        self.assertEqual(out, ["pandas 3.0.4 installed, lock pins 3.0.5"])

    def test_unpinned_package_is_reported(self):
        self.assertEqual(len(probe.lock_mismatches("requests==2.32.0\n",
                                                   {"pandas": "3.0.5", "numpy": "2.5.2"})), 2)

    def test_the_real_lock_pins_both(self):
        text = (REPO / "requirements.lock.txt").read_text()
        self.assertFalse([m for m in probe.lock_mismatches(text, {}) if "not pinned" in m])


class TestProbeIsReadOnly(unittest.TestCase):
    def test_no_order_or_write_calls(self):
        code = (REPO / "scripts" / "daily_check_probe.py").read_text()
        for banned in ("open_position(", "close_position(", "amend_", "update_position",
                       ".post(", ".put(", ".delete(", "INSERT", "UPDATE ", "DELETE ",
                       "write_text", '"w"'):
            # assertFalse, not assertNotIn: the latter dumps the whole file on failure.
            self.assertFalse(banned in code, f"probe must stay read-only: found {banned!r}")
        self.assertIn("mode=ro", code)


if __name__ == "__main__":
    unittest.main()
