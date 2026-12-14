# Research: Underperforming Markets Investigation

## Question
The journal shows 3 markets (Spot Silver, Germany 40, Gold) as the largest
live losers. Which need fixing, and what's the right fix?

(US Russell 2000 added to the batch since it shares the same recent
ADX-30 revert as Germany 40.)

## Per-market summary

### Spot Silver — already disabled
- 2 live losses totalling -£71.04 (single bad day on 2026-03-11).
- Already removed from config (commit `0a8b952`). No further action.

### Germany 40 — RAISE ADX 30 → 35
**Live**: 7 trades, 43% WR, **-£46.90** (avg loss -£13.35 vs avg win +£2.17).

**60d backtest, 5m candles, HTF aligned:**

| Config            | Trades | WinRate | P&L%   | PF   |
|-------------------|-------:|--------:|-------:|-----:|
| Current (ADX 30)  |     17 |   47.1% | -0.06% | 0.96 |
| **ADX 35**        |    **8** | **62.5%** | **+0.30%** | **1.87** |
| ADX 40            |      6 |   66.7% | +0.22% | 1.81 |
| ADX 35 + 1.0× stop|      8 |   62.5% | +0.30% | 1.87 |
| ADX 35 + 2.0× stop|      8 |   62.5% | +0.30% | 1.87 |

Stop multiplier is irrelevant — 5m DAX ATR ≈ 12-15pt and the min-stop floor
of 25pt dominates. The lever is ADX threshold. ADX 40 over-filters.

**Confidence: HIGH.** Clean signal across all variants tested.

### US Russell 2000 — MARGINAL CASE
**Live**: 13 trades, 38% WR, **-£11.50** (mostly MACD exits, fast).

**60d backtest:**

| Config           | Trades | WinRate | P&L%   | PF   |
|------------------|-------:|--------:|-------:|-----:|
| Current (ADX 30) |      9 |   33.3% | -0.22% | 0.71 |
| ADX 35           |      5 |   40.0% | -0.19% | 0.69 |
| ADX 40           |      2 |   50.0% | -0.16% | 0.50 |

**Every config is negative.** Russell on 5m doesn't have a clean edge with
this strategy. Marginal improvements only.

Options:
1. Move to ADX 35 anyway — slightly better and halves trade count (less risk).
2. Disable until we find a real edge (slower timeframe? mean-reversion?).
3. Status quo — bleeding is small (-£11/57d), low priority.

**Confidence: MEDIUM** that ADX 35 helps; **HIGH** that Russell is the
weakest market in the universe and may need a fundamental rethink.

### Gold — DO NOT TOUCH
**Live overall**: 30 trades, 43% WR, -£23.86. But split by era:

| Era                            | Trades | WinRate | P&L     |
|--------------------------------|-------:|--------:|--------:|
| Pre-tightening (before Apr 7)  |     18 |   27.8% | **-£94.29** |
| Post-tightening (Apr 7+)       |     12 |   66.7% | **+£70.43** |

The 2026-04-07 commit (`1b18cc2`: stop 1.5×, ADX 35, R:R 3.0) flipped Gold
from severe bleed to clear winner. Live evidence agrees with backtest.

**60d backtest of current Gold profile: +6.00% PF 1.78** — large positive,
strategy is working.

Backtest hints that ADX 30 (+8.16%) and R:R 4.0 (+7.47%) might be
marginally better, but post-tightening live is only 12 trades. Premature
to re-tune. Let it run another 30+ trades before considering.

**Confidence: HIGH** on "leave alone for now."

## Recommendations
1. **Germany 40**: ADX 30 → 35 (HIGH confidence)
2. **US Russell 2000**: ADX 30 → 35 (MEDIUM confidence — marginal but cuts
   trade count, reduces drawdown exposure)
3. **Gold**: status quo — recent tightening is paying off
4. **Spot Silver**: no action — already disabled

Cleanest implementation: add a new `"indices_adx35"` strategy profile
between `"indices"` (ADX 30) and `"indices_selective"` (ADX 40), point
Germany 40 + Russell 2000 at it.

## Self-critique
- 60d is the max yfinance allows for 5m. Single window — no walk-forward.
- Yahoo `^GDAXI` is cash DAX; live IG epic `IX.D.DAX.DAILY.IP` is the
  daily-rolling future. They diverge slightly especially overnight.
- Russell 2000 backtest used `^RUT` cash; IG's `IX.D.RUSSELL.DAILY.IP` is
  the daily future. Same caveat.
- Backtest doesn't model BE/ATR-trail/pullback filter or live spread, so
  P&L numbers are upper bounds for entry-quality only.
- Germany 40 live sample (7 trades) is too small to be confident the live
  -£47 is signal vs noise. ADX 35 fix targets the entry quality, which is
  the upstream lever regardless.

## Open questions / next actions
- After 30 days of ADX 35 data on DAX/Russell, re-evaluate.
- Russell 2000 may need a structural rethink (15m candles? different
  strategy entirely?). Out of scope this turn.
- Gold post-tightening sample is still small (12 trades). Watch for
  another 30-50 trades before considering R:R 4 or ADX 30 tweaks.

---

# 2026-06-22 — Breakout strategy for non-forex EPICs + screener expansion?

## Question (decomposed)
Q1. Add a runtime momentum↔breakout strategy toggle to index/commodity EPICs
    (like /forex), switchable by the user on macro news / discretionary info.
    Feasible? Worth it?
Q2. Should we add more instruments to the screener universe?

## Hypotheses (Q1)
H1. A discretionary macro toggle adds edge (flip to breakout ahead of a known
    catalyst to catch the directional move).
H2. It adds operational risk + unbacktestable human calls; index momentum book
    already captures trends, so switching is net-negative/noise.
H3. A structural breakout edge may exist on SOME index/commodity EPICs (worth
    finding with data), but the macro-NEWS-EVENT trigger specifically is wrong.

## Evidence / reasoning
- Plumbing is feasible (HIGH): /forex toggle pattern + breakout.py (EPIC-keyed)
  + _execute_breakout_entry/_update_breakout_trail exist; exit routing already
  keys on breakout_deals (deal-id set), not sector, so mixed per-position
  strategy already works. A /strategy <mkt> momentum|breakout generalization is
  a moderate, well-understood refactor.
- Index momentum ALREADY WORKS (HIGH): unlike forex (momentum net-losing →
  breakout was a rescue), the index book is profitable (Wall St/NASDAQ/FTSE/Gold
  lead). So breakout here is a speculative ALTERNATIVE, not a hole-filler → bar
  is "beat or complement what works," much higher.
- Macro-NEWS-EVENT trigger is the weakest version (HIGH): breakouts INTO
  high-impact news = spike-and-reverse, slippage, gap-through-stop. Momentum
  path HAS a calendar/news block; the breakout path explicitly does NOT (logged
  open follow-up). "Flip to breakout for the CPI print" asks the system to do
  the one thing it's least protected against.
- Discretionary switching cuts against the validated discipline (MEDIUM-HIGH):
  backtest-first / observational-then-enforce / per-EPIC / "stop tuning". A
  human macro toggle is unbacktestable by construction → can't be validated →
  must never run real size on a hunch.
- Cheap first step is DATA not CODE: Donchian breakout can be backtested on
  every index/commodity EPIC at ZERO IG cost (Yahoo + candle archive). Same
  playbook as forex (walk-forward → only GBP/USD survived). Owe the indices the
  same test before believing in it.

## Confidence
- Toggle technically feasible: HIGH
- Macro-news-EVENT breakout risky without a news block first: HIGH
- Index momentum already works → breakout bar is high: HIGH
- Whether a structural breakout edge exists on indices: LOW / UNKNOWN (the gap)
- Q2 add-for-breadth not worth it: MEDIUM-HIGH (just culled 17→15; per-EPIC
  profitability principle; correlated indices add cluster risk)

## Most supported
H3 + H2. Build NOTHING discretionary yet. First run a zero-cost breakout sweep
across the index/commodity EPICs (does the edge exist, on which, vs momentum).
Only if an EPIC shows a robust walk-forward breakout edge, consider a toggle —
as a REGIME tool, not a news-event tool, and only after the breakout path gets
a news block. Reframe of "react to macro news": higher-value/lower-risk =
(a) the existing calendar/news block (pause around events) + (b) a discretionary
per-market direction-bias toggle (extend allowed_direction) to inject a macro
view, both backtestable-ish and aligned with existing machinery.

## Q2 (screener instruments)
- Universe just CULLED 17→15 on per-EPIC profitability. Adding for breadth cuts
  against that. New EPICs must (a) be SPREADBET-streaming-compatible (CC.D.*
  "Invalid account type" lesson) and (b) earn the slot via Yahoo backtest first.
- Edge concentrates in a few less-efficient indices; correlated additions mostly
  add cluster risk (cluster-filter exists for FTSE/WallSt/S&P co-movement).
- AI Index sweep (first-ever, off harvested archive) already on the 06-26 agenda
  — that's the live "new instrument" evaluation. Don't add breadth blindly.

## Next actions
- [ ] Run scripts/backtest_breakout_*.py-style Donchian sweep over index/
      commodity EPICs (Yahoo, zero IG cost): N/stop/HTF grid + walk-forward +
      cost (DFB spread). Compare PF/WR vs the live momentum profile per EPIC.
- [ ] Fold the result into the 2026-06-26 two-week review alongside AI Index.
- [ ] If building any toggle later: add the news/calendar block to the breakout
      path FIRST (shared open follow-up from the forex breakout work).

## UPDATE 2026-06-22 — sweep written + first run (scripts/backtest_breakout_indices_commodities.py)
Script done, validated, ZERO IG cost (Yahoo 1h/730d). First-run headline (LOW-MED
confidence — Yahoo cash != IG DFB, ~2yr only, thin quarter windows):
- ONLY survivor of the strict sign-consistency gate: **S&P 500 N=20 long-only**
  (full +14.45% PF1.45; +ve in all 4 quarters). Notably the EPIC already capped
  long-only live — breakout agrees with momentum's read there.
- ROBUST cross-market pattern (HIGH within-sample): on EVERY index, **longs make
  money, shorts lose** at every N (e.g. NASDAQ N55 longs +19.6%/PF2.39 vs shorts
  -15.1%/PF0.37; Wall St, FTSE same shape). Breakout SHORTS on indices are a
  structural loser — mirrors the live long-bias culls (S&P/FTSE BUY-only).
- Commodities poor: Gold/Crude weak, **Cocoa catastrophic** (N20 -197%); no
  commodity is sign-consistent.
- Q3 (a chop regime) is red across most indices even where the full period is green
  → confirms breakout's regime-fragility; the strict gate correctly fails those.
- Japan 225 / Hong Kong HS50 auto-skipped (Yahoo 1h thin) → run off the candle
  archive for the review, same as AI Index (no Yahoo).
TAKEAWAY (provisional): breakout does NOT broadly beat the momentum book on indices;
at best it's a LONG-ONLY tool on a couple of EPICs, and momentum already captures
those. Not worth a discretionary toggle on current evidence — but finish the archive
legs (N225/HSI/AI) + a head-to-head vs live momentum PF at the 06-26 review before
concluding. Shorts-lose is the cleanest takeaway and is already how we trade live.

---

## 2026-06-23 — Gold IG-long-loss vs Oanda-short-win (same time)

**Question:** 3 losers today (Crude −£13.04, FTSE −£3.20, Gold −£14.40, all small, ranging session). User: Oanda gold bot SHORTED and won ~same time IG went LONG and lost. Anything missing with IG on Gold?

**Gold trade facts (from live logs + journal):**
- 11:40 BUY signal 77% (ADX 39.4, RSI 59, HTF=BULLISH). Pullback armed → 11:50 retrace reached, entered @4124.4 (~4pt BETTER than 4128.7 signal candle). Stop 7.27pt (1.5xATR, ATR~4.85). 12:02 stopped −£14.40 (12 min).
- ADX trace: 28–30 ALL morning, single-candle spike to 39.6 @11:38, fired @11:40, collapsed back to 33.7 @12:00 → 27 by 12:40. Bought a one-candle ADX poke at the leg-exhaustion peak in an otherwise RANGING session.

**Hypotheses / confidence:**
- H1 entry-timing (Oanda fills better): REFUTED — pullback fix gave us the better fill. Timing wasn't the problem.
- H2 timeframe selectivity: MOST SUPPORTED (MED-HIGH). IG Gold = 5m signals; Oanda = H1 + 2h cooldown. 5m frame catches false trend-pokes an H1 frame never sees.
- H3 Oanda short-bias (20/21 shorts 79%WR): MEDIUM but regime-dependent — May investigation found IG Gold shorts lost MORE historically (−£40 vs −£14 longs). Not a clean "short gold" rule. Daily-HTF gate forced IG long today.
- H4 one-trade noise: HIGH that today was a ranging whipsaw; LOW that one stop is signal.

**Conclusion:** No bug. Pullback fix working (better fill). Real gap = TIMEFRAME: Gold on 5m nibbles marginal trend signals at leg-exhaustion (ADX peak→decay); Oanda's H1+cooldown sidesteps the class. Pullback fixes FILLS not SIDE.

**Next (06-26 review, zero IG cost):**
1. ADX-rising / N-consecutive-≥35 gate on Gold (would've skipped today's spike) — leg-exhaustion thesis applied to Gold. NB book-wide ADX didn't separate winners (38.3 vs 38.4) — test on Gold specifically.
2. Slower Gold signal frame (15m/1h) to match Oanda selectivity — bigger lever, backtest properly off candle archive.
Do NOT change Gold off one trade. Links: project-gold-oanda-comparison, project-leg-filter-exhaustion.

---

## 2026-06-25 — Crude Oil: why it bleeds live (PF 0.38) — exit retune vs disable

**Question:** Live `crude` is a chronic loser (all-time n=12 PF 0.38 net −£49.55; since 06-20 n=5 PF 0.05 net −£62.59), with the "MACD histogram positive 3 candles" exit alone = −£45.6. Is the exit too twitchy (retune) or is there no real edge (disable)?

**Method:** `scripts/backtest_crude_exit.py` — Yahoo CL=F 5m, 58d (10,941 bars, n=318–356). Entry held FIXED = faithful live crude (EMA9/21/50 align + RSI7 band + ADX≥30 + 0.3% pullback + 1h-HTF gate + MACD pre-check; stop 1.0×ATR, 2.0R limit). Only the EXIT swapped: macd3 (LIVE) / macd5 / donch10 / donch20 / atrtrail1.5 / atrtrail2.5. Then a spread-cost sweep (1 IG pt = $0.01 on CL=F; ATR median $0.246 ≈ 24.6 IG pts, matches live journal ATR 20–35).

**Hypotheses & confidence:**
- **H1 — exit too twitchy (MACD-3 bails on noise):** SUPPORTED but INSUFFICIENT (MEDIUM→HIGH). macd5 beats macd3 at every cost level (frictionless PF 1.24 vs 1.11; +21.5R vs +10R) — less-sensitive exit genuinely helps. But it does NOT lift the strategy above costs.
- **H2 — stop too tight:** REFUTED-ish. atrtrail/donch "let-winners-run" variants (avgWin ~2R) don't beat macd5 net and die to costs the same way.
- **H3 — no real edge / too thin to clear IG spread:** CONFIRMED, HIGH. Frictionless edge is only ~0.03–0.07R/trade. Spread sweep:
  - macd3 (LIVE): PF 1.11 → **0.72** @3pt → **0.54** @5pt → 0.41 @7pt
  - macd5 (best): PF 1.24 → **0.85** @3pt → **0.67** @5pt → 0.53 @7pt
  IG Crude DFB spread ~2.8–6 pts. At a realistic ~5pt, even the BEST exit is PF 0.67 and LIVE macd3 is PF 0.54 — **the live PF 0.38 sits squarely in the 5–7pt-spread+slippage band.** The backtest REPRODUCES the live bleed from costs alone.

**Self-critique:** Yahoo CL=F (continuous front-month, mid-price) ≠ IG Crude DFB (real spread, financing on holds, different contract). Flat per-trade points deduction ignores variable spread + slippage + overnight financing on multi-bar holds → my cost model is if anything OPTIMISTIC. 58d/one regime, but agrees with live across two independent samples (live n=12 vs backtest n=356). Did not replicate the live BE+trail exactly; the trail-style variants approximate it and also fail on costs.

**Conclusion (most-supported):** Crude has **no edge that survives IG's spread** — it's the Cocoa / Germany-40 pattern (thin Yahoo-cash edge eaten by live costs). A better exit (macd5) is real but cosmetic; it does not clear costs. **Recommend DISABLE Crude** (bench like Germany 40, keep profile commented for re-enable), NOT retune. Retuning the exit is rearranging deck chairs on a sub-marginal entry.

**Next:** await user nod to disable. If kept, the only thing worth live-testing is macd5 — but expect it to still bleed. Re-validate on the IG-native candle archive once Crude has enough harvested history (Yahoo-independent check).

---

## 2026-06-25 — Forex breakout expansion: which other pairs clear the bar? (answer: none)

**Question:** We run Donchian breakout on EUR/USD + GBP/USD only. Are there other liquid majors worth adding?

**Method:** Two-gate, Yahoo-only, ZERO IG cost.
1. `scripts/backtest_forex_breakout_candidates.py` — 11 pairs through the LIVE breakout config (N55, 2.0×ATR, HTF-filtered, Donchian-trail) + spread-cost sweep (0 / realistic IG spread / 2×). Incumbents as references, USD/JPY as negative control.
2. `scripts/backtest_forex_breakout_walkforward.py` — survivors across full/halves/quarters of 730d + 3-pip cost, looking for SIGN CONSISTENCY (the gate that killed USD/JPY).

**Gate 1 (single 365d window) results:** AUD/USD ✅ (PF 1.45 after spread, R:R 3.52 — best of basket, beat GBP/USD), AUD/JPY ✅ (PF 1.15, fragile). All others FAIL after spread: USD/CAD 0.66, NZD/USD 0.96, USD/CHF 0.88, EUR/GBP 0.57, EUR/JPY 0.83, GBP/JPY 0.44. Calibration caveat: EUR/USD (live winner) shows ❌ here (sim is Donchian-only, misses the RSI-extreme exit that banks EUR's live wins) → the sim is a CONSERVATIVE/noisy proxy; trust relative ranking + spread-robustness, not absolute levels.

**Gate 2 (walk-forward) — the decider — KILLS both candidates:**
- **AUD/USD: REJECTED.** Full 730d −12.27% PF 0.61; NEGATIVE in 3 of 4 quarters (Q2 −10.99% PF 0.16); only the recent half/Q4 positive. The 365d ✅ was a fluke that caught one good recent leg — the exact overfitting trap. HIGH confidence reject.
- **AUD/JPY: REJECTED.** Full breakeven (−0.12% PF 1.00), quarters alternate ✓✗✓✗, no sign-consistency.
- **Controls validate the method:** GBP/USD PASSES ALL 8 WINDOWS (full +8.41% PF 1.51, every quarter ✓ 1.24/2.21/1.31/1.14) = genuinely regime-stable. USD/JPY control FAILS (full −4.89%, 3/4 quarters ✗) = matches its −£93 live death. EUR/USD net-positive but weaker (full +4.76% PF 1.27, H2 + Q4 negative).

**Bonus — resolved the GBP/USD live-vs-sim contradiction.** Rolling-100 showed GBP/USD 0W/5L −£51 (looked like a losing breakout pair). Journal by era: **strat=breakout n=2 net −£2.79 (flat, and one was #199 closed by the restart bug we fixed today); strat=forex (RETIRED momentum) n=6 net −£42.64 (1W/5L)**. The −£51 is the dead momentum era, NOT breakout. GBP/USD breakout belongs (walk-forward robust); live sample just too small (n=2) to show it yet.

**Conclusion (HIGH confidence):** ADD NOTHING. Keep forex breakout at EUR/USD + GBP/USD. No major survives the walk-forward — AUD/USD (the scout's top pick) is a 2-year net loser that faked an edge on one window; everything else fails on spread alone. Process worked: the single-window scout tempted us toward AUD/USD, the walk-forward saved us from importing a −12% pair.

**Next:** none for deployment. Re-scout only if (a) we later stream a candidate to build IG-native archive data for a Yahoo-independent check, or (b) far more breakout-era live samples accumulate on the two incumbents to confirm forward. New harnesses: `backtest_forex_breakout_candidates.py` (+ AUD legs added to `backtest_forex_breakout_walkforward.py`).

---

## 2026-06-29 — "Should we broaden the EPIC count? Only the same ones fire."

**Question (decomposed):** (Q1) Is it true only the same EPICs fire? (Q2) If concentrated, is the binding constraint the EPIC *count*, the *caps*, or the *strategy gate*? (Q3) Would adding EPICs diversify firing, or just add correlated/break-even noise?

**Hypotheses:**
- H1 — too few EPICs configured; broadening would spread the firing. 
- H2 — count isn't the constraint; the ADX gate concentrates fires into whatever's trending, and the firing universe is one correlated equity-index cluster, so more indices = same bet N×.
- H3 — the caps (screener 11 / MAX_POSITIONS 8) bind, so adding EPICs just reshuffles, not broadens.

**Evidence (live journal + logs, this date):**
- **Firing is broader than it feels: 11 distinct markets fired in ≤14d, 14 across the rolling-100.** But VOLUME concentrates in the top names — Wall St (10 in 14d), Gold (6), Crude (5, now disabled), S&P (5), FTSE (4). Perception "same ones fire" = volume concentration, not narrow participation. (HIGH)
- **Dormancy is overwhelmingly ADX-too-low: 10,973 `ADX too low` HOLDs vs ~2,640 for ALL other reasons combined** (RSI 983+878, EMA-unaligned 779). Markets sit out because they're not trending — NOT because too few exist. Adding more EPICs of similar character just adds more ADX-too-low dormancy. (HIGH)
- **The firing universe is a correlated equity cluster:** Wall St, S&P, NASDAQ, FTSE, HK, Japan, Germany, AI Index are ALL equity indices; the high-volume firers (Wall St/S&P/NASDAQ) are co-moving US large-cap. "Same ones firing" = the US-equity cluster trending together. More indices ≠ diversification — it's the cluster-amplifier risk the existing correlation filter watches. (HIGH)
- **Count is not the binding constraint:** 13 configured, 11 active (screener cap 11), MAX_POSITIONS 8, and 0 positions open at check time → not cap-saturated. With cap 11<configured 13, adding EPICs without raising the cap just rotates the active set. To truly broaden firing you'd raise BOTH caps → MORE simultaneous correlated equity positions in an equity trend = concentration, the opposite of the goal. (HIGH)

**Self-critique / what would disprove:** If non-firing markets were held out by position-cap saturation (not ADX), then count/cap WOULD bind — but 0 open positions + ADX-too-low dominating the HOLD log refutes that. Simpler explanation for the perception: Telegram-alert salience (the big US names fire most and are most memorable) — the data says 11 markets actually fired in 14d. Caveat: the rolling-100 spans the disabled-market era (Crude/USD-JPY inflate the "14 fired" count); genuine active universe ≈ 11.

**Conclusion (most supported: H2, HIGH):** The constraint is NOT the number of EPICs — it's (a) the ADX gate correctly concentrating fires into trending markets (the edge working as designed; the recurring lesson says don't clip it) and (b) the firing universe being one correlated equity cluster. **Broadening the COUNT for its own sake does not help and adds cluster risk.** "More fills" is the wrong objective — the ADX-too-low dormancy is the bot correctly avoiding chop. RULED OUT: H1 (count) and H3 (caps) as binding.

The ONLY broadening with a real rationale = adding genuinely *uncorrelated* edges (commodity / rates / non-USD FX that don't co-move with US equities), and every candidate must clear the per-EPIC backtest bar FIRST (per `feedback_per_epic_profitability` + the 06-22/06-25 "add nothing" findings above — both prior expansion scouts were killed by walk-forward). Adding more indices is explicitly NOT that.

**Next actions (zero IG cost, deferred to the 2026-07-24 v2 review unless user wants sooner):** if diversification (not "more action") is the real goal, run a per-EPIC archive/Yahoo backtest on a shortlist of UNCORRELATED candidates (e.g. Silver, NatGas — profiles already exist but disabled; a non-USD-bloc FX cross; a rate) and only adopt any that clear PF + walk-forward sign-consistency. Otherwise: no change — the concentration is the gate + correlation, both working as intended.

---

# Research: Other Forex breakout candidates? (2026-07-08)

## Question
EUR/USD breakout just flipped to shadow (`909c43d`). GBP/USD is the sole live
forex breakout. Are there OTHER liquid pairs whose Donchian breakout edge is
robust enough to run live?

## Hypotheses
- H1 GBP-crosses / JPY-crosses trend well (GBP/JPY "dragon", AUD/JPY, EUR/JPY).
- H2 Commodity-dollar bloc trends on rate/commodity cycles (AUD/USD, NZD/USD, USD/CAD).
- H3 Haven pairs (USD/CHF).
- H4 (null) No pair beats GBP/USD after IG spread — the forex edge is
  idiosyncratic to GBP/USD (per-EPIC-profitability prior; the EUR/USD lesson).

## Evidence
Reused live breakout engine (N55 / 2.0×ATR / HTF-filtered / Donchian-trail),
Yahoo 1h, ZERO IG API cost. Two gates: (1) 365d spread-cost scout; (2) 730d
walk-forward sign-consistency (the gate that killed USD/JPY & exposed EUR/USD).

**Gate 1 — 365d scout (PF after realistic IG spread):**
- ✅ GBP/USD 1.54 · AUD/USD 1.57 · NZD/USD 1.14 (marginal)
- ❌ EUR/USD 1.00 · USD/JPY 1.01 · USD/CAD 0.95 · USD/CHF 0.89 · AUD/JPY 1.07
     · EUR/JPY 0.73 · EUR/GBP 0.47 · GBP/JPY 0.45
- Controls behaved: USD/JPY, EUR/GBP, GBP/JPY all fail.

**Gate 2 — 730d walk-forward (FULL + 4 quarters):**
- **GBP/USD ✓✓✓✓** — every window green, PF 1.51 full (1.36/1.73/1.30/1.25). Robust.
- **AUD/USD ✗** — FULL −10.22% PF 0.68; older half −13.33% PF 0.37; Q2 −10.93%
  PF 0.12. Only recent half/Q4 green → its 365d pass was RECENCY BIAS (scout
  window = its one good stretch). Reject.
- **NZD/USD ✗** — FULL −3.50% PF 0.88, Q2 −5.14%. Not sign-consistent. Reject.
- **AUD/JPY ✗** — FULL flat PF 1.02, half-1 negative, Q2 −4.40%. Reject.
- **EUR/USD** — FULL +4.40% but half-2 & Q4 negative → independently CONFIRMS
  the shadow flip (edge decayed recently).

## Confidence
**HIGH** that no tested pair joins GBP/USD live. Every non-incumbent candidate
collapses in walk-forward; GBP/USD is the only regime-stable forex breakout.
Caveats (don't over-read levels): Yahoo cash ≠ IG DFB; flat per-trade spread;
730d is still short for a breakout edge. But sign-consistency is unambiguous.

## Verdict / Next steps
H4 (null) WINS — the forex breakout edge lives in GBP/USD alone. Do NOT add any
pair. AUD/USD is the cautionary case: a single-window scout will flag it, only
walk-forward exposes it. Watch GBP/USD for its own fade at the 2026-07-24 review
(its half-2 PF 1.27 < half-1 1.72 — still green but softening). If ever revisited,
go straight to 730d walk-forward, skip the 365d scout (it snoops).

---

# Research: The 2026-07 losing streak — signals or conditions? (2026-07-13)

## Question
Last 15 closed = -£79.36, 4W/11L. Are the signals/entries faulty, or is it market conditions?

## Hypotheses
- H1 Market conditions: chop. Signals fire correctly; the regime is unfavourable.
- H2 Signal quality: ADX threshold too loose (entering marginal trends).
- H3 Structural flaw: Wall Street traded OUTSIDE US cash hours (thin liquidity).
- H4 Normal variance in a ~40%-WR system.

## Evidence
**H2 REFUTED (HIGH).** ADX-at-entry vs outcome, last 25 momentum trades: EVERY bucket
negative — <30 -£4.06 · 30-35 -£32.62 · 35-40 -£18.63 · **40+ -£55.44 (WORST)**.
Raising the ADX gate would NOT have helped; the highest-ADX entries lost the most.
(Another tick for the recurring "intuitive filter" lesson.)

**H1 SUPPORTED (HIGH).** Exit-reason mix, last 20 closed: fast momentum deaths dominate —
"MACD histogram negative" 6 trades -£51.75, "Stop/limit hit" 12 trades -£73.47. Entries
dying in 5-30 min = whipsaw. RSI-at-entry clustered 46-54 (no conviction). IG-archive
run of the LIVE analyze() over Wall St (5952 candles, Jun12-Jul13) is negative in BOTH
sessions -> the last month genuinely is a poor momentum regime. Losses are mostly SMALL
(risk mgmt cutting fast) -> -£79 ~ -0.85% of balance. Not a crisis.

**H3 CONFIRMED (HIGH) — the real finding.** Wall Street split at the 14:30 UTC US cash open:
- JOURNAL (full history): IN cash n=18 **+£126.78** 9W/9L (50% WR) ·
  OUTSIDE n=15 **-£77.22** 2W/13L (**13% WR**). Outside is negative in EVERY month
  with data (Mar ✗ -17.46, Jun ✗ -27.07, Jul ✗ -32.69) = SIGN-CONSISTENT.
- IG ARCHIVE (independent, live analyze()): OUTSIDE n=22 PF **0.30**, 18% WR, negative
  both months · IN cash n=13 PF 0.85, 38% WR. Outside is ~3x worse by PF.
- Wall Street's entire lifetime profit is its cash-session trades; out-of-hours has given
  back 60% of it. S&P corroborates (IN +£6.33 / OUT -£33.48). NASDAQ does NOT (OUT +£32.88)
  -> the effect is Wall-St-specific (+weakly S&P), NOT a blanket "no US index out of hours".

**WHY THIS SURVIVED SO LONG — methodological blind spot (HIGH).** `src/backtest.py`
TICKER_MAP maps indices to Yahoo CASH indices (^GSPC, ^NDX). A cash index has NO
out-of-hours bars — it only prints 14:30-21:00 UTC. But IG's Wall Street DFB quotes
~24/5 off Dow futures, so the LIVE bot takes trades (08:30, 09:25, 09:35 UTC) in a
session our Yahoo backtests literally cannot see. Every index backtest we've run has been
implicitly cash-only. The IG candle archive is the ONLY source that can see this.

## Verdict / Next steps
BOTH, but they're separable. The streak = mostly genuine chop (H1) + variance (H4), and
the signals are functioning as designed (no bug; H2 refuted). BUT the drawdown exposed a
real, sign-consistent structural leak (H3): Wall Street out-of-hours.
PROPOSED: session filter on Wall Street — only trade 14:30-21:00 UTC. Qualifies under the
"restrict only when data condemns it" rule (condemned in journal AND archive, every month).
Prefer config (`MarketConfig.trading_hours_utc`) over architecture. Do NOT generalise to
NASDAQ. Also: index backtests should be re-run off the ARCHIVE, not Yahoo, for anything
session-sensitive.

## ⚠️ CORRECTION (same session, 2026-07-13) — H3 RETRACTED

The H3 "Wall Street out-of-hours" finding above is **WRONG** and is retracted. I read journal
`entry_time` as UTC. The container runs **TZ=Europe/London**, so `datetime.now()` — and hence
journal times AND streamed-candle timestamps — are **BST (UTC+1)** in summer.

Re-run on the correct clock (US cash 14:30-21:00 UTC = 15:30-22:00 BST):
- Journal: IN cash n=12 +£70.95 (58% WR) · OUTSIDE n=21 **-£21.39** (19% WR) — a much smaller
  leak, and **NOT sign-consistent** (Mar ✗-20.03, Jun **✓+40.09**, Jul ✗-41.45).
- The two biggest winners I'd credited to the cash session are actually PRE-OPEN on the correct
  clock (#206 +£45.20 @13:55 UTC, #172 +£32.36 @14:00 UTC). A cash-hours-only filter would have
  KILLED both — the classic clip-the-tail error.
- **IG ARCHIVE (independent, live analyze(), 35 signals) REFUTES the split:** before 12:00 UTC
  -316.7 pts (PF 0.41) vs from 12:00 UTC -316.1 pts (PF 0.66) — both ~equally negative, neither
  sign-consistent. Per-hour n=1-4 → any boundary drawn here is data snooping.

**Corrected verdict:** NO session filter is justified. Wall Street momentum is unprofitable
across ALL hours in the recent window → this is the REGIME (chop), i.e. H1, not a session flaw.
H1 + H4 stand; H2 stays refuted; **H3 is dead.**

**REAL BUG found en route (undeployed):** `MarketConfig.trading_start/trading_end` are documented
as UTC hours (and the per-market comments describe UTC cash sessions) but both gates
(main.py ~810, ~1231) compare against `datetime.now().hour` = **BST**. So every market's window
runs **1h early Mar-Oct**, correct Nov-Feb. Fix = gate on UTC; note it shifts every market's
effective window by an hour in summer.

**META-LESSON: verify the clock before any time-of-day analysis.**

---

## 2026-07-14 — FTSE min_confidence sweep: is 0.60 vs 0.55 the lever? (VERDICT: NO — don't change it)

**QUESTION.** Healthcheck found FTSE arming a pullback at 56% confidence, waiting for the
retrace, getting a good fill level — then binning it on `Confidence too low: 56% < 60%`.
Same shape as the Gold `487959f` finding (a gate cutting its own net-winners). Asked: sweep
all confidence levels, find FTSE's sweet spot.

### Finding 0 — the premise was wrong (HIGH confidence, code-verified)
FTSE's `min_confidence` is **already 0.55** (config.py:693). The 60% came from the REGIME layer:
`main.py:1223-1227` → `min_confidence = max(market_config.min_confidence, regime_params.min_confidence)`.
FTSE was in `TRENDING_HIGH` (ADX 46, high vol), whose `RegimeParams.min_confidence = 0.6`.
Consequences:
- **Lowering FTSE's config value is a NO-OP.** `max()` means the regime floor wins. To let a 56%
  signal through in TRENDING_HIGH you must edit the GLOBAL `REGIME_PARAMS` table — which moves
  all 12 markets, not FTSE. Blast radius is the opposite of what "tweak FTSE" implies.
- Only *raising* FTSE's config above 0.60 binds in every regime.
This is the same misread that nearly shipped as "option A" in the Gold work. Check the effective
gate, not the config field.

### Finding 1 — there is NO sweet spot to find; the parameter is not continuous (HIGH)
FTSE confidence is **bimodal: 0.56-0.57 or 0.72-0.78, nothing in between.** Cause is structural,
not FTSE-specific — `_calculate_confidence` (strategy.py:512) sums a **binary** macd_factor
(0.0 or 0.2) with a quantised htf_factor (0/0.1/0.2) and two small continuous terms. HTF alignment
is mandatory (`require_htf`), so htf is pinned at 0.2 and **macd is the only thing that moves the
number materially.** Verified on all 11 archive signals: every 0.56 has macd_hist < 0; every
0.74-0.76 has macd_hist > 0. Therefore:
> **`min_confidence = 0.60` for FTSE is not a confidence gate at all — it is a
> "require MACD histogram already positive" gate wearing a disguise.**
Every threshold in (0.58, 0.72) is IDENTICAL. A "sweep for the sweet spot" is meaningless: there
are exactly TWO reachable policies — take MACD-unconfirmed entries (T<=0.57), or don't (T>=0.58).

### Finding 2 — the two data sources DISAGREE on which policy is better, and both are underpowered (LOW)
| source | conf < 0.60 (macd-neg) | conf >= 0.60 (macd-pos) |
|---|---|---|
| Yahoo ^FTSE 5m, 60d (n=8 trades) | −30.1 pts, PF **0.02** | +78.0 pts, PF **33.2** |
| IG archive 5m, ~1mo (n=2 trades) | +6.4 pts | **0 trades** (pullback dropped all 4 signals) |
| LIVE journal, FTSE all-era (n=17) | **+£4.46** (n=7) | **−£36.38** (n=10) |
| LIVE journal, FTSE current-era (n=5) | −£5.02 (n=2) | −£32.68 (n=3) |
Yahoo says MACD-confirmed is far better. Live says the opposite. Archive says nothing. PF 33.2 and
PF 0.02 on n=4 each are not statistics, they are anecdotes. **Do not pick the source that fits the
story.**

**Yahoo is the LEAST trustworthy source here, and we already knew that.** config.py:696-705 records
the precedent verbatim: Yahoo FTSE gave "long is robust (PF 10.26)" — live FTSE then went 1W/9L.
Yahoo ^FTSE is the CASH index: no IG DFB spread, no funding, no gaps. It systematically overstates
FTSE edge. Note this run reproduces exactly that failure: Yahoo shows FTSE longs **+48 to +78 pts
profitable** over the window in which live FTSE **lost £82**.

### Finding 3 — confidence does not discriminate ANYWHERE, era-controlled (MEDIUM-HIGH, best-powered result)
Whole book, current era only (post-06-15, so FTSE long-only + pullback are in force):
- conf < 0.60 : n=17, −£26.73, **PF 0.73**
- conf >= 0.60: n=52, −£119.07, **PF 0.75**
Indistinguishable. (A naive all-era split showed 0.88 vs 0.75 and looked like a real effect — that
was an **era artifact**; it evaporates once you control for config era. Textbook confounding.)
**Confidence carries no information about outcome in this bot.** Not for FTSE, not for the book.

### Finding 4 — the real FTSE problem is not the gate (HIGH)
FTSE **current era: 5 trades, 0W/5L, −£37.70.** All-time −£82.29 (1W/9L over 12t at healthcheck;
17 closed trades in full history). Both confidence buckets are negative in the current era. No
threshold rescues a market with no edge — you cannot filter your way out of −EV. Per the per-EPIC
profitability principle, **FTSE's live question is shadow/disable, not tuning.**

### Finding 5 — pullback-entry and the confidence gate select OPPOSITE populations (MEDIUM)
MACD-confirmed (high-conf) = momentum already moving = price does NOT retrace. In the IG archive
**all 4 high-conf signals were dropped by pullback-entry as runaways** (never retraced 0.5xATR
within 6 candles) → raising FTSE to 0.60 would have produced **zero trades that month**. Yahoo saw
4 of 8 survive. So "raise min_confidence to 0.60" plausibly means "FTSE stops trading", which is a
disable-by-side-effect, not a tuned gate. If we ever DO want 0.60, the pullback window must be
revisited in the same change.

### VERDICT — change nothing about min_confidence.
1. No sweet spot exists (bimodal → the knob has two settings, not a curve).
2. The two sources disagree in DIRECTION and both are n<10.
3. The source favouring a change (Yahoo) is the one with a documented history of overstating FTSE
   edge, and it overstates it again in this very window.
4. The best-powered test (era-controlled, n=69) says confidence is uninformative.
5. This is precisely the recurring lesson: an intuitive filter tweak, refuted by data.

### Open items for review (2026-07-24)
- **FTSE live viability** — 0W/5L current era, −£82 all-time, worst market in the book. Shadow or
  disable? This is the real decision. (Do NOT pre-empt: bake phase.)
- **Regime/config incoherence (structural, worth fixing regardless of FTSE):** whether a market
  requires MACD confirmation is currently an emergent side-effect of `max(config, regime)`, flipping
  on a regime classification refreshed once a day from 30 hourly candles. The same signal is gated
  or not depending on a stale read. If MACD-confirmation is wanted, it should be an EXPLICIT
  per-market flag, not an accident of two tables colliding.
- **Wasted pullback arm:** main.py arms a pullback for signals that cannot clear `min_confidence`
  (checked later), so `rejected_signals` also misattributes out-of-hours rejects as confidence
  rejects. Cheap fix: test the gate at arm time.

Scripts: `scripts/backtest_ftse_confidence_sweep.py` (archive + yahoo; live `analyze()`, live profile
stop, 1.0pt IG spread verified via `get_market_info`, BST->UTC clock correction applied).

---

## 2026-07-14 — "Can EVERY instrument be made profitable with the right per-EPIC settings?" (VERDICT: NO — but it found 1 real re-enable candidate)

**QUESTION (user).** "We're disabling/shadowing quite a few EPICs, yet there must be a way to be
profitable either shorting or going long on all instruments. It's just finding the right settings
per EPIC, right?"

**THE TEST.** 21 markets (11 live w/ a Yahoo proxy + 10 disabled). For each: grid-search the real
levers (ADX 20-40, stop 1.0-2.5xATR, R:R 1.5-3.0, direction BOTH/BUY/SELL, MACD-exit on/off = 360
configs) on an IN-SAMPLE half; take the single best config by IS P&L; score THAT config on an
OUT-OF-SAMPLE half it never saw; then check quarter-by-quarter sign consistency across all 8
quarters. Yahoo 1h/730d. **Spread charged as a fraction of price from LIVE IG bid/offer** (free
`get_market_info` snapshots) — the control Yahoo backtests lack. Run at 1.0x / 0.5x / 0.0x cost.
Scripts: `scripts/backtest_per_epic_walkforward.py`, quarter check in scratchpad.

### Result 1 — finding profitable settings is TRIVIAL and therefore MEANINGLESS (HIGH)
**A profitable in-sample config was found for 21/21 markets. Every single one.** Including Natural
Gas, Cotton, Soybeans, USD/JPY — everything already disabled for bleeding money live. This is not
evidence of edge; it is what a 360-config grid search *does* to a finite sample. **The user's premise
is true and worthless in the same breath: yes, settings exist that make any instrument profitable —
in the past.**

### Result 2 — out-of-sample, the search is a coin flip (HIGH)
Best-IS configs that stayed profitable OOS: **12/20 (60%)**. Binomial P(>=12/20 | p=0.5) = **0.25**
— **statistically indistinguishable from chance.** The grid is mostly harvesting noise.

### Result 3 — the LIVE vs DISABLED split is the real signal (MEDIUM, p=0.065)
| group | OOS survival |
|---|---|
| **LIVE markets** | **9/11 (82%)** |
| **DISABLED markets** | **3/9 (33%)** |
Fisher exact **p = 0.065** — suggestive, not conclusive at 0.05, but directionally clear:
**the markets the bot disabled are precisely the ones where tuning does NOT transfer.** The disable
decisions were correct, not defeatist. Edge is a property of the MARKET, not of the settings.

### Result 4 — COST is the mechanism, and it is decisive (HIGH — the money finding)
Natural Gas, best IS config, OOS:
- **zero cost: +41.91%, PF 1.49 ("SURVIVES")**
- **real IG spread: −31.34%, PF 0.49 ("FAILS")**
**The spread flips the sign.** Same for US 2-Year (+0.30 -> −0.13). NatGas spread is **34.8 bps**;
NASDAQ's is **0.68 bps** — a 50x difference. You cannot tune your way past a cost floor: no ADX,
stop or R:R setting recovers 35bps a round trip. **This is exactly the Yahoo fantasy, quantified** —
and exactly why Yahoo once reported FTSE longs at "PF 10.26" right before live went 1W/9L.
Disabled-market survival: 5/10 at zero cost -> **3/9 at real cost.** Cost does the killing.

### Result 5 — quarter-by-quarter (the AUD/USD test) separates edge from tails (MEDIUM-HIGH)
| market | PF | quarters green | read |
|---|---|---|---|
| **Russell 2000** (disabled) | **1.84** | **7/8**, evenly spread | **REAL — best re-enable candidate** |
| **Copper** (disabled) | **1.98** | **7/8**, evenly spread | **REAL edge — but STRUCTURALLY INACCESSIBLE** |
| NASDAQ 100 (live) | 1.70 | 7/8 | real — validates keeping it |
| S&P 500 (live) | 1.51 | 7/8 | real |
| Silver (disabled) | 1.51 | 5/8 | **tail/recency-dependent** — Q7+Q8 do all the work (the AUD/USD shape) |
| Gold (live) | 2.05 | 5/8 | tail-dependent (Q6 = +15.2 of +35.9) |
| NY Cocoa (live) | 2.23 | 5/8 | **Q1 alone = +49.6 of +69.7 total** — one quarter is 71% of the P&L |
| FTSE 100 (live) | 1.18 | 6/8 | green but **+3.12% over TWO YEARS** = nothing, on the source that flatters FTSE |
| **US 10-Year** (LIVE) | 1.15 | **3/8** | **FAILS OOS at every cost level — disable candidate** |
| Natural Gas (disabled) | 1.09 | 3/8, last 4 quarters red | correctly disabled |

### VERDICT
**The premise is refuted.** It is not "just settings". Two hard constraints sit above the parameters:
1. **Cost.** A market whose spread eats its ATR cannot be tuned into profit (NatGas, Cotton, Crude).
2. **Whether an edge exists to find at all.** 21/21 tuneable in-sample; only ~half transfer, and the
   ones that transfer cluster in the markets already live.
**But the exercise PAID FOR ITSELF** — it surfaced Russell 2000, and it exposed a live market
(US 10-Year) that is failing.

### ACTIONS (review 2026-07-24 — bake phase, nothing deployed today)
- **Russell 2000 — strongest re-enable candidate.** PF 1.84, 7/8 quarters green, survives all three
  cost levels, OOS +10.5%. Confirm on the IG archive (live instrument) before enabling.
- **US 10-Year — disable candidate.** LIVE, 3/8 quarters green, fails OOS at 1.0x/0.5x/0.0x cost,
  and it has the worst cost structure of any live market bar none (3.69 bps, ATR/spread 1.8x).
- **Copper — leave disabled, but record WHY it is special:** its edge is REAL (PF 1.98, 7/8 green).
  It is blocked by STRUCTURE, not by edge — IG min deal size 1.0 means stop x size always breaches
  the £45 cap (see `28dde62`). If IG's min size ever drops, Copper is the first thing to revisit.
  **This is the cleanest proof that "right settings" is not the only binding constraint.**
- **Cocoa — watch.** Live, but 71% of its 2y backtest P&L is a single quarter. Tail-dependent.
- **FTSE — reinforces the same-day confidence finding:** +3.12% over 2 years on the source known to
  flatter it. Shadow/disable remains the honest call.

### CAVEATS (do not skip)
- **1h timeframe; live trades 5m** for most of these. **The CONFIGS DO NOT PORT to live as-is.** This
  answers "is edge transferable?", NOT "here are your new settings". (Internal sanity check: the grid
  chose ADX 20 — the floor — almost everywhere, which independently reproduces the known
  "1h wants LOWER ADX than 5m" fact. The harness behaves; the numbers are timeframe-specific.)
- Single IS/OOS split + an 8-quarter sign check, not a full rolling walk-forward.
- Yahoo cash != IG DFB: no overnight funding modelled; FTSE flattery documented.
- Spread snapshots for HK/Cocoa/NatGas/2Y/10Y were taken OUT of session, where IG widens the quote —
  so those markets are charged a CONSERVATIVE (too-wide) spread. HK "FAILS" at 1.0x but SURVIVES at
  0.5x, which is the likely truth; it is fine, and its live +£68 agrees.

---

# 2026-07-24 — v2 Review (full agenda run; deployed a41013e)

## Question
Four-week scheduled deep review. Book since 06-26: −£190.08 / 51 trades; rolling-100 −£238.61.
Where is the bleed, which agenda decisions does the accumulated data support, and is go-live green?

## Headline finding: Wall Street 0W/11L −£125.35 since 06-26 — and the mechanism
Hypotheses considered: (H1) chop-session variance, (H2) session/hours leak, (H3) structural
entry/exit incoherence. **H3 CONFIRMED (HIGH):** 5 of the 11 losses (−£86.54) were conf≈0.56
entries (the bimodal MACD-not-positive mode) exiting via "MACD histogram negative for 3 candles"
within 5–11 min. The entry pre-check blocked only 3/3-armed (exit already true); entering at 2/3
armed self-destructs one candle later. Counterfactual on REAL post-cap trades (archive MACD at
entry): the 2/3 gate blocks 11 trades netting **−£92.85** (9 losers, 2 small wins) and touches
none of the kept winners (+£249). Sim A/B: PF up on 5/7 index markets (DOW 0.73→0.75, S&P
1.20→1.23, NDX 1.72→1.78, FTSE 1.07→3.07, HK 0.83→0.87; cost: Japan 1.74→1.61, AI n-too-thin).
**DEPLOYED** (strategy.py 2/3 pre-check). NOT confidence-gate tuning — the FTSE-sweep refutation
of conf-tuning stands; this is entry/exit coherence.

## Gold (item 10): exit params, not entry gates (HIGH on direction)
Live since 06-26: 71% WR yet −£13.94 (wins avg +£4.53, losses avg −£13.66). IG-archive sweep
(n=27, 6wk): be_trigger 0.7 + trail 2.0 → PF 1.21→1.50, sumR +1.85→+4.13. The 0.5 trigger was
Yahoo-derived (05-31) — another proxy artifact. ADX-sustained gate REFUTED (PF 0.85); ranging-exit
neutral (kept). **DEPLOYED** (gold profile be 0.7, trail 2.0).

## Shadow mode (new MarketConfig.shadow_only) — reuses E1 benched_outcomes plumbing
Full live pipeline (all gates incl. regime floors, hours, cooldowns, calendar), no orders;
signals → rejected_signals 'Shadow-only' + benched_outcomes bench_type='shadow', auto-resolved.
- **FTSE → shadow** (agenda 13): post-cap −£73.81 2W/9L; 3rd condemnation = IG-archive replay n=3 PF 1.07.
- **AI Index → shadow** (agenda 4/17): live 0W/2L −£52.36 BUT both losses predate long-only;
  BUY-only archive replay n=4 PF 1.93 (+28) at assumed 3pt spread. Mixed → measure, don't guess.
- **Russell 2000 → re-added as shadow** (agenda 14 + E2): WF PF 1.84 @1h but configs don't port
  and NO 5m archive exists (unsubscribed while disabled). Shadow builds the archive AND runs the
  memoryless-thesis test. Thesis predicts it survives; WF agrees; live pipeline will arbitrate.
- CAVEAT: shadow rows skip order-mechanics gates (IG stop clamp, sizing, spread/cluster) — mild
  optimism vs live fills; compare in R-multiples, subtract spread mentally at readout.

## Disables (HIGH)
- **US 10-Year** (agenda 15): WF 3/8 quarters, fails OOS all cost levels, ATR ~1.8× spread;
  last 3 CLOSED = −£23.52/−£24.00/−£24.00, inert since 06-22. DISABLED.
- **NY Cocoa** (agenda 6): 4 trades ever, inert 15wk (rule said drop at 8wk). DISABLED.

## Forex (agenda 11 + EUR/USD decision)
- WF re-run (730d Yahoo, 3-pip cost): GBP/USD full PF 1.44 but quarters 1.49→1.70→1.01→**0.89**
  (first sub-1.0); live breakout since 07-08 −£18.66/3t (all PROVISIONAL/UNMATCHED — reconciler
  handles multi-day forex holds badly, flag for next review). **GBP → breakout_shadow_only.**
- EUR/USD shadow replay off 1h archive: 07-08 episode −1.04R (stop), 07-13 −1.05R (stop),
  07-23 still open +0.68R. Confirms demotion; stays shadow. **Zero live forex now.**
- MEDIUM confidence on GBP demotion (full-period edge real; this is a pause not a burial).

## Section A — 06-26 deploys all HELD (HIGH)
Cooldown: no Wall St re-entry-cooldown fires (rare-event, no regression). Re-adopt: 0 re-adopts,
6 debounce deferrals each confirmed next cycle, no false closes. Min-hold: no sub-1-candle
momentum exits since 06-26 (min observed ≈5m = 1 candle, by design).

## Section C leftovers
- Cluster filter: ALREADY ENFORCED since 07-06 (memory agenda was stale). Post-06-26 would-block
  bucket: 5 matched trades −£7.51 net (1 winner +£10.43); 07-21 blocks genuinely prevented 2
  entries. Evidence still mildly pro-enforcement. No change.
- E1: near-inert confirmed — exactly 1 bench in 4wk (HK quality-bench 07-22, resolved WIN +0.5R).
  Instrumentation works; keep accumulating. No cap change.
- ADX-ceilings/leg-filter: 3+1 would-blocks in 4wk, inert; left as dead-cheap observational.
- S&P tight-stop/low-ATR hypothesis (agenda 16): DISSOLVED — the tightest-stop trade (#250,
  4.52pt stop, full size) was the +£45.72 limit winner; interaction cuts both ways. No floor.

## Go-live gate (Section D): FAILED — stay DEMO
(1) fixes clean ✓; (2) rolling-100 positive ✗ (−£238.61); (3) infra clean ✗ (2.5-day silent
polling degradation 07-17→07-20, fixed a564583). Re-gate at next review ~2026-08-21.

## Open questions / next review
- Wall Street is the WATCH item: does the coherence gate stop the bleed? If still net-negative
  by ~08-21 → demote to shadow (it's the 3rd US index; NDX+SPX cover the exposure).
- Shadow readouts: FTSE / AI / Russell benched_outcomes R-sums; Russell 5m archive depth.
- GBP/USD quarterly WF refresh: did Q-current recover above 1.0?
- Reconciler: 15 stale PROVISIONAL/UNMATCHED rows (all forex/Gold, incl. #228/#242 multi-day
  GBP holds) — closed-trade queries undercount forex P&L. Fix candidate.
- Japan 225 puzzle: sim PF 1.74 (+90R×£23.5 ≈ +£90 over 6wk) but ~never trades live (n=2 ever).
  Why does live generate so few Japan signals vs sim? (Sim lacks regime floors/screener — but HK
  trades fine on the same profile.) Worth one forensic pass.

---

# 2026-07-30 — Gold pullback-entry replay: keep or kill? (VERDICT: KEEP — the streak was real but unrepresentative)

## Question
07-29/07-30: pullback filter dropped 6 would-be Gold winners and filled the 2
losers. Is pullback-entry (0.5xATR retrace, <=6 candles) destroying Gold edge?

## Hypotheses
H1 filter helps (June evidence: Yahoo PF 1.91->3.28; 06-30 archive "PB+55 beats NOPB+55").
H2 filter hurts — selection effect (drops runaways, fills reversals).
H3 regime-dependent — hurts only in strong trends; recent streak is that cell.

## Method
`scripts/backtest_gold_pullback_replay.py` — IG archive 5m (9,336 candles,
06-12->07-30 UTC-corrected, hole 07-17..20), live analyze() + gold profile,
live arm cadence, paired per-arm A/B: A = pullback fill at target; B =
immediate entry at signal close. Identical exits (stop 1.5xATR, 3R limit,
BE 0.7/lock 0.25, trail 2.0 post-BE, RSI 85/15), spread 0/0.4/0.8.
63 gate-passed arms: 45 filled (71%), 18 dropped.

## Results (spread 0.4)
- **A (live, pullback): −3.66R PF 0.66** vs **B (no filter): −5.97R PF 0.67**
  → REMOVING the filter would have been WORSE over the full 7 weeks. H1 holds.
- Paired fills (n=45): A −3.66R vs B −13.28R — retrace entry saves ~+9.6R of
  entry-price damage on the SAME trades. This is the filter's real value.
- Drops (n=18): B +7.31R, 89% WR forgone. **SELL drops: 11/11 winners +7.79R**
  (BUY drops: 7, −0.48R — correctly dropped). The whole cost is one cell:
  runaway SELL trends. H2's mechanism is real but SMALLER than the fill benefit.
- Halves x direction: BUY A>B in BOTH halves (robust). SELL: h1 A>B, h2 A<B
  (B PF 2.09 in h2 only) → the SELL-side pain is RECENT-regime-specific (July's
  sharp selloffs). H3 confirmed for the streak; not sign-consistent.
- ADX 45+ at entry: negative BOTH policies (A −5.66R / B −8.67R) — blow-off
  entries lose regardless of entry mechanics.
- **Both policies NET-NEGATIVE at real spread** — echoes live (Gold −£7.50
  rolling-100). Gold 5m momentum edge this window is ~zero; entry mechanics are
  second-order. The 06-30 "PB+55 beats NOPB+55" direction reproduces, on a
  weaker book.

## Self-critique / caveats
- **Partial tautology in the drop stat**: a drop happens BECAUSE price ran
  0.5xATR+ without retracing = the trade instantly working → dropped trades are
  conditioned winners (esp. with BE 0.7 + trail). "11/11 drops won" overstates
  the loss; the NET (A vs B, all arms) is the honest metric and favors A.
- Sim arms don't 1:1 match live arms (250-bar window vs live 100-candle deque;
  hourly-fresh HTF/regime vs live daily refresh) — paired A/B is controlled,
  absolute levels are MEDIUM confidence.
- Tempting hybrid "pullback BUY / immediate SELL" = +1.71R full-window BUT
  loses in h1 (−3.24R vs A −0.87R) — pure h2 recency, the AUD/USD trap shape.
  DO NOT ship without a longer walk-forward. Archive only 7wk; can't WF yet.

## Verdict & actions
- **KEEP pullback-entry on Gold. No config change.** (H1, MEDIUM-HIGH.)
- The 36h streak was the known, bounded cost of the filter hitting its worst
  cell (runaway SELLs in a selloff regime), not a broken mechanism.
- v3 (~08-21) additions: re-run this replay with +3wk archive (h2 SELL flip =
  watch item; hybrid only if it survives sign-consistency); note ADX 45+
  entries lose both ways (ties to refuted-ADX-ceiling lesson — observe only).
- Bigger open question than entry mechanics: Gold 5m momentum edge ~zero for
  7wk while the breakout observer would-have-caught both big moves (07-29,
  07-30 readouts logged). The v3 Gold momentum-vs-breakout readout is the real
  decision; this replay says don't rearrange the momentum deck chairs meanwhile.

---

# 2026-07-30 — Invesco DB Agriculture Fund (DBA DFB) as an ag play? (VERDICT: NO — cost-blocked)

User proposed adding IG's "Invesco DB Agriculture Fund (DFB)". IG app quote:
SELL 2744.9 / BUY 2753.1 = 8.2pts on 2749 = **29.8 bps round trip**.
Yahoo DBA ATR check (scratchpad dba_cost_check.py): median ATR = 6.8 bps (5m),
28.4 bps (1h), 101 bps (daily) → **ATR/spread 0.23x @5m, 0.95x @1h, 3.4x @daily**.
References: US 10-Year was DISABLED at 1.8x; DXY (worst tolerated, shadow-only)
is ~0.5x. A diversified low-vol ETF wrapped in a 30bps spread cannot clear the
cost floor at any timeframe the bot trades — the NatGas sign-flip mechanism.
HIGH confidence. Do not revisit this vehicle.

The diversification MOTIVE is sound (06-29 finding: uncorrelated edges are the
only broadening worth doing). Open next step (not yet run): cost-first scout of
IG's INDIVIDUAL ag futures DFBs never yet tested — Chicago Wheat, Corn, Sugar,
Coffee (ZW=F/ZC=F/SB=F/KC=F) — via free get_market_info spreads + the two-gate
Yahoo walk-forward that killed AUD/USD. Softs priors are bad (Soybeans/Cotton/
Cocoa/NatGas all culled), so expectations low; only a survivor earns shadow.

---

# 2026-07-30 — Four-grain ag scout: Wheat / Corn / Coffee / Sugar (VERDICT: ADD NOTHING)

Follow-on from the DBA rejection (same day, above). `scripts/backtest_ag_scout.py`
reusing the per-EPIC walk-forward engine: grid on IS half -> best config OOS ->
8-quarter sign consistency, Yahoo 1h 730d, real-spread costs. Spreads: Coffee
12.2bps MEASURED live (CO.D.KC.Month3.IP TRADEABLE); Sugar 31.5bps standing
5.0pt quote; Wheat 17 / Corn 19bps ASSUMED (frozen EDITS_ONLY at snapshot).

| candidate | IS (trap) | OOS @full spread | quarters | verdict |
|---|---|---|---|---|
| Chicago Wheat | +25.8% PF 2.78 | −4.19% FAILS (fails even at ZERO cost) | 3/8 | REJECT |
| Corn | +13.2% PF 5.14 (n=11) | −0.40% FAILS | 2/8 | REJECT |
| Coffee Arabica | +61.7% PF 2.89 | −0.54% FAILS (0.5x: +0.62% marginal) | 6/8 | REJECT |
| NY Sugar 11 | +15.0% PF 2.02 | −11.26% FAILS (fails at zero cost too) | 4/8 | REJECT |

Coffee is the near-miss worth remembering: genuinely cheap to trade (12bps,
ATR/spread ~10x at 1h — Gold-class cost structure) and 6/8 green — BUT the two
red quarters are the most RECENT two, so the OOS (recent) half is dead at
measured cost. Full-period +61% is all old-half trend (2025 coffee bull run).
The AUD/USD shape inverted: edge existed, then died. If coffee trends again
it's the first ag to re-scout (cost structure is fine; the edge is the issue).

Every IS grid looked spectacular (PF 2-5) and every OOS failed — Results 1+2 of
the 07-14 per-EPIC study reproduced on 4 fresh markets. Softs/ags record now
0-for-8 (Soybeans, Cotton, Cocoa, NatGas culled live; DBA, Wheat, Corn, Sugar,
Coffee rejected at scout). Fourth consecutive expansion scout to end ADD NOTHING.
The uncorrelated-sleeve goal remains legitimate but ags don't currently offer an
edge that survives costs + walk-forward. HIGH confidence; don't re-run before v4
unless coffee's trend visibly resumes.

## 2026-08-06 — Gold breakout cap-skip: did it cost money? + reconciler UNMATCHED root cause

**Q1: Did the £45-cap skip of Gold breakout entries cost money?**
- Only ONE skip episode ever: 2026-08-06 04:20–05:00 BST, 9× "Min size 1.0 × stop 46.0 risks £46.02 > £45.00" (ATR 23.0 → 2×ATR stop 46pt; skips whenever Gold ATR > 22.5).
- Replay vs candle archive: skipped signal = BUY @ ~4267.4 (re-entry minutes after the +£4.24 trail-stop exit at 4273). As of 12:50 BST: −10.6pts (−£10.62 at size 1.0) and still open, trail never ratcheted.
- **Verdict: skip SAVED ~£10.6 so far (position unresolved). n=1 — no evidence the cap is costing money. HIGH confidence on the replay, LOW on generalisation.**

**Q2: Why do breakout closes go UNMATCHED?**
- ROOT CAUSE (HIGH, probe-confirmed): reconciler 3h age-out keyed on ENTRY time (main.py ~2188) and get_provisional_rows windows on entry_time too. Any trade held >3h is "stale" the minute it closes. Momentum trades (minutes) reconcile; breakout holds (hours) never do.
- Probe: IG txn history CONTAINS exact matches for all 3 recent UNMATCHED rows (Gold open=4195.25 pnl £52.05 vs cached 53.45; Gold open=4268.76 pnl £4.24 vs cached 6.37; DXY open=9957 pnl −£3.70 exact). Matcher (openLevel±1.0 + direction) would have hit.
- Competing hypotheses ruled out: price-scale mismatch (levels match exactly), pageSize crowding (only 11 txns/72h, zero non-DEAL rows), matching-logic bug (matches found manually).
- Side-finding: get_recent_trades/get_stats_* filter status='CLOSED' → UNMATCHED rows (~+£76 net) invisible in all reporting.

---

# Gold: MOMENTUM vs BREAKOUT at live configs (2026-08-18)

**Trigger:** Gold flipped breakout → momentum → breakout on 08-18 after three poor
breakout trades (#289 −£27.17, #311 −£35.60). The 2026-07 pullback replay concluded
"Gold 5m momentum edge ≈ 0" and left momentum-vs-breakout explicitly open.

## Question
Decomposed into four sub-questions:
1. What does the LIVE record say, separated by strategy and config era?
2. On identical data at current live configs, which wins?
3. Is the comparison window a representative regime, or a bad patch?
4. Does either survive realistic costs?

## Hypotheses (formed before looking)
- **H1** Breakout is better; the recent losses are a bad patch in a real edge.
- **H2** Momentum is better; breakout's apparent edge was a DAY-HTF backtest artefact.
- **H3** Neither has an edge on Gold that survives costs; the flip-flopping is noise-chasing.

## Evidence

**Live journal, all time (zero modelling) — HIGH confidence**
| strategy | n | W/L | PF | total |
|---|---|---|---|---|
| `gold` (momentum) | 59 | 30/25 | **1.00** | +£0.44 |
| `breakout` (N55)  | 7  | 4/3   | 0.84 | −£11.80 |
| `default` (old era) | 7 | 1/5 | 0.01 | −£62.78 |

Momentum is break-even to three decimal places over the largest sample the bot has.
Eras barely overlap (momentum mostly pre-07-24, breakout all post-08-03), so this
does not by itself rank them — but it does establish momentum has no edge either.

**Head-to-head, IG archive 67d (56 trading days), both at live config — MEDIUM**
Momentum on native 5m; breakout on a 1h resample of the SAME candles; both gated by
the SAME DAY HTF (`.shift(1)`, no look-ahead). `scripts/backtest_gold_momentum_vs_breakout.py`.

    MOMENTUM live (pullback + 0.4pt)   n=40 WR=57% +0.53% PF=1.14  (+21.8pt, +2.83R)
    BREAKOUT live (0.286xATR slip)     n=12 WR=17% -4.49% PF=0.44
      breakout @ spread only           n=12 WR=17% -3.29% PF=0.53
      breakout @ zero cost             n=12 WR=17% -3.17% PF=0.54

Thirds: momentum +0.56 / −0.34 / +0.49 (2 of 3 positive); breakout 0.00 / −3.33 / −0.28
(0 of 3 positive). n=12 is far too few for a low-WR/high-payoff distribution.

**Regime context, Yahoo GC=F 730d 1h, same breakout config — MEDIUM**

⚠️ CORRECTED 2026-08-18 (same day). The first pass of this section reported PF 1.17
and "ex-top3 −14.98%". Both were WRONG: that run hit a transient Yahoo response with a
different price series (median 1h ATR 15.56 vs the stable 13.70 seen on three
consecutive later fetches), which inflated the ATR-scaled cost. Re-run twice with
identical output, native 1d HTF bars (live-faithful):

    zero cost        n=109 +36.67% PF=1.77
    spread only 0.4  n=109 +35.42% PF=1.74
    0.286xATR slip   n=109 +24.37% PF=1.44   <- live-equivalent
    2x slip          n=109 +12.07% PF=1.19
    Q1 0.52 | Q2 1.69 | Q3 3.03 | Q4 1.17
    total +24.37% | top1 +13.16% | top3 +26.16% | ex-top3 -1.78% | ex-top5 -10.49%

**Lesson worth keeping: a Yahoo-sourced backtest is not reproducible by assumption.**
An ATR-scaled cost turns a bad fetch into a plausible-looking verdict rather than an
obvious error. Re-fetch and re-run before quoting any number that drives a decision.

## Findings
1. **config.py's "DAY → PF 1.51" is essentially SOUND — HIGH.** Re-measured 1.44
   slip-charged; the gap is the 730d window rolling 5 days. The earlier claim in this
   file that it was a gross-vs-net error is retracted.
2. **The HTF ladder is NOT monotonic — HIGH.** Slip-charged: HOUR 1.16 (n=193),
   HOUR_4 **1.12** (n=166), DAY 1.44 (n=109). HOUR_4 is the worst rung, not the middle.
   Gold supports "DAY specifically wins", NOT "longer lookback is monotonically better".
   v3 item 15(b) leans on the monotonic reading and needs re-checking on the other 8.
   Method caveat: DAY uses native 1d bars, HOUR/HOUR_4 are resampled (no native 4h).
   Resampling flatters — resampled DAY reads 1.57 vs 1.44 native — so the DAY-vs-HOUR
   gap is if anything understated.
3. **Gold breakout is concentrated but less extremely than the profit-protection note
   suggests — MEDIUM.** Top 3 of 109 trades = +26.16% against a +24.37% total, so
   ex-top3 is −1.78%: near-flat, not deeply negative. Directionally consistent with the
   recorded "84% of two years' profit is three trades", but the tail is not the whole
   edge; ex-top1 is still +11.21%.
4. **Cost-sensitive but not cost-fragile — MEDIUM.** PF 1.77 → 1.44 → 1.19 across
   0 / 1x / 2x measured slip. Still positive at double the measured cost.
5. **On the last ~2 months momentum beat breakout on the same data — MEDIUM** (window),
   **LOW** (generality). n=12 breakout trades in the archive window; Q4 of the 730d run
   reads PF 1.17, so the archive window is a weak patch inside a mildly positive quarter.
6. **No long-window momentum comparator exists — gap, not an omission.** Yahoo serves
   5m for ~60d; the IG archive starts 2026-06-12. Not constructible from any source.

## Confidence in the hypotheses
- **H1 (breakout better) is the best supported on the LONG window, H3 (neither has an
  edge) on the SHORT one — and they are not in conflict.** Over 730d breakout is
  PF 1.44 slip-charged and survives 2x cost; over the last 67d it is PF 0.44 on 12
  trades while momentum is 1.14 on 40. Momentum has NO long-window evidence at all,
  and its long-run live record is PF 1.00 over 59 trades. So: breakout has the only
  demonstrated edge on Gold, and is currently in a bad patch.
- **H2 (breakout's edge was a DAY-HTF artefact) REFUTED.** The 1.51 reproduces at 1.44.
  My initial support for H2 came from the bad fetch and is withdrawn.
- **The practical read is still H3-flavoured for DECISIONS taken on a few trades:**
  a PF-1.44 process with 109 trades in 2 years produces long losing stretches by
  construction, so three bad trades carry no information.

## Self-critique
- Momentum's 5m vs breakout's 1h frames is a real asymmetry; a 5m-native strategy gets
  many more shots. Mitigated by charging each its own measured cost and comparing PF/R
  rather than trade counts, but not eliminated.
- Survivorship/data-snooping: the archive window was chosen by data availability, not
  by me — no cherry-picking. But it is ONE regime.
- Simpler explanation checked: is breakout's n=12 a harness bug? No — 110 trades/730d
  scales to ~10 per 67d, so 12 is the expected rate.
- What would disprove finding 4: another 100+ breakout trades on the live instrument.
  At ~10 per 67 days that is ~2 years away. This question cannot be settled by waiting.

## Next steps
- Do NOT re-derive Gold's strategy from the next few trades either way; both live
  samples are inside the noise band of a PF ≈ 1.0 process.
- Correct the PF 1.51 claim in `config.py:939-947` to the cost-charged 1.17.
- v3 agenda: the real Gold question is not momentum-vs-breakout but whether Gold earns
  a live slot at all, given £35.60 forced risk/trade from the 1.0 min deal size against
  a PF ≈ 1.0-1.17 process.

---

# v3 item 15(b) re-check: "longer HTF lookback is better" (2026-08-18)

**Trigger:** re-measuring Gold's ladder found it non-monotonic (HOUR 1.16 → HOUR_4 1.12
→ DAY 1.44). The recorded claim was "longer lookback won in 8 of 9 markets, FTSE the
sole exception", and it is what justified moving Gold and DXY to DAY on 08-13.

**Method:** `scripts/backtest_htf_ladder_recheck.py`. One Yahoo 730d 1h frame per market
(725d fallback where Yahoo's boundary rejects 730 — the trap the forex script already
works around); cost = 0.286×median ATR charged to every arm so arms differ ONLY in the
HTF gate; live breakout config N55/2.0×ATR/Donchian/htf_filter; live trend rule with
`.shift(1)`. Two claims separated deliberately, because the original conflates them:
**(A)** does DAY beat HOUR — justifies the config change; **(B)** is the ladder
monotonic — justifies the *principle*.

| market | HOUR | HOUR_4 | DAY | (A) | (B) |
|---|---|---|---|---|---|
| Gold | 1.16 (193) | 1.12 (166) | **1.44** (109) | DAY | not mono |
| US Russell 2000 | 0.98 (73) | 1.03 (64) | **1.47** (44) | DAY | monotonic |
| NASDAQ 100 | 0.77 (69) | 0.78 (63) | 0.99 (49) | DAY | monotonic |
| Japan 225 | 0.92 (70) | 0.97 (58) | 1.10 (48) | DAY | monotonic |
| Wall Street | 0.75 (72) | 0.91 (59) | 0.89 (48) | DAY | not mono |
| Dollar Index | 0.89 (224) | 0.88 (187) | 0.99 (118) | DAY | not mono |
| S&P 500 | 0.86 (70) | 0.97 (63) | 0.88 (54) | DAY | not mono |
| FTSE 100 | 1.13 (89) | 1.11 (79) | 1.10 (55) | **HOUR** | not mono |
| Hong Kong HS50 | **1.34** (61) | 1.13 (60) | 1.09 (48) | **HOUR** | not mono |

    (A) DAY beats HOUR:      7/9      (B) ladder monotonic:   3/9

## Findings
1. **(A) reproduces, but at 7/9 not 8/9 — HIGH.** FTSE is still an exception (−0.03,
   inside noise) and **Hong Kong is a NEW one and material: −0.25** (HOUR 1.34 → DAY
   1.09). HK's HOUR rung is the best HOUR reading in the whole book.
2. **(B) is REFUTED — HIGH. Only 3/9 ladders are monotonic.** HOUR_4 is frequently the
   worst or best rung rather than the middle. "Longer lookback is better" is not what
   this book shows; "DAY specifically tends to win" is. The distinction matters because
   the monotonic reading invites the next step (WEEK), which nothing here supports.
3. **Robustness: the exceptions are not a basis artefact — HIGH.** DAY is built from
   native 1d bars while HOUR/HOUR_4 are resampled, and resampling flatters (Gold DAY
   reads 1.57 resampled vs 1.44 native). Re-running the DAY rung BOTH ways flips no
   verdict: FTSE 1.13 vs 1.10/1.11, HK 1.34 vs 1.09/1.06, Gold 1.16 vs 1.44/1.57,
   Russell 0.98 vs 1.47/1.47, DXY 0.89 vs 0.99/0.95.
4. **Most of the book has no edge at ANY rung — HIGH.** S&P (0.86/0.97/0.88), NASDAQ
   (0.77/0.78/0.99), Wall Street (0.75/0.91/0.89) and DXY (0.89/0.88/0.99) are sub-1.0
   on every rung. For these "DAY beats HOUR" means "loses less". Choosing an HTF for a
   market with no edge is not a strategy decision.
5. **DXY runs LIVE breakout at DAY with a 730d PF of 0.99 — HIGH.** Independently
   corroborates the recorded live PF 1.01. It is also the source of 100% of the
   stop-amendment refusals (min stop 10.0 vs 20.0 entry stop, 8.0 spread).
6. **Russell is shadow-only at HOUR (0.98) when its DAY rung is 1.47 — MEDIUM.** The
   shadow is therefore measuring the weaker of the two configs. NB the recorded
   "Russell PF 1.11 at live HOUR" does not reproduce here (0.98) — different cost model.

## Self-critique
- n is small for the indices (44–73 trades over 2y); a 0.1 PF difference there is noise.
  Only Gold (109–193) and DXY (118–224) have counts worth ranking finely.
- The exceptions could be regime artefacts of one 2y window; no walk-forward run here.
- AI Index is unmeasured — no Yahoo ticker, archive starts 2026-06-12. 9 of 10 breakout
  markets covered, not all.
- What would disprove (B)'s refutation: monotonic ladders appearing under a different
  cost model. Cost is common to all arms per market, so it cannot create non-monotonicity
  on its own, but it can move rungs past each other where gaps are ~0.05.

## Next steps
- Restate item 15(b): "DAY beats HOUR in 7/9; the ladder is NOT a monotonic lookback
  effect (3/9)." Do NOT extrapolate to WEEK.
- Hong Kong must stay on HOUR — it is currently on the inherited HOUR default, so no
  action, but flag it against any future book-wide "move everything to DAY" sweep.
- Russell: set htf_resolution="DAY" so its shadow measures the config that would go live.
- DXY: PF 0.99 at its live config strengthens the case to bench it (v3 item 3/16).

---

# Go-Live Verdict — Full-Book Synthesis (2026-08-19)

**Scope.** Four measurement arms (breakout, momentum, instrument/cost structure, horizon, mean-reversion) plus three adversarial reviews (cost-model, sample-size, data-validity). Where a reviewer refuted or weakened a claim, the corrected version is what appears below. Zero IG REST calls; all work on Yahoo + the local IG 5m candle archive.

---

## 1. VERDICT

**Neither answer the question was framed around is correct on its own, and the honest composite is uncomfortable: there *is* a real, statistically significant GROSS breakout edge when the book is pooled (+0.162R/trade at N=20, cluster-robust t = +4.32, n=1348; +0.191R at N=55, t = +3.85, n=676), and the measured cost base of ~0.14R/trade sits *inside* the 90% confidence interval of that edge at every horizon tested — so cost is the binding constraint in the precise sense that it consumes essentially all of the edge, leaving a residual of +0.019R (N=20) to +0.048R (N=55) per trade that is statistically indistinguishable from zero (t = +0.50 and +0.97).** The strategy choice is not the limit — momentum and mean-reversion were tested and mean-reversion is *adequately powered and conclusively dead* (symmetric-barrier hit rate 49.50%, 95% CI 48.08–50.93%, n=4737), while breakout is the only arm with a defensible gross signal. But "cost is the binding constraint" does not translate into "fix the cost and go live", because the per-market triage that would tell you *where* to trade cannot be done with this data: no single market on the book is significantly above PF 1.0 at 90% confidence, the family-wise p-value for the observed best market (Russell, net PF 1.47) is **0.72**, and the flat 0.286×ATR cost convention is wrong per-market by ±0.207 PF — larger than the entire 0.11–0.33 PF effect it was being used to decompose. **So: the bot is not "just breaking even" in the sense of having no edge — it has a gross edge roughly the same size as its costs. It is breaking even in the sense that the post-cost residual is unmeasurable, and the paper-trading year did not and could not measure it** (the −£180.16 / 100-trade live result gives t = −0.39, 90% CI [−£945, +£585]; a genuine PF-1.44 edge posts a losing 100-trade run 14% of the time). Going live now is a bet on a quantity measured with ±100% relative error against a drag measured with near-certainty.

---

## 2. Gross vs Net — the tables that carry the argument

### 2a. BREAKOUT, 730d, live `htf_resolution`, live profile stop (Yahoo)

Cost columns: **flat** = the established 0.286×ATR-at-median convention (= 0.143R); **own-ATR** = each trade charged its own entry ATR (data-validity B8 / cost-model #11); **live-faithful** = cost-model's explicit model of live entry mechanics (market entry at candle close + half spread, broker stop filled at level, gap-through at open, daytime spreads).

| Market | HTF | n | Gross PF | Net (flat) | Net (own-ATR) | Live-faithful | Gap-fill fixed | 90% CI on net (flat) |
|---|---|---|---|---|---|---|---|---|
| **Gold** | DAY | 109 | 1.775 | **1.443** | 1.445 | **1.847** | 1.424 | [0.86, 2.22] |
| **GBP/USD** | DAY | 103 | 1.613 | **1.330** | 1.288 | 1.072 | 1.317 | [0.84, 1.99] |
| US Russell 2000 | DAY | 44 | 1.749 | 1.471 | 1.420 | 1.137 | 1.343 | [0.71, 2.76] |
| Hong Kong HS50 | HOUR | 61 | 1.568 | 1.341 | 1.304 | 1.262 | 1.198 | [0.50, 2.52] |
| FTSE 100 | HOUR | 89 | 1.340 | 1.129 | 1.089 | 0.984 | — | [0.63, 1.81] |
| EUR/USD | DAY | 107 | 1.297 | 1.083 | 1.038 | 1.240 | — | [0.66, 1.66] |
| Dollar Index (DXY) | DAY | 116–118 | 1.189–1.219 | 0.990–1.015 | 0.953 | **0.631** | 0.989 | [0.64, 1.52] |
| Japan 225 | HOUR | 70 | 1.082 | 0.921 | 0.868 | 0.784 | 0.849 | — |
| S&P 500 | HOUR | 70 | 1.021 | 0.856 | — | **1.195** | — | — |
| NASDAQ 100 | HOUR | 69 | 0.917 | 0.773 | — | 0.831 | 0.688 | — |
| Wall Street | HOUR | 72 | 0.903 | 0.747 | — | 0.867 | — | — |
| Crude Oil | DAY | 117 | 0.821 | 0.705 | — | 0.777 | 0.645 | — |
| AI Index | HOUR | — | **no Yahoo ticker — UNMEASURED at 730d** | | | | | |

Three independent harnesses reproduced the gross/net(flat) columns digit-for-digit, so the arithmetic is not in dispute. The *spread between the cost models* — up to 0.404 PF (Gold) and 0.384 PF (DXY) — is.

**Correction to the brief's own baseline (HIGH, reproduced by two reviewers):** five of the nine quoted "730d at live configs" figures were DAY-HTF measurements of HOUR-HTF markets. At their real live resolution: Japan **0.92** (not 1.10), NASDAQ **0.77** (not 0.99), Wall St **0.75** (not 0.89), S&P **0.86** (not 0.88), HK **1.34** (not 1.09). Gold, Russell and DXY were quoted correctly.

### 2b. BREAKOUT, POOLED, in RISK units — the only adequately-framed test

10 markets, 730d, clusters = markets resampled as units.

| N | n | Mean GROSS R/trade | t (cluster-robust) | Cost R/trade | Mean NET R | t (net) | 90% CI on gross R | Cost inside CI? |
|---|---|---|---|---|---|---|---|---|
| 20 | 1348 | **+0.162** | **+4.32** | 0.143–0.146 | +0.019 | +0.50 | [+0.107, +0.229] | **YES** |
| **55 (live)** | 676 | **+0.191** | **+3.85** | 0.139 | **+0.048** | +0.97 | [+0.105, +0.269] | **YES** |
| 100 | 490 | +0.124 | +1.19 | 0.135 | −0.019 | −0.18 | [−0.037, +0.306] | YES |
| 300 | 254 | +0.454 | +1.31 | 0.130 | +0.311 | +0.90 | [−0.033, +1.094] | YES |

This is the single most important table in the package. It is the one place the "strategy or cost?" question has a determinate answer: **the gross edge is real; the cost is the same size as it; the residual is not measurable.**

### 2c. MOMENTUM (IG 5m archive preferred where n ≥ 13; Yahoo 5m/59d secondary)

| Market | Archive n | Archive gross | Archive net | Yahoo n | Yahoo gross | Yahoo net | Read |
|---|---|---|---|---|---|---|---|
| **Gold** | 44 | 1.62 | 1.47 | 40 | 1.45 | 1.33 | see reconciliation below — true value ≈ **1.0–1.14** |
| NASDAQ 100 | 33 | 2.41 | 1.81 | 16 | 1.39 | 1.05 | best in book; 90% CI **[1.00, 7.17]** touches 1.0; family-wise p = **0.666** |
| Wall Street | 26 | 1.53 | 1.02 | 8 | 1.67 | 1.27 | coin flip after cost, P(net>1)=0.50 |
| S&P 500 | 19 | 0.49 | 0.24 | 8 | 0.32 | 0.22 | both sources agree; but p = 0.83-class evidence, see §5 F4 |
| Japan 225 | 13 | 0.63 | 0.33 | 9 | 0.61 | 0.42 | both sources agree, negative |
| Hong Kong | 11 | 1.94 | 0.67 | 7 | 1.15 | 0.54 | unmeasurable |
| Russell / FTSE / AI Index / DXY | 7 / 5 / 5 / 6 | 2.12 / 3.23 / 1.06 / 0.38 | 0.71 / — / — / — | 3 / 6 / — / 11 | 2.60 / 0.41 / — / 0.29 | | **unmeasurable; sources contradict** |
| Crude 1h (not live arm) | — | — | — | 35 | 0.81 | 0.81* | negative |
| EUR/USD 1h (not live arm) | — | — | — | 23 | 1.16 | 0.59 | * |
| GBP/USD 1h (not live arm) | — | — | — | 24 | 1.36 | 0.40 | * |
| **POOLED live momentum** | **146** | **1.54** | **1.11** | **88** | **1.22** | **0.97** | straddles breakeven |

\* net repeats gross where the dealing-rules capture read bid == offer (spread MISSING, not zero): Crude, DXY, AI Index. Forex net columns use out-of-hours-widened spreads (GBP/USD 16.9 vs ~0.9 daytime) and are hard pessimistic bounds.

**Gold momentum reconciliation (three independent routes converge on break-even):** naive Yahoo 5m 1.45/1.33 → corrected for the engine's close-only stop check (intrabar pierces re-priced at −1R) **1.05 gross / 0.91 net, n=65** → IG archive with the live pullback-entry filter and intrabar exits **1.28 gross / 1.14 net, n=69** → **live paper record PF 1.00 over 59 trades.** The gap between backtest and live is a *backtest bug* (missed stop hits), not an execution problem.

### 2d. MEAN REVERSION (the only adequately powered arm)

| Pass | n | Gross PF | Net PF | Test statistic |
|---|---|---|---|---|
| IG archive 5m, 7 deep markets × 2 specs | 5807 | **0.864** | 0.535 | mean −0.935 bps/trade; market-clustered t = **−3.00** |
| Yahoo 59d 5m (source cross-check) | 2935 | 0.855 | 0.592 | t = −3.21 (uncorrected) |
| Yahoo 725d 1h (2-year premise test) | 3338 | 0.816 | 0.732 | t = −4.67 (uncorrected) |
| **Symmetric 1R-barrier direction test** | **4737** | — | — | **WR 49.50%, 95% CI 48.08–50.93% → max PF 1.04** |

Even under maximally conservative clustering (one market = one observation), the symmetric-barrier upper bound is 53.27% → **max PF 1.14**. A PF-1.3 mean-reversion edge is genuinely ruled out. Four deliberately generous variants (optimistic intrabar ties, no stop, symmetric barriers, 6h time stop) never produced anything above 1.16 on any arm.

### 2e. Statistical power — the frame for everything above

| Market | n (730d) | Net PF | Smallest net PF this n could detect (80% power, α=.05) | n needed to certify observed PF | ≈ years at current rate |
|---|---|---|---|---|---|
| Gold | 109 | 1.44 | **2.33** | 482 | 8.8 |
| GBP/USD | 103 | 1.33 | **2.12** | 600 | 11.6 |
| Russell | 44 | 1.47 | **3.59** | 335 | 15.2 |
| Hong Kong | 61 | 1.34 | 6.13 | 1047 | 34.3 |
| FTSE | 89 | 1.13 | 2.60 | 3770 | 84.7 |
| DXY | 116 | 1.02 | 2.08 | 202544 | 3492 |
| NASDAQ | 69 | 0.77 | 3.82 | 934 | 27.1 |

**Not one market has an observed PF within reach of its own detection threshold.** Per-trade kurtosis 5.4–47.8, skew 1.7–5.9.

---

## 3. Go-live shortlist

**By the stated standard — "PF > 1 NET at realistic cost with n large enough to believe" — the shortlist is EMPTY.** No market on this book meets all three conditions. That is the honest answer and I am not going to dress it up.

What can be said, in descending order of evidential quality:

**Gold breakout (`CS.D.USCGC.TODAY.IP`, DAY HTF, N=55) — the only market that survives every lens.**
- n=109, the second-largest clean breakout sample.
- Net PF 1.443 (flat charge) / 1.445 (own-ATR) / 1.449 (de-drifted for GC=F futures carry, measured at +1.61%/yr vs GLD) / 1.424 (gap-fill corrected) / **1.847 (live-faithful cost model, P(PF>1) = 0.98, 90% CI [1.14, 2.88] — the only market whose CI excludes 1.0 from above).**
- Total honest execution cost measured at **0.012R**, i.e. **8% of the flat charge** — Gold is the cheapest market on the book to trade, and the only one where the entry-ATR correction goes the *right* way (entry/median ATR ratio 0.941).
- 100% session coverage on Yahoo (15.7 bars/day vs IG's 17.0); archive OHLC fidelity confirmed (close correlation 0.99309, Donchian-55 channel width within 1.5% of IG's).
- **Against it:** one-sided p = 0.088 (fails α=0.10); drop-top-3 → 0.97, which is *exactly the median* of what a genuine PF-1.44 edge produces at n=109 (so that test is uninformative, not damning); n=109 can only detect PF ≥ 2.33; and it carries a real sizing defect (§4).

**GBP/USD breakout (`CS.D.GBPUSD.TODAY.IP`, DAY HTF) — second, with a wider cost-model spread.**
- n=103; net PF **1.072 to 1.330** depending on cost model — the cost-model reviewer's live-faithful run costs it most of its headroom (measured entry gap +0.107R vs the +0.0397R pooled). One-sided p = 0.130.
- Methodologically the cleanest FX row: 100% session coverage, IG/Yahoo hourly-return correlation 0.987, channel width within 1.6%.
- Its "0.06 PF recent collapse" in the archive is a **measurement artefact** and should be struck (see §5 F9).

**Everything else fails on at least one hard criterion:**
- **Russell 2000** — highest headline headroom (1.471) and the *worst-evidenced row on the book*: n=44, 44.6% session coverage, −0.128 PF from the gap-fill fix, 1.137 under the live-faithful model, and a 22-day archive that cannot even seed a daily EMA21. Do not promote.
- **All seven index rows (S&P, NASDAQ, Wall St, FTSE, Japan, HK, Russell), breakout AND momentum — STRIKE, do not adjust.** Yahoo sees 43.3–89.0% of the bars inside the bot's own trading window and 56.1–93.0% of the price movement; on IG-native data **42.6% of breakout entries fire in hours Yahoo cannot see**, and those entries are *worse* (gross PF 0.43 vs 0.57). The rows undercount live trades ~3× (134 vs 42 in the ground-truth test). N_eff halves the error but does not close it.
- **DXY** — the widest disagreement in the package: 0.990–1.015 flat, 0.953 own-ATR, **0.631 live-faithful with P(PF>1) = 0.04, CI [0.37, 0.96]** (significantly *below* 1). But the 7.1-pt spread driving that is *derived by inverting a screener ratio, never measured*; at zero spread it reads 1.134. **One free mid-session `get_market_info` call decides whether DXY is the book's best marginal case or its worst market. This is the highest-leverage missing measurement anywhere.**
- **AI Index** — genuinely unmeasured (no Yahoo ticker; n=10 on archive; 18.7% of its resampled 1h bars are stray out-of-session flats). Keep shadow.
- **Crude** — 0.705–0.777, n=117. Its `breakout-shadow` demotion stands as a *decision rule*, though not as a proven finding (§5 F4).

---

## 4. What the cost base would have to become

### 4a. Pooled — the arithmetic requirement

At N=55 the pooled gross edge is **+0.191R/trade** and cost is **0.139R/trade** — cost is **73% of the gross edge**. For the net residual to reach even half the gross edge, cost would have to fall to ≈0.095R/trade, a **~32% reduction**. To reach a residual of +0.10R/trade (the level the power table says needs 2,400 trades to certify), cost would have to fall to ≈0.09R.

**Is that reachable?** Partly, and the decomposition says where:
- The **entry-timing gap** — the component the 0.286×ATR charge was built to represent — measures **+0.0397R pooled (SE 0.0120, 90% CI [0.020, 0.059]R = [0.040, 0.119]×ATR)** over 1,034 mechanically-computed entries. The adopted charge sits ~9 SE above that. The n=21 live sample that produced 0.286 has its own 90% CI of **[0.0, 0.58]×ATR** — the two estimates are statistically indistinguishable (t = 1.21, p ≈ 0.23), but the point estimate may be roughly **double the truth**.
- The **gap-through exit slip** measures **0.000–0.097R (mean 0.038R)**.
- The **spread** is fixed-in-price and therefore ranges **51× across the book** as a fraction of risk: half-spread/(2×ATR) runs **0.0035R (NASDAQ) to 0.1789R (DXY)**.

So honest per-market execution cost, in R:

| Gold | Wall St | S&P | NASDAQ | EUR | Crude | FTSE | GBP | HK | Russell | Japan | **DXY** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.012 | 0.009 | 0.054 | 0.077 | 0.084 | 0.091 | 0.145 | 0.146 | 0.157 | 0.219 | 0.239 | **0.372** |
| 0.08× | 0.06× | 0.37× | 0.54× | 0.59× | 0.64× | 1.01× | 1.02× | 1.09× | 1.53× | 1.67× | **2.60×** the flat charge |

**A 41× range against a flat 0.143R charge.** Median 0.118R. The flat charge over-charges Gold by 12× and Wall Street by 16×, and under-charges DXY by 2.6×.

### 4b. Concrete per-market requirements

| Market | The binding cost/structure problem | What would have to change |
|---|---|---|
| **DXY** | Round-trip spread ≈7.1 pts on a ~19.9 pt stop = **35.8% of risk** (the single worst on the book). Separately, the stop is **floor-bound on 98.8% of bars** (20-pt effective floor vs 1.8×ATR(15m) ≈ 6.4; 2×ATR(1h) = 14.1) — the ATR risk model is *inert*. | Spread would need to be **~3× tighter (7.1 → ~2.3 pts)** to reach the book median cost. But the spread is derived, not measured — **measure it first**. The floor-bound stop is unfixable without a wider frame. |
| **Gold breakout** | Not a spread problem — a **size** problem. `min_deal_size = 1.0` forces **£32.34 risk = 1.38× the £23.50 target and 72% of the £45 cap**; the cap trips whenever ATR(1h) > 22.5, which is **10.3% of bars — by construction the highest-volatility setups**, i.e. adverse selection against exactly the trades the 1.44 PF was earned on. | Either accept 1.38× intended risk, or raise `max_risk_gbp` above ~£45 to stop the adverse-selected skips. IG's minimum cannot go below 1.0, so sizing correctly at £23.50 is arithmetically impossible. **Gold momentum is fine** (floors to size 3.0 at £20.25, 0% skip). |
| **Japan 225** | **Unresolved and decisive.** `dealing_rules.csv` says `minDealSize = 0.50` → forced risk **£96.99 = 2.2× the cap → 97.1% of momentum bars and 100% of breakout bars silently cap-skip.** Commit `3478456` (2026-06-29) records IG's live value as **0.04** → £23.28, viable. | **Verify the field before anything else.** Caveat from data-validity: the archive window is a Japan volatility outlier (90th–97.9th percentile); at median vol forced risk ≈**£48**, still 7% over the cap, not 116%. The failure mode is silent — the market just goes quiet. |
| **Hong Kong** | Min stop floor 40.5 = **1.44× the median 5m ATR**, so **72% of a 2×ATR stop is floor, not choice**; binds on 47.2% of bars. Spread unmeasured in session (30.0 capture is 13h outside its window). | Even charging the full out-of-session 30.0 spread, live-faithful reads 1.206 — so spread is probably *not* the problem; the stop floor is, and it is IG's, not config's. |
| **Momentum, all markets** | The problem is **frequency, not per-trade size**. Gold momentum costs 0.050–0.063R/trade but fires ~376 times/yr = **19–24R/yr of cost**; Gold breakout N=55 costs 0.176R/trade but only 54.5 times/yr = **9.6R/yr**. The cheaper trade is a 2–3× more expensive year. | Momentum needs a *selectivity* fix, not a spread fix. |
| **Five markets** | `config.min_stop_distance` is **below** IG's live minimum (FTSE 1.0 vs 8.0; Wall St 4.0 vs 12.0; NASDAQ 4.0 vs 8.0; Japan 20 vs 40; HK 20 vs 40; Russell 1.0 vs 2.0). Only the order-time clamp at `main.py:1699` prevents `ATTACHED_ORDER_LEVEL_ERROR` rejections. | Any sweep or sizing calc using `config.min_stop_distance` understates the floor by up to 8×. Fix the config to match reality. |
| **Everything held overnight** | **DFB overnight financing on notional is charged by no backtest in this repo.** Implied notional/risk leverage: 1304× (S&P momentum), 1279× (Wall St), 1244× (EUR/USD); on breakout stops 619× (EUR), 517× (GBP), 498× (DXY). At an assumed 7.5%/yr this is **2.7–12.7% of 1R per calendar day**, i.e. 20–60% of 1R over a typical 5-day breakout hold, versus 14.3% for the one-off entry slip. | This is the largest unmodelled cost in the package and it biases every long-hold result **optimistically**. Rate is assumed; mechanism is certain. |

### 4c. Where cost genuinely is *not* the answer

**Horizon extension does not amortise cost.** Under an ATR-scaled stop, cost/risk is a mathematical constant (0.286 ÷ 2.0 = 0.143R) at every N — measured 0.146 / 0.139 / 0.135 / 0.130 / 0.130 across N=20…300. Stretching N to 300 saves 163.1R of cost but gives up 103.0R of gross; holding cost/trade fixed at the N=20 level changes net PF by ~0.02. And time-in-market *rises* with N (33.0% → 43.1%), so "trade less" does not mean "be exposed less". The apparent N=300 advantage is refuted twice over: fraction-matched trade removal reverses the direction (at a matched 3.9% removal, N=300 reads 0.75 vs N=20's 0.66), and splitting by data quality shows **the entire long-horizon signal lives in the seven session-blind index markets** (faithful-data pooled ladder: 0.89 / 1.07 / 1.01 / 1.03 / **0.88 worst at N=300**; session-blind: 0.91 / 1.00 / 0.87 / 1.12 / **1.06**).

---

## 5. Findings

### HIGH confidence

**F1. Mean reversion in the ranging regime is dead, and this is the only adequately-powered conclusion in the package.** Symmetric-1R-barrier hit rate 49.50%, 95% CI 48.08–50.93%, n=4737 — geometry-free, immune to every data mismatch elsewhere. Even one-market-one-observation clustering caps the achievable PF at 1.14. Pooled gross 0.864 (archive 5m), 0.855 (Yahoo 5m), 0.816 (Yahoo 725d 1h) — three passes, two sources, two timeframes. **Do not build the mean-reversion arm.** The bot's ~73% "ADX too low" HOLD rate (independently confirmed: median 74.0% of archive bars below the market's own ADX floor; and 72.0% of GBP/USD bars blocked by ADX alone in the harness) is correct behaviour, not a missed opportunity.

**F2. The pooled breakout gross edge is real and significant; the post-cost residual is not.** +0.162R (t=+4.32, n=1348) and +0.191R (t=+3.85, n=676) gross; +0.019R and +0.048R net (t=+0.50, +0.97). Cost sits inside the gross 90% CI at every horizon. Twelve individually-insignificant markets all leaning the same way are not twelve null results — but neither is the residual a measured profit.

**F3. No individual market is significantly profitable net of cost at 90% confidence.** Reproduced independently by two reviewers to ~1pp. Best one-sided p: Gold 0.088, GBP/USD 0.130, Russell 0.157. Under a global null of zero edge everywhere, the **median best-of-12 net PF is 1.62 — higher than the observed best (1.47)**; family-wise p for Russell = **0.72**.

**F4. The HIGH-confidence *negative* verdicts ("NASDAQ / Wall St / Crude have no gross edge, unsaveable by execution") are not supported.** Gross-side p-values: NASDAQ **0.831**, Wall St **0.753**, Crude **0.607**, S&P **0.952**; every 90% CI contains both 1.0 *and* 1.4. Under a global null the median *worst*-of-12 t is −2.12; the observed worst is −0.55 (family-wise p = 0.99) — the book's negative tail is *less* negative than chance produces. Separately, at live entry mechanics with zero spread, S&P reads **1.243** and NASDAQ **1.043**. "Don't trade unproven markets" remains a sound *decision rule*; "these markets have no edge" is not a *finding*.

**F5. The flat 0.286×ATR charge is unbiased pooled but reorders the book per-market.** Mean Δ vs the live-faithful model = **−0.015 PF**; mean |Δ| = **0.207 PF**; Spearman ρ between rankings = **0.65**. S&P moves +5 ranks, DXY −5, Russell −4. The *error in the cost model* exceeds the entire 0×→1× cost effect (0.11–0.33 PF) the package was decomposing. **The pooled conclusion survives; the per-market triage does not.**

**F6. Execution cost is three separable things, not one scalar.** (a) ATR-proportional entry gap, **0.079×ATR pooled** (not 0.286); (b) ATR-proportional gap-through exit slip, 0.000–0.097R; (c) fixed-in-price spread ranging **51×** as a fraction of risk (0.0035R NASDAQ → 0.1789R DXY).

**F7. Four code-level defects, all confirmed, all worth fixing regardless of the go-live decision.**
- `src/backtest.py` checks stops on the **CLOSE only**, so bars that pierced the stop intrabar and recovered are booked as still-open. Re-pricing: Gold 5m gross 1.52 → **1.05**; Gold 1h 2.40 → **1.53**. This is the term that reconciles Gold momentum's backtest to its live PF 1.00.
- `src/backtest.py:363` selects the HTF row with `date <= current_time` — the bar still *forming*. Look-ahead. Effect on PF is unsigned (median +0.03) but it changes trade counts materially (EUR/USD 30 vs 23; Crude 39 vs 35). Still shipping.
- `breakout_sim` gap-adjusts **entries** but fills stop/trail **exits at the exact level even when the bar opened through it** — a free lunch on gappy cash indices. NASDAQ 0.773→**0.688**, HK 1.341→**1.198**, Russell 1.471→**1.343**, Japan 0.921→**0.849**; Gold/DXY/GBP barely move (2–3 affected trades each).
- The momentum arm's "re-price stop exits at the candle close" correction is **wrong**: the bot attaches a *non-guaranteed broker stop at order time* (`main.py:1817-1821` → `client.open_position(stop_distance=…)`, `guaranteed_stop=False`), which fills at the level and only slips on gaps. Measured bar-to-bar gap on IG-native 5m: mean 0.028–0.063×ATR, exceeding 0.5×ATR on 0.4–0.9% of bars — **8–30× smaller than charged**. Gold momentum's "1.45 → 1.23 for realistic fills" should read ≈**1.45 → 1.43**.

**F8. The seven index rows cannot be settled with Yahoo data and should be struck, not adjusted.** Yahoo cash proxies deliver 4.6–6.2 bars/calendar-day vs IG's ~17. Yahoo sees only **43.3% (S&P/NASDAQ/Wall St), 44.6% (Russell), 74.8% (Japan), 75.0% (HK), 89.0% (FTSE)** of the bars inside the bot's own trading window, and **42.6% of IG-native breakout entries fire in hours Yahoo cannot see** — and those are *worse* entries, so the rows are optimistically selected as well as under-powered. Ground-truth test: session-only data undercounts live trades **3×** (42 vs 134) and produces a mean absolute per-market PF error of **1.04** vs truth. N_eff cuts that to 0.15 but still misses per-market (FTSE truth 0.27 vs N_eff 0.09).

**F9. "The strategy has been gross-negative through the paper-trading period" is a measurement artefact.** Every DAY-HTF archive figure was produced by resampling a 67-day intraday archive into daily bars for the HTF gate. With a real daily series: **GBP/USD 0.06 → 1.14**, EUR/USD 0.28 → 1.00, Gold 0.49 → 0.81. Russell and DXY have **22 calendar days** of archive and cannot seed a daily EMA21 at all. Yahoo over the identical window gives **Gold 1.21 and GBP/USD 2.07** (the breakout arm reported 0.25 and 0.20 — those do not reproduce in any of 16 configuration cells). Mechanism: at n≈10 both sources fire the same trades on the same dates and differ on *one exit* (Gold 06-17 18h SHORT: archive +2.00% vs Yahoo +6.16%, which is the entire 0.81-vs-1.21 difference).

**F10. The IG candle archive is faithful, and the "streaming clips highs/lows" worry is refuted.** 3,194 matched 5m bars: archive/Yahoo median range ratio S&P 1.066, NASDAQ 1.128, Gold 0.995; close correlation 0.99998/0.99998/0.99309. No synthetic flat filler at any London hour for the 7 deep epics. The brief's "known hole 07-17..07-20" **does not exist** (07-17 has 266 bars, 07-20 has 265; only the Sunday-evening session of 07-19 is missing, 13 bars).

**F11. Instrument mismatch (Yahoo proxy vs IG DFB) is NOT a material problem for Gold, FX, DXY or Crude.** GC=F-vs-spot carry measured at +1.61%/yr (≈+1.2% net of GLD's fee); de-drifting moves Gold breakout **1.443 → 1.449**, and at a deliberately excessive 4%/yr **1.459**. IG-vs-Yahoo 1h channel-width ratios 0.986–1.019; hourly-return correlations 0.962–0.987. **The index problem is 100% session coverage and 0% instrument.**

**F12. Cost cannot amortise with holding period under an ATR-scaled stop.** 0.286 ÷ 2.0 = 0.143R at every N — arithmetic, not statistics.

**F13. Structural constraints, not spread, bind on this book.** At daytime spreads where measured or documented, momentum round-trip cost is **3.6–15.2% of 1R** (NASDAQ 3.6, Crude 4.1, Gold 7.6, GBP 7.6, EUR 10.8, AI 15.2) — survivable. Meanwhile min-stop floors consume **280% (DXY), 72% (HK), 64% (Russell), 50% (FTSE)** of a 2×ATR stop, binding on 98.8% / 47.2% / 36.9% / 0.2% of in-window bars, and min deal size forces **£96.99 (Japan) and £32.34 (Gold breakout)** against a £23.50 target and £45 cap.

**F14. The "drop the top-3 trades" test has essentially no discriminating power at these sample sizes and should stop being cited as evidence.** Drawing n from a population whose *true* PF equals the market's own observed value (edge REAL by construction): Gold's observed drop-3 of 0.97 sits at the **median (0.98)** of that distribution; GBP/USD's 0.99 at the median (1.00). P(drop-3 < 1.0 | edge is real) = **0.52 (Gold), 0.51 (GBP), 0.64 (Russell), 0.80 (FTSE)**; P(drop-top-1 < 1.0 | edge real) = **0.79 at every N**. It is a property of fat tails at n≈100, not of these strategies.

**F15. `min_stop_distance` does not contaminate the breakout results.** DXY tested explicitly: gross/net 1.189/0.990 at min_stop 0.0, identical at IG's live 0.10 floor, 1.177/0.988 at the config's 20.0 (which binds on 50.7% of bars but moves PF by 0.01). Elsewhere 2×ATR exceeds the config floor by 1–2 orders of magnitude.

**F16. Where n is large the two data sources agree; where n is small they contradict.** Agree (n≥13): S&P 0.32/0.49, Japan 0.61/0.63, Wall St 1.67/1.53, Gold 1.45/1.62. Contradict (n≤7): FTSE 0.41/3.23, HK 1.15/1.94, Russell 2.60/2.12. This is itself the strongest evidence that the small-n rows are noise.

### MEDIUM confidence

**F17. Gold breakout is the single best-evidenced market and the only one that survives every cost model tried** (0.012R total execution cost; live-faithful 1.847, P(PF>1)=0.98, CI [1.14, 2.88]; carry-corrected 1.449; gap-fill-corrected 1.424). MEDIUM rather than HIGH because it still fails a conventional significance test on the flat model (p=0.088) and n=109 cannot detect anything below PF 2.33.

**F18. DXY is either the book's best marginal case or its worst market, and one free measurement decides which.** Live-faithful 0.631 with CI [0.37, 0.96] (significantly below 1) — but driven entirely by a **derived, never-measured** 7.1-pt spread. At zero spread it reads 1.134.

**F19. Yahoo "re-fetch jitter" is not jitter — it is the 730d→725d fallback firing non-deterministically.** Three fresh fetches: EUR/USD gross 1.297 / 1.297 / **1.448** (n=107/107/106); GBP/USD 1.613 / 1.613 / 1.585. **Dropping 5 days (1% of bars) moves EUR/USD by 0.151 PF** — 5× the ±0.03 tolerance the breakout arm quoted, and EUR/USD sits 0.08 from breakeven.

**F20. The archive window's volatility regime is not representative for several markets, and two arms disagree on how badly.** DXY / EUR/USD / GBP/USD sit at the **21st percentile (instruments arm) or the 0th (data-validity arm)** of 730d 1h ATR — i.e. their cost ratios are pessimistic, possibly maximally so. Japan sits at the **88.5th (instruments) / 90th on daily range / 97.9th on 1h (data-validity)** — its cap-skip magnitude is inflated. Others: NASDAQ 72.9–85.3, Crude 77.2–78.9, FTSE 70.5–71.8, HK 55.9–56.4, Gold 56.8–63.3, S&P 50.7–51.6, Wall St 43.2–47.1, Russell 36.8–44.3.

**F21. The paper-trading year has not measured the bot.** −£180.16 over 100 trades at the measured pooled per-trade dispersion (sd = 1.98R on 676 N=55 breakout trades) and £23.50 risk → **t = −0.39, 90% CI on the 100-trade total = [−£945, +£585]**. Halving the dispersion assumption still gives t = −0.77. A genuine PF-1.44 edge posts a losing 100-trade run **14%** of the time.

**F22. Restricting the IG archive to Yahoo-visible hours removes 32–52% of momentum trades and lowers gross PF in 5 of 6 clean cases** (NASDAQ 2.41 n=33 → 1.97 n=16; Wall St 1.53 n=26 → 1.26 n=16; Japan 0.63 → 0.51; S&P 0.49 → 0.50; HK 1.94 → 1.94; Russell 2.12 → 2.00). The Yahoo momentum rows for three of the six live momentum markets are drawn from 43% of the live window's bars, and the bias runs **low**, not high.

**F23. The 67-day archive has no power to confirm or deny a 730-day result.** Rolling 67d gross PF is below 1.0 in **43–87% of the last two years even for markets whose 730d PF exceeds 1** (S&P median 0.23 / 76% below 1; HK 0.33 / 87%; FTSE 1.20 / 43%; Gold 1.77 / 24%; GBP 1.73 / 24%). The observed archive readings sit at incoherent percentiles (S&P's 0.38 at the 67th, HK's 0.88 at the 87th, GBP's and EUR's at the 0th). There is no "recent regime" story in these data — there is a 10-trade-per-market estimator.

**F24. `min_confidence` sweeps, per-EPIC parameter search, ADX ceilings, leg filters, swing proximity and breakout profit-protection remain refuted** (pre-existing findings, not re-tested here, but nothing in this work contradicts them). The recurring pattern — intuitive "improvements" that clip the tail — is corroborated by F14's demonstration that tail trades carry the observed edge.

### LOW confidence

**F25. The 0.286×ATR charge may under-charge the Asian/UK index markets.** HK's captured spread alone is 86% of the whole charge, FTSE 60%, Japan 50%. Arithmetically correct, but the capture is 13h out of session and even charging it in full HK still reads 1.206 live-faithful. **The genuinely under-charged market is DXY at 2.60× the flat charge, and it is not on that list.**

**F26. Sub-hourly entry delay (Gold at :05, DXY at :15) is not a cost.** Archive-measured drift from the 1h close to the actual entry minute: signed mean **+0.003 to +0.012R** (unbiased), but |mean| 0.17–0.22R, p90 0.36–0.48R — large *noise*, no systematic cost.

**F27. Crude's 2026-06-25 cost-based condemnation does not transfer to its current 1h config** (1h ATR 68 pts vs a documented 2.8-pt daytime spread = 4.1% of 1R). But the Crude archive is **two disjoint segments with a 650.5-hour hole (2026-06-25 → 2026-07-22) across which the price jumps 6888 → 8735 (+26.81%)**, so every rolling ATR and Donchian channel straddling the join is invalid, and the archive-derived ATR is not well defined. The 730d Yahoo verdict (0.705–0.777) stands on edge grounds regardless.

---

## 6. GAPS — what could not be measured

**Measurement gaps that would change verdicts if closed:**

1. **DXY's daytime spread is DERIVED, never measured** (inverted from a screener ratio of unstated timeframe). It swings DXY's live-faithful PF from 0.631 to 1.134. **One free mid-session `get_market_info` call. Highest-leverage missing datum in the package.**
2. **Japan 225's `minDealSize` is contradicted**: `dealing_rules.csv` says 0.50, commit `3478456` says 0.04. The verdict flips between "97% of signals silently cap-skipped, effectively untradeable" and "fully viable". Resolve from the live container's journal / `rejected_signals` table.
3. **Daytime spreads are unmeasured for 6 of 13 markets** (S&P, Russell, Wall St, FTSE, Japan, HK). All 13 CSV rows were captured at 21:50 UTC, outside every market's own window bar AI Index (which returned bid == offer). Both sanctioned derivation routes failed: the archive stores MIDs only (`src/streaming.py` builds from (bid+offer)/2), and `logs/ig_bot.log` locally is an 8.8KB stub from 2026-02. Fix: grep the container for `[ACTIVE] … ATR/Spread=` lines that `main.py:651` already writes.
4. **AI Index is genuinely unmeasured** — no Yahoo ticker, n=10 on archive, and 18.7% of its resampled 1h bars are stray out-of-session flats. Do not act on its "0.04 PF" in either direction.
5. **The live trade journal was never reachable** (it lives on the VPS). Nothing here confirms that predicted Japan cap-skips or Gold's £32.34 breakout risks actually appear in the live record, and the −£180.16/100 baseline could not be bucketed by market or by config era.

**Structural gaps that bound the whole exercise:**

6. **Statistical power is the binding constraint, not cost accounting.** The study is under-powered by 4–40× in n. Resolving a +0.10R/trade edge at 80% power needs **~2,400 trades**; at N=55 the book generated 676 in 730 days (≈338/yr), i.e. **~7 years**.
7. **The seven index rows cannot be settled with any locally available data.** Settling them needs an IG-native 730d frame (impossible without burning the REST allowance) or a far longer shadow-observer record.
8. **DFB overnight financing is modelled nowhere.** 2.7–12.7% of 1R per calendar day at an assumed 7.5%/yr; forex is tom-next and can be positive on one side. It biases every long-hold result optimistically and is the largest single unmodelled cost.
9. **The backtest engine implements a simpler strategy than the bot runs**: no break-even stop (`breakeven_trigger_pct` / `breakeven_lock_pct`), no ATR trailing stop (`atr_trail_mult`), no Gold pullback-entry arming in the Yahoo path. Direction of bias is not determinable a priori.
10. **The correlation-cluster filter is enforced live** and blocks 2nd+ same-direction entries across the six grouped equity indices within 15 minutes. It is cross-market and cannot be applied per-market, so index trade counts are an upper bound. `MAX_POSITIONS=8` slot competition is likewise unmodelled.
11. **In-sample contamination.** Strategy parameters were read from `config.py`, but they were fitted by the owner over months on largely this same data — most acutely Gold (EMA 3/8/21, ADX 35, RSI 85/15). This biases gross PF **upward** and *strengthens* the "gross ≈ 1 means no edge" readings.
12. **Cost is charged at the sample-median ATR, not each trade's own.** Breakout entries fire at 1.08–1.54× median ATR (median 1.24), so the flat charge under-charges by 0.03–0.05 PF in 12 of 13 markets. Gold is the sole exception (ratio 0.941).
13. **Forex mean-reversion was never tested** (archive holds only ~1,270 1h bars, no 5m). It is plausibly the most mean-reverting and cheapest corner of the book — the one place a ranging edge could still hide.
14. **A 5m out-of-sample period does not exist locally.** The Yahoo 59d 5m pass *overlaps* the archive window; it is a source cross-check, not an independent period.
15. **Bootstrap CIs resample trades i.i.d.**, ignoring serial dependence and shared macro regimes across the ten markets. True CIs are **wider** than reported, so every non-significance verdict is if anything understated.
16. **RESEARCH.md step 5 was not executed by the measurement agents** (their harness forbade writing .md files). This document is the persistence step; paste it into `research_notes.md`.

---

## 7. RECOMMENDATION ON GOING LIVE

### The recommendation

**Do not go live on the book as it stands. Do not shut it down either.** The correct action is a narrow, pre-committed, size-limited live experiment — or continued paper trading — depending on whether the owner is prepared to *pay* for data he cannot otherwise obtain.

### What the numbers actually imply, in pounds

Taking the pooled N=55 figures at face value and scaling by the current £23.50 risk-per-trade and 338 trades/yr *(derived arithmetic from the measured pooled R-values; see caveats)*:

| | Per trade | Per year | On a £9.4k account |
|---|---|---|---|
| Gross edge | +0.191R = +£4.49 | +£1,517 | +16.1% |
| Measured cost | −0.139R = −£3.27 | −£1,104 | −11.7% |
| **Net (point estimate)** | **+0.048R = +£1.13** | **+£381** | **+4.1%** |
| **Net (90% interval)** | **[−£0.80, +£3.06]** | **[−£270, +£1,033]** | **[−2.9%, +11.0%]** |

Caveats that all push the same way: the seven session-blind index rows undercount live trades ~3×, so the trade count is uncertain; DFB overnight financing (2.7–12.7% of 1R/day) is subtracted from none of the above; `MAX_POSITIONS=8` and the correlation filter would reduce the realised count; and the parameters are in-sample. **The central estimate is a low-single-digit-percent annual return with an interval that includes meaningful loss.**

### Honest framing of the bet

- **What is known with near-certainty:** the cost drag, ~0.14R/trade (the entry-timing component is arithmetic; the spread component is fixed and measurable).
- **What is known with ±100% relative error:** the gross edge, +0.16 to +0.19R/trade with a standard error of ±0.08.
- **What is not known at all:** the residual, +0.02 to +0.05R/trade with the same error bar — which *is* the entire P&L.
- **What no further analysis can fix:** only more trades resolve this. The requirement is ~2,400 trades ≈ 7 years at the current rate. No amount of additional cost accounting, parameter work, or backtesting will settle it, and the four arms plus three reviews here are the demonstration of that.

### If going live anyway — the minimum defensible version

1. **Take the three free measurements first.** They are zero-cost and two of them flip verdicts: (a) a mid-session `get_market_info` sweep for daytime spreads on DXY, S&P, Russell, Wall St, FTSE, Japan, HK; (b) Japan's real `minDealSize`; (c) an audit of the live journal for Japan cap-skips and Gold's actual per-trade risk. **Do not go live before (a) and (b).**
2. **Trade Gold breakout only, possibly plus GBP/USD breakout.** These are the only two markets that survive session-coverage, instrument-fidelity, cost-model and gap-fill scrutiny, and they are the two with the best (though still not significant) evidence. Gold: net PF 1.42–1.85 across every cost model, 0.012R execution cost, n=109, p=0.088. GBP/USD: 1.07–1.33, n=103, p=0.130.
3. **Strike the seven index rows from the decision entirely.** They are measured on 43–89% of the bot's own trading window, undercount live trades ~3×, and carry a gap-fill subsidy worth up to −0.14 PF. Russell in particular — the highest headline headroom on the book — is the single worst-evidenced row (n=44, 44.6% coverage, 22-day archive). Leave them shadow.
4. **Fix Gold breakout's sizing before trading it.** `min_deal_size = 1.0` forces £32.34 = 1.38× intended risk and cap-skips the highest-ATR 10.3% of setups — adverse selection against exactly the trades the edge lives on. Either accept the 1.38× or raise the risk cap; do not leave it silently skipping.
5. **Size the experiment as a research budget, not as an investment.** Pre-commit a hard drawdown stop (e.g. 30 trades' worth of risk) and a review date, and understand that even at completion the sample will not distinguish the edge from zero.
6. **Fix the four backtest defects (F7) regardless.** Every number the repo produces going forward depends on them, and one of them (close-only stop checking) is the term that reconciles Gold's backtest to its live record.

### What would change this recommendation

**Upward:** a measured DXY daytime spread near 2 pts (DXY goes from worst market to a live candidate); Japan's `minDealSize` confirmed at 0.04 (restores a market); an IG-native 730d index frame or 12+ months of shadow-observer record on the seven index markets (they are currently *unknown*, not *bad*).

**Downward:** the live-faithful cost model being closer to truth than the flat charge for GBP/USD (1.330 → 1.072) and Russell (1.471 → 1.137); DFB financing being charged properly on multi-day breakout holds; or Gold's `min_deal_size` skips proving more adversely selected in the live record than the 10.3%-of-bars estimate.

### The one thing to hold onto

The mean-reversion result is the only conclusion in this entire package with adequate statistical power, and it is a **negative**: there is no edge in the 73% of the time the bot sits out. That is a real, valuable answer — it tells you the idle time is correct behaviour and closes off an entire line of development. Everything else here is a statement about what cannot yet be known.
---

## POST-SYNTHESIS CORRECTIONS (main session, 2026-08-19, from the live journal)

**GAP 2 RESOLVED — Japan 225 is NOT cap-skipping.** The synthesis flagged a contradiction
between `dealing_rules.csv` (minDealSize 0.50 → £96.99 forced risk → "97% of signals
silently skipped, effectively untradeable") and commit `3478456` (0.04 → viable). The live
journal settles it: **Japan has traded 9 times at sizes 0.04–0.16 with risk £10.34–£22.15**,
all inside the £23.50 target.

    #309 SELL size=0.08 stop 176.1pt risk £14.08     #287 SELL size=0.08 stop 276.9pt risk £22.15
    #305 BUY  size=0.08 stop 229.4pt risk £18.35     #286 BUY  size=0.12 stop 160.3pt risk £19.23
    #304 BUY  size=0.16 stop 131.1pt risk £20.97     #269 BUY  size=0.04 stop 475.4pt risk £19.01

The 0.5 minimum IS real but intermittent — `rejected_signals` holds exactly **2** Japan
cap-skips ("Min size 0.5 × stop 160.6 / 228.4"), against 9 completed trades. So the effect
is occasional, not structural. **Japan's viability verdict reverts to VIABLE**; the
"untradeable" branch is refuted. Same pattern for Hong Kong (3 skips at min size 0.5).

**Gold breakout's sizing defect CONFIRMED live**, and slightly worse than modelled. All 7
Gold breakout trades ran at size 1.0 (the floor) with risk **£33.39–£37.68**, mean ≈£35.0 —
the synthesis modelled £32.34. That is **1.49× the £23.50 target** and 78% of the £45 cap,
on every single trade, not just high-ATR ones. Gold momentum is unaffected (sizes float).

**Cap-skips are rare book-wide** — the whole `rejected_signals` size/cap population is ~16
rows across FTSE (3), NASDAQ (5), AI Index (4), HK (3), Japan (2), Gold (1). The "silent
cap-skip" failure mode is real but small, and it does NOT invalidate any market.

**GAP 1 (DXY daytime spread) remains OPEN** — it needs a mid-session `get_market_info`
call and the market was closed at the time of writing. It is still the highest-leverage
missing datum: it swings DXY between live-faithful PF 0.631 and 1.134.

**Correction owed to the workflow's own input:** the ground-truth context I supplied listed
"breakout 730d at live configs" using the DAY column for all nine markets, when only Gold,
Russell and DXY are on DAY. The reviewers caught it. Correct live-config figures are
Japan **0.92**, NASDAQ **0.77**, Wall St **0.75**, S&P **0.86**, HK **1.34** (not 1.10 /
0.99 / 0.89 / 0.88 / 1.09). This makes the index rows *worse* than briefed, except HK
which is better — and it does not change the verdict, since F8 strikes those rows anyway.

---

## 2026-08-19 — Alorse pinescript-strategies: catalogue + port selection (selection phase only)

**Question.** Of the ~48 Pine strategies in `Alorse/pinescript-strategies`, which contain a
mechanism the bot has never tested, and which of those have a *structurally* better cost
profile than Donchian breakout (54 trades/yr) or EMA/RSI/ADX momentum (~376 trades/yr)?

**Method.** Fetched all 74 `.pine` files (GitHub API tree → raw), read the source (the
README has no specs). Classified each against the two live families. Then ran a
**signal-rate probe only** (`scratchpad/rate_probe.py`, Yahoo 1h, 725d, published
defaults, no P&L, no tuning) on Gold / GBP/USD / EUR/USD / Crude / DXY to replace guessed
trade rates with measured ones.

**Evidence — measured signals/yr, 1h frame (Gold … DXY range):**

| mechanism | signals/yr | note |
|---|---|---|
| MACD regular-bullish divergence | 7.6–11.1 | lowest in the repo; ~n=19 per market over 2yr |
| Bollinger Breakout [kodify] (SMA350±2.5σ) | 20.7–35.9 | best cost profile with usable power |
| Supertrend flip (10, 3.7) | 47.5–66.7 | ≈ parity with the bot's breakout |
| BB Winner LITE (control) | 50.0–83.9 | low-rate control — cost cannot be its excuse |
| Double Supertrend entry | 64.7–94.5 | upper bound; real count lower (wide ST5 exit holds) |
| Pin Bar Magic setups | 67.2–197.0 | stop-entry + 3-bar cancel ⇒ fills are a fraction |
| Williams Vix Fix | 143.5–185.4 | a DAILY tool; on 1h it is not a rare event |
| QQE flips | 170.2–189.4 | |
| TTM Squeeze + EMA stack | 175.3–358.2 | EMA2500 filter is **not** selective (Gold 709 vs 720) |
| BB Divergence (band expansion) | 283.4–321.8 | |
| DMI Winner | 705.2–837.1 | calibration anchor for the momentum family |
| Flawless Victory v1 (control) | 968.9–1280.6 | BB at **1.0σ**; cost-hostile by construction |

**Findings.**
1. **HIGH — the repo contains no working volatility-squeeze strategy.** Both TTM scripts
   compute `diff = bband(20,2) − keltner(20,1)` (the actual squeeze) and then **never
   reference it**. The entry is a linreg momentum oscillator turning up below zero. The
   squeeze-regime idea therefore remains untested after this port, and any port claiming
   to test it would be mislabelled.
2. **HIGH — "mean-reversion" folder labels are unreliable.** `Bollinger Breakout [kodify]`
   is a slow volatility-normalised *breakout* (long on the upper band, exit on the SMA350
   re-cross), and `BB Divergence` is a band-*expansion* breakout (`close > upper` AND upper
   rising AND lower falling). Both were mis-filed; both are the interesting ones.
3. **MEDIUM — low trade rate and statistical power trade off directly.** MACD divergence at
   ~9 signals/yr is the best cost profile in the repo and also the least testable
   (n≈19/market/2yr; the `donttouchzero` gate I omitted from the probe pushes it lower
   still). It is a mechanism probe, not an edge test, and must be reported as such.
4. **MEDIUM — multi-week holds break the measured cost table.** The 0.012–0.372R per-market
   figures were measured on hours-to-days holds. `Bollinger Breakout [kodify]` exits on an
   SMA350 re-cross and can hold for weeks; overnight/weekend spread-bet funding is **not**
   in that table. Its attractive per-trade cost may be illusory.
5. **HIGH — a family-wise budget problem.** 12 strategies × 5 measurable markets = 60 cells.
   The briefing already establishes that best-of-12 under a global null medians PF 1.62.
   Best-of-60 is far worse. The pooled test must be primary; per-market is exploratory only.

**Selection (12 = 10 test + 2 negative controls).** Supertrend, Double Supertrend, Williams
Vix Fix, Pin Bar Magic v1, QQE, TTM Squeeze+EMA (labelled honestly), BB Divergence
(expansion), Bollinger Breakout [kodify], MACD + Divergences, DMI Winner (momentum
calibration anchor); controls = BB Winner LITE + Flawless Victory v1. The two controls were
picked to have *opposite* trade rates (~66/yr vs ~1150/yr) so a harness fault shows up
whether it flatters low-cost or high-cost arms.

**Open.** Fill convention (Pine fills next-bar-open), intrabar stop-vs-TP ordering, and the
R denominator for the four published strategies that carry **no stop at all** (QQE, Double
RSI, momentum/TTM, 2 EMA+RSI) are unresolved and must be pre-registered before any port —
each is a fork that can move a verdict.

---

# Pine Script Library vs the Bot — Verdict

**Question:** Is anything in the ported TradingView Pine Script library actually better than what the bot already runs?
**Date:** 2026-08-19 · **Scope:** 12 ported strategies × 5 measurable markets (Gold, GBP/USD, EUR/USD, Crude, DXY) × 1h, 730d (725/700 fallbacks where Yahoo rejected 730), 60/40 IS-OOS split.
**Sources:** 5 harness runs + 3 independent adversarial reviews (multiple-comparisons, porting-fidelity, novelty). Where the reviews corrected the harness runs, **the correction is what is recorded below.**

---

## 1. Direct answer

**No. Nothing in this library is better than what the bot already runs, and nothing in it has a structurally better cost profile.** Pooled across the five measurable markets out-of-sample — the pre-registered primary test — **all twelve ported strategies are net-negative**, the best being `bb_expansion_breakout` at −0.028R/trade (net PF 0.954) against the incumbent Donchian breakout's −0.049R (0.934). Of the 17 out-of-sample cells where an arm nominally beat the benchmark, the best raw one-sided p is 0.102; Holm at α=0.05 admits none, Benjamini–Hochberg at q=0.10 admits none, and Westfall–Young family-wise p for the single best cell is 0.9965 — while the null's median *maximum* beat is +1.119R against an observed maximum of +0.580R, i.e. the best "win" in the book is half of what pure noise routinely produces. Exactly one arm survived family-wise correction anywhere (`bb_expansion_breakout` on Gold, rotation p = 0.0004 full-period), and it then proved statistically indistinguishable from the bot's own Donchian breakout restricted to longs (difference +0.024R, SE 0.363, t = +0.07; the incumbent's long leg is *more* significant out-of-sample, p_rot 0.014 vs 0.046). The one thing this run did establish is that the failure is **not** a porting artefact and **not** a cost artefact: three independent re-transliterations found 12/12 arms bit-identical with no look-ahead, and 11 of 12 arms fail on **gross** in at least one half on GBP/USD before any charge is applied. The honest caveat that must travel with the "no": with a median cell of n=50 and per-trade sd of 1.64R, this design had **1.0% power at 60-cell correction against the +0.191R effect the study is about** — so "nothing survived correction" was arithmetically foreclosed before the first backtest ran. The load-bearing negatives are the pooled point estimates and the drift-matched rotation nulls, not the significance tests.

---

## 2. Pooled out-of-sample, sorted by cost share of gross

Trade-count-weighted pooling of the reported per-market OOS rows across Gold (0.012R), EUR/USD (0.084R), Crude (0.091R), GBP/USD (0.146R), DXY (0.372R). Reproduced independently — matches the multiple-comparisons reviewer's pooled figures exactly (bb_expansion −0.028, incumbent −0.049, macd_divergence −0.260 on n=50). Script: `scratchpad/synth/pool.py`.

**Baseline to beat: cost share 0.73.** Cost share is undefined (not favourable) where pooled gross ≤ 0.

| # | Strategy | n (OOS) | gross R | net R | cost R | **cost share** | mkts net+ | mean t/yr | annual cost drag |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | bb_expansion_breakout | 183 | +0.110 | **−0.028** | 0.137 | **1.25** | 2/5 | 46.5 | 6.71 R/yr |
| 2 | **BOT-BREAKOUT (benchmark)** | **230** | **+0.102** | **−0.049** | **0.151** | **1.48** | **3/5** | **56.2** | **8.29 R/yr** |
| 3 | dmi_winner *(calibration anchor)* | 224 | +0.091 | −0.048 | 0.139 | 1.53 | 2/5 | 55.6 | 7.80 R/yr |
| 4 | double_supertrend | 336 | +0.090 | −0.059 | 0.149 | 1.66 | 2/5 | 84.5 | 12.47 R/yr |
| 5 | control_bb_winner_lite *(NEG CONTROL)* | 234 | +0.059 | −0.090 | 0.148 | 2.53 | 1/5 | 58.0 | 8.83 R/yr |
| 6 | control_flawless_victory_v1 *(NEG CONTROL)* | 509 | +0.035 | −0.108 | 0.143 | 4.10 | 1/5 | 136.9 | 19.85 R/yr |
| 7 | pin_bar_magic | 341 | +0.033 | −0.109 | 0.143 | 4.28 | 2/5 | 83.1 | 11.87 R/yr |
| 8 | qqe_signals | 717 | +0.019 | −0.122 | 0.142 | 7.29 | 2/5 | 178.2 | 25.32 R/yr |
| — | *gross ≤ 0 — cost share meaningless* | | | | | | | | |
| 9 | williams_vix_fix | 366 | −0.025 | −0.182 | 0.157 | n/a | 2/5 | 92.4 | 13.51 R/yr |
| 10 | supertrend_flip | 233 | −0.029 | −0.173 | 0.144 | n/a | 1/5 | 56.5 | 8.18 R/yr |
| 11 | macd_divergence | 50 | −0.105 | −0.260 | 0.155 | n/a | 2/5 | 14.7 | 2.22 R/yr |
| 12 | ttm_squeeze_ema | 195 | −0.162 | −0.302 | 0.140 | n/a | 1/5 | 38.4 | 4.72 R/yr |
| 13 | kodify_bollinger_breakout | 39 | −0.484 | −0.642 | 0.158 | n/a | 0/5 | 10.0 | 1.49 R/yr |

**Reading the table:**

- **No arm reaches the 0.73 baseline.** The best cost share in the whole book is 1.25 — 1.7× worse than the number it has to beat — and it belongs to an arm that is still net-negative.
- **Only one arm beats the benchmark on cost share at all (bb_expansion, 1.25 vs 1.48), and it beats it by being net-negative slightly less.**
- **A negative control sits fifth.** `control_bb_winner_lite` has a better pooled OOS cost share (2.53) than seven candidate arms.
- **Trading less does not buy a cost profile.** The two arms with genuinely low cost drag — `kodify` at 1.49 R/yr (0.18× the incumbent) and `macd_divergence` at 2.22 R/yr (0.27×) — are the two with the *worst* pooled gross. A cheaper way to lose money is not an improvement.
- **Within a single market, cost share is a monotone restatement of gross R** (cost is a fixed per-trade charge), so it carries no independent information there and mechanically favours the lowest-n arms. It only becomes a real screen pooled across markets with different costs — which is what this table is, and it still finds nothing.

Pooled net PF where reported: bb_expansion 0.954, BOT-BREAKOUT 0.934 (multiple-comparisons review). Full-period pooled net R (novelty review, clustered bootstrap over markets then trades, 6000 draws) tells the same story with the sign of one arm flipped by tail trades: kodify +0.174 P(≤0)=0.500; macd_divergence +0.092 P(≤0)=0.374; dmi_winner +0.014 P(≤0)=0.505; **BOT-BREAKOUT −0.021 P(≤0)=0.565**; BOT-MOMENTUM (1h reference) −0.153 P(≤0)=0.882; all nine others −0.013 to −0.142. **Not one arm's pooled net is distinguishable from zero — including the incumbent's.**

---

## 3. Did the negative controls behave?

**Yes on four markets of five, and the one apparent failure was diagnosed and is not a harness fault. The run is not suspect.** — HIGH

| Market | control_bb_winner_lite (net PF, full) | control_flawless_victory_v1 (net PF, full) | Verdict |
|---|---|---|---|
| GBP/USD | 0.835 (IS 0.748 / OOS 0.984) | 0.831 (0.740 / 0.988) | pass |
| EUR/USD | 1.028 (mean net +0.018R, CI [−0.229,+0.273], t=+0.14) | 0.909 | pass |
| Crude | 0.941 (IS **1.072** / OOS 0.718) | 0.894 | pass |
| DXY | 0.399 | 0.612 | pass |
| **Gold** | **1.32 (IS 1.30 / OOS 1.35)** | **1.21 (IS 1.34 / OOS 1.02)** | **tripwire fired** |

On Gold **both refuted-family controls came out net-PF > 1 in both halves**, which by pre-registration means "treat the run as suspect". It was investigated three ways and the cause is the **sample, not the harness**:

- Gold rose **+73.7%** over the window (IS leg +57.0%, OOS +10.8%). 10 of 12 arms are long-only, and the mandated uniform exit (2×ATR stop, no take-profit, Donchian-27 trail) converts a random long entry into positive expectancy. A **Bernoulli(p) long signal on every bar**, at the benchmark's own trade rate, gives median gross PF **1.44–1.57** and P(gross R > 0) = 0.94–1.00 (400 seeds/rate). Random longs beat 8 of the 12 ported arms.
- Against the **correct** benchmark — a circular-rotation null preserving each arm's own trade count, clustering and exit rule while destroying price alignment — the controls behave exactly as pre-registered: `control_flawless_victory_v1` p_rot = **0.946** (worse than firing the same rule at random times), `control_bb_winner_lite` p_rot = **0.605**. The multiple-comparisons reviewer replicated this and sharpened it: under the rotation null a randomly-timed copy of each Gold arm is net-positive in *both* halves 43–79% of the time; observed 9 of 11 gives **P = 0.108**. "Positive in both halves on Gold" is worth nothing.
- The porting reviewer confirmed the same phenomenon from the opposite direction: restoring every arm's **published** exits makes both controls look *good* on Gold (ctrl_bb_lite +0.434R gross PF 1.82; ctrl_flawless +0.627R gross PF 1.71).

**Conclusion: absolute PF on this Gold window carries no information about entry skill and must not be quoted as evidence for anything.** On the four markets without the drift confound the controls sat at or below breakeven everywhere, which is the calibration that matters. The `dmi_winner` calibration anchor also failed net as pre-registered on GBP (0.830), EUR (0.826), Crude (0.872) and DXY (0.847) — but note it failed for the *wrong mechanism*: one-position-at-a-time cut it from ~390 published entries/yr to ~55 realised, so it was never actually tested in the cost-dominated regime it was chosen to anchor.

**One further control result worth recording:** with published exits restored on the two markets *without* the drift confound, the arm that clears "net-positive in both halves" on EUR/USD is bb_expansion at **t_net = +0.31** — and the arm that clears it on Crude is **`control_bb_winner_lite`, the refuted-family negative control, at t_net = +0.32**. The both-halves screen has no discriminating power at these sample sizes; that is demonstrated, not argued.

---

## 4. Anything that beat the benchmark — the three-gate test

A candidate must pass **all three**: (a) statistically real after multiplicity correction, (b) mechanically distinct, (c) faithfully ported.

### The complete list of OOS cells that beat the benchmark

17 of 60. Best raw one-sided p = **0.102** (qqe on DXY, where both arms lose money). Holm α=0.05: **0 survive**. BH q=0.10: **0 survive**. Westfall–Young FWER for the best cell: **0.9965**. Null median max-D +1.119R vs observed max-D +0.580R. **Four of the top ten "beats" are the two negative controls** — that is the tell.

### bb_expansion_breakout — the only arm that survived any correction

| Gate | Result |
|---|---|
| **(a) Statistically real** | **FAILS.** Gold full-period rotation p = 0.0002 (harness) / **0.00040** (independent re-implementation, 2500 draws) — survives BH over 12 arms and even Bonferroni over 60 (0.024). But that is the **full period, not out-of-sample**: OOS p_rot = **0.046 raw → 1.000 at 60 cells**, and Westfall–Young within Gold's own 11-arm family gives **p_WY = 0.496**. Beat-benchmark on Gold OOS: D = +0.061R, p_raw 0.460. **Pooled OOS it is net-negative (−0.028R).** It fails on GBP (net PF 0.927 IS → 0.588 OOS), EUR (1.105 → 0.685), Crude (0.621 → 1.388, full sign flip, randomisation p 0.355) and DXY (0.227 → 0.677). |
| **(b) Mechanically distinct** | **PASSES.** Bar-P&L correlation to BOT-BREAKOUT **0.36**, to BOT-BREAKOUT-LONGONLY 0.45, matched-trade 0.19; only **29%** of its entries fall within 6 bars of a bot long entry. For calibration, an actual reparameterisation (Donchian N=45 vs N=55) scores **0.96**, and the bot's own two live families (momentum vs breakout) score **0.658**. It is genuinely a different entry rule. |
| **(c) Faithfully ported** | **PASSES.** 148 signals, XOR = 0 against an independent bar-by-bar re-transliteration; no look-ahead by two independent methods. Deviations recorded: ported long-only (the published short leg is an author typo — `sellzone` mirrors the buy formula without swapping high for low, and removes **0 of 480** bars conditional on the setup); `pyramiding=1` not replicated. |

**Verdict: 2 of 3. Not adoptable.** And the reason it fails (a) is the finding, not a technicality: restricting BOT-BREAKOUT to longs — the like-for-like comparison, since bb_expansion is long-only and the bot trades both legs — gives 38.0 trades/yr, gross +0.725R, gross PF 2.55 on Gold, versus bb_expansion's 39.5/yr, +0.749R, 3.29. **Difference +0.024R, SE 0.363, t = +0.07; better OOS for the bot (+0.693 vs +0.476); rotation p bit-identical full-period (0.00040 both) and better for the bot out-of-sample (0.014 vs 0.046).** Two mechanically different entry rules delivering the same mean R is *stronger* evidence for the conclusion: on this sample the payoff came from the long-bias-plus-trailing-exit structure, not from either entry rule.

⚠️ **BOT-BREAKOUT-LONGONLY is a post-hoc leg selection made after seeing the short leg lose.** Use it for direction-matching only. Pooled across five markets it is +0.107R net with **P(≤0) = 0.353** and positive in 2/5 markets. Its Gold figures must never be quoted as "what the bot does".

### The other four nominal beats

| Arm | (a) Statistical | (b) Distinct | (c) Ported | Verdict |
|---|---|---|---|---|
| `macd_divergence` | **FAILS** — pooled OOS −0.260R on n=50, one-sided 95% UB +0.085; pooled full +0.048R t=0.24 p_WY 1.000. EUR result is **one trade**: top trade = 16.36R of 20.97R total (**78%**); drop it → net PF 1.158, drop two → +0.007R gross. Gold IS +0.746 → OOS −0.533. | PASSES — max |corr| to *anything* in the matrix = **0.17**, the only genuinely orthogonal arm | **FAILS as a strategy test** — the +16.36R trade was produced by the bot's Donchian-27 trail, not by the strategy. As published (7% stop + 1.5R limit off `lowest(low,10)`): **EUR net PF 0.44, Gold 1.02, Crude 0.54**. The port is faithful; what was measured is "divergence entry + the bot's exit". | **1/3. Do not carry forward.** The EUR run's recommendation to pool it as a mechanism probe is **refuted**: pooled it is negative and it does not deserve a budget line. |
| `dmi_winner` | FAILS — best gross anywhere (DXY +0.2254R) but 95% CI [−0.196, +0.701], P(net-positive) 26.2%, P(cost share < 0.73) **11.4%**; DXY needs 0.5096R gross to reach 0.73 | **FAILS the spirit** — corr 0.480 to BOT-BREAKOUT, the highest in the whole matrix; and it is closer to the bot's *breakout* (0.480) than to the bot's *momentum* rule it was named after (0.406) | PASSES | 1/3. It is the calibration anchor and it behaved. |
| `double_supertrend` | FAILS — pooled OOS −0.059R; Gold OOS beat D=+0.080 p_raw 0.433 | PASSES (0.40) | PASSES | 1/3 |
| `kodify_bollinger_breakout` | FAILS — pooled OOS −0.642R on **n=39**, 95% UB −0.183 (evidence of *harm*). Gold headline +1.873R is pure tail: top 3 trades = 135.7% of total R, sd 10.13R, bootstrap CI [−0.779, +6.474], P(mean≤0) = 0.274. Gold OOS: 7 trades, **all seven stopped at exactly −1.000R**. | PASSES (0.40) | PASSES, but **77% of its trades exit on the imposed 2×ATR stop, not its published SMA350 re-cross** — the multi-week-hold mechanism, and the funding question that was supposed to decide it, were never tested | 1/3 |

**No candidate passes all three gates. There is nothing to promote.**

---

## 5. Genuinely useful negative results — stop wondering about these

These are the payoff of the exercise. Each is now measured across 5 markets and 730d.

1. **Mean reversion is dead for a fourth time, on a third source and a fourth timeframe.** Both controls net-negative pooled OOS (−0.090 and −0.108). Consistent with the existing n=4737 / 49.50% barrier-hit / pooled gross PF 0.864 refutation. — HIGH
2. **A volatility-spike gate does NOT rescue mean reversion.** `williams_vix_fix` (synthetic-VIX capitulation + lower-BB) is inside its own rotation null on Gold (**p_rot 0.87**), pooled OOS net −0.182 with a **95% upper bound of −0.062** — positive evidence of harm, not absence of evidence. — HIGH
3. **ATR-band trailing (Supertrend) is not better than the Donchian channel as an entry.** At near-identical trade rate (56.5 vs 56.2/yr) it is pooled-OOS gross **−0.029R**. — HIGH
4. **Widening the exit band to hold through pullbacks (double_supertrend) buys nothing.** Pooled OOS −0.059R at 84.5 t/yr — 1.5× the cost drag for the same nothing. — HIGH
5. **Oscillator-space volatility ratchets (QQE) are cost-suicide.** 178 t/yr = **25.3 R/yr of cost drag** (3.1× the incumbent) against pooled OOS gross +0.019R. 95% UB on net −0.040. — HIGH
6. **TTM "squeeze" as published is not a squeeze strategy and does not work.** Pooled OOS net −0.302, 95% UB −0.079. Note: the *actual* squeeze condition is dead code in both Pine sources; the EMA2500 filter it was selected for removes only **1.4%** of signals (579 vs 587 on Gold, Pine-faithful; the catalogue's 709/720 came from a differently-seeded EMA and is not reproducible). — HIGH
7. **Slow volatility-normalised breakout (kodify) is degenerate, not cheap-and-good.** 10 trades/yr, n=39 pooled OOS, net −0.642R, 95% UB −0.183. — HIGH
8. **Single-candle rejection (pin bar) is not an edge.** Pooled OOS −0.109R; its verdict also moves ~0.10R/trade purely on fill convention (+0.220R honouring the published stop-entry vs +0.115R at next-bar open on Gold), both inside its rotation null (p 0.26 / 0.25). — HIGH
9. **"Just trade less to beat the cost" is refuted directly.** The two cheapest arms in the book by annual drag are the two with the worst pooled gross. Cost share is improved by a *larger per-trade edge*, and none of the twelve mechanisms produced one. — HIGH
10. **Mechanical novelty is not the binding constraint, and buys nothing.** All twelve arms are genuinely new (max corr to the incumbent 0.48 vs 0.91–0.96 for a true reparameterisation). Across the twelve, corr(similarity-to-incumbent, pooled gross R) = **Pearson 0.446 / Spearman 0.629, permutation p = 0.065** — arms are profitable roughly to the extent that they are *not* new — while corr(similarity-to-always-long, gross R) = −0.363, so market beta does not explain it. — MEDIUM
11. **Two "impressive-looking winners from noise" were caught in the act,** exactly as the brief predicted: `macd_divergence` on EUR/USD (78% of gross in one trade, net PF 2.40 IS / 1.99 OOS, cost share 0.101/0.176 — the *only* arm to clear the 0.73 screen in both halves anywhere) and `kodify` on Gold (net PF 5.75 in-sample, then seven consecutive −1.000R stop-outs). Both would have passed a naive screen. — HIGH

---

## 6. Findings by confidence

### HIGH
- **Nothing in the batch is adoptable.** Pooled OOS all 12 net-negative; zero survivors under Holm, BH or Westfall–Young; observed best-of-60 net PF (2.40) sits **below** the null median best-of-60 (2.65), replicating the prior study's 1.47-vs-1.62 result at 5× the family size.
- **The failure is not a cost artefact.** On GBP/USD, 11 of 12 arms fail on **gross** in at least one half. Re-tested at 0.031R (spread only), 0.052R and the mandated 0.146R — at every rung only BOT-BREAKOUT survives the both-halves screen. This conclusion is cost-model independent.
- **The failure is not a porting artefact.** 12/12 arms bit-identical to an independent transliteration; end-to-end truncation causality tests 8/8 identical at two truncation points; HTF merge audited on 310 sampled bars with zero look-ahead. Four catalogue errors were caught and corrected in the port itself (pin_bar enters at `high[1]` not the pin bar's high; macd stop is 7% not `lowest(low,10)`; the two Supertrend arms use opposite sign conventions; the pandas-3.0 `(s & ~s.shift(1))` episode counter silently returns `s.sum()`).
- **The uniform-exit override was conservative, not permissive.** Restoring published exits makes every Gold arm *better* — including both negative controls — and still leaves nothing standing on EUR/USD or Crude, where a refuted-family control clears the same both-halves bar (t=+0.32) as the best candidate (t=+0.31).
- **Absolute PF on the Gold 1h window is meaningless.** Random longs at the benchmark's trade rate give median gross PF 1.44–1.57 and P(gross R>0) = 0.94–1.00.
- **Cost share within one market is a monotone restatement of gross R.** It is only a structural screen pooled across markets with different costs, or against a hold-time-dependent cost like funding.
- **This design had ~1% power.** Median OOS cell n=50, per-trade gross-R sd 1.64R. Power against +0.191R: 20.5% uncorrected, **1.0% at 60-cell Bonferroni**; 80% power would need **~1174 trades in one cell ≈ 21 years** at the bot's 55 breakout trades/yr. "Nothing survived correction" was foreclosed in advance.

### MEDIUM
- **Overnight funding is missing from the cost table and is material for hours-to-days strategies.** Gold: ~0.065R/trade at 7% APR against 0.012R of execution — **~5×**, taking the incumbent's true all-in Gold cost share from 0.025 to ~0.16. EUR/USD: 0.069–0.421R/trade across arms (0.8× to 5× the execution charge), cross-checked against the project's own `funding.json` (12.7% of R per day held vs 11.8% computed). Charging it puts every EUR arm net-negative except macd_divergence, and the incumbent 0.934 → 0.733. **No verdict changes; the ranking of hold-length does.** Crude is exempt in kind — `EN.D.CL.Month1.IP` is a future, cost is in the forward price, not a daily debit. MEDIUM because 7% APR is an estimate; direction and order of magnitude are robust across 5–9%, the level is not. **IG's actual Gold DFB funding rate should be read from the account before this is used in a decision.**
- **The entry fill convention matters, but its sign is market-specific — do not apply book-wide.** Filling a Donchian break at `max(open, channel)` rather than next-bar open changes the incumbent's gross R by: Gold **+0.019 / +0.019**, GBP **+0.196 / +0.202**, EUR **−0.057 / −0.026**, Crude **−0.057**, DXY **+0.114 / +0.091** (two independent measurements where both exist; range −0.057 to +0.202, mean ≈ +0.046). The GBP run's inference that "the benchmark's honest cost share is ~0.42" does not generalise and should not be carried forward as fact. Under its *best* fill the incumbent is still gross-positive on only 2/5 markets.
- **The incumbent is not cleared either.** BOT-BREAKOUT pooled over the five measurable markets: OOS net **−0.049R** (net PF 0.934), full **−0.025R** (0.965), 95% upper bound +0.128R. The multiplicity machinery rejected twelve challengers; it did not endorse the defender.
- **The twelve arms are not twelve independent tests.** Mean pairwise bar-P&L correlation 0.234, largest pair 0.78; **effective independent arms = 5.78 of 12**. The 60-cell budget is really ~29 effective cells, so the corrections applied were *more* severe than necessary. Nothing survived anyway, which strengthens rather than weakens the conclusion.

### LOW
- The "profitable ∝ not-new" inversion (Spearman 0.629, permutation p 0.065) rests on n=12 arms on one pooled sample. Suggestive, not established.

### Two MEDIUM claims from the harness runs that are now REFUTED as actionable

Recording these explicitly so they are not carried into the v3 review as findings:

- **"Gold's HTF DAY filter is doing real work" — REFUTED as evidence.** Two-sample bootstrap HTF vs noHTF: IS +0.373 (p=0.111), **OOS +0.013 (p=0.482)**, full +0.239 (p=0.178) — none significant. The identical comparison on Crude has the **opposite sign** (IS −0.407 p=0.924, full −0.147). One market, one direction, post-hoc, nested, not significant, contradicted where replicated. It happens to support the status quo so it is harmless — **but it must not be quoted as validation of `52e97bd`.**
- **"The 2026-08-13 DXY HTF-DAY deploy does not replicate out-of-sample" — REFUTED as actionable.** IS−OOS gross difference +0.327R, 95% CI **[−0.276, +0.936]**, p = 0.146. The same split test applied to all five incumbents gives similar-sized differences with random signs (Gold +0.111 p=0.85, GBP −0.061 p=0.86, EUR +0.258 p=0.40, Crude −0.541 p=0.34, DXY +0.327 p=0.30). This is a five-market search for a split difference; one will always look big. **Do not revert config on it.** The separate, better-supported DXY concern stands on its own and belongs on the v3 agenda: **DXY's full-period breakout gross R is +0.0039 with P(≤0) = 0.51** — a literal coin flip on the book's most expensive market (0.372R/trade, requiring 0.5096R gross just to reach the 0.73 baseline).

---

## GAPS

1. **The seven index markets are unmeasurable here** (S&P, NASDAQ, Wall St, FTSE, Japan, HK, Russell): Yahoo cash proxies see only 43–89% of the bars inside the bot's trading window and 42.6% of real entries fire in hours Yahoo cannot see. Nothing in this study says anything about them.
2. **Power, restated as a gap:** this experiment could not have detected the effect it was testing for. Any future arm needs its power computed *before* it consumes budget.
3. **Budget overran ~4×, untallied.** Pre-registered 60 cells; actually reported ~204 primary strategy×market×period rows plus documented sensitivity re-runs = **≥260 looks**. Nothing passed, so no false positive was created — but **no figure in this study may be quoted as if it came from a 60-cell budget.**
4. **The trail-geometry diagnostic was never actually run.** `supertrend_flip` was selected to test ATR-band trail vs Donchian trail at equal trade count; the uniform harness discarded its published trail and gave it the bot's Donchian-27 trail. 76.3% of its trade pairs with the bot exit on the *same bar*, which is what produces its 0.806 matched-trade correlation (that correlation is **−0.107** on the 23.7% of pairs that exit on different bars). What was measured is ATR-band *entry* vs Donchian *entry*. The trail question is open.
5. **The TTM squeeze gate remains untested.** Both Pine sources compute `bband(20,2) − keltner(20,1)` and never reference it. Wiring it in would be authoring, not porting. The repository contains no working volatility-squeeze strategy; the priority-1 "squeeze regime" idea is still open and would need its own pre-registered hypothesis.
6. **Two arms are not the published strategy and their rows must be labelled so:** `pin_bar_magic`'s 1-pip published trailing stop was never ported, and `kodify`'s multi-week hold (and therefore its funding exposure, the issue that was supposed to decide it) was truncated by the imposed 2×ATR stop in 77% of trades.
7. **Two disclosed harness inhomogeneities.** DXY did not call `PATH_EXITS` for `ttm_squeeze_ema` (so the pooled ttm row is not one arm; the DXY sensitivity run gives n=30 gross −0.628 vs primary n=50). Exit-fill convention differs: Gold/GBP/EUR/Crude fill signal exits at the signal bar's close, DXY at the next bar's open (Pine-faithful). Measured size ≤ **+0.030R/trade**, and it flatters *candidates*, not the incumbent — so it makes the negative stronger.
8. **DXY's 0.372R cost is the single largest input to its column and rests on live fills, not a captured quote** — `dealing_rules.csv` for `CO.D.DX.Month1.IP` has bid == offer (status EDITS_ONLY, captured out of session). It would have to be wrong by >40% to change any verdict, but it is unverified. Separately, IG's DXY instrument is a Month1 **future** with roll effects Yahoo's spot index does not carry; the IG archive holds only 1588 bars / 25 days, far too short to test this.
9. **Funding rates are estimates throughout.** The actual IG DFB rates for Gold and the FX pairs have not been read from the account.

---

## 7. Recommendation

**Nothing here moves the go-live picture. The prior conclusion stands unchanged: a thin real edge, cost eats ~73% of it, the residual is statistically unmeasurable, and Gold is the only market cheap enough to be worth trading if anything is.**

Specifically:

- **Do not adopt any of the twelve strategies.** Not on Gold, not anywhere. The single arm that survived a family-wise correction did so on the full period on the one market with a 74% two-year trend, and the bot's own Donchian long leg matches it there and beats it out-of-sample.
- **Do not change any live config on the strength of this study.** In particular: do not revert the 2026-08-13 Gold/DXY HTF change (the "doesn't replicate" finding is a multiplicity artefact, p=0.146, same-sized differences with random signs in all five markets), and do not quote the Gold HTF filter result as validation of it either (p=0.482 OOS, opposite sign on Crude). Crude stays on breakout-shadow — this run independently reproduced the verdict that demoted it (gross PF 0.958, net 0.842, 0/14 arms net-PF>1 in both halves, family-wise randomisation p 0.993).
- **The go-live case gets no new support, and one small new piece of unfavourable evidence:** the incumbent breakout, pooled over the five measurable markets, is **net-negative out-of-sample (−0.049R, PF 0.934)** and net-negative full-period (−0.025R, PF 0.965), with a 95% upper bound of +0.128R. That is consistent with the prior +0.048R residual, not a contradiction of it — but it is the fourth independent look that has failed to find a positive net number, and DXY's full-period breakout gross R of +0.0039 with P(≤0)=0.51 on the book's most expensive market is worth an explicit v3 agenda line.
- **Do not manufacture a next test out of this.** The EUR run's proposal to pool `macd_divergence` across five markets is refuted (pooled it is −0.260R OOS on n=50; as *published* it is net PF 0.44 on EUR). At ~14 trades/yr per market it could never reach the ~1174 trades one cell needs. It does not deserve a budget line.
- **The one durable output is methodological, and it should be written into the review protocol.** Any future strategy candidate must, before it consumes family-wise budget: (1) have its **power computed first** — if the design cannot resolve +0.19R, do not run it; (2) be scored against a **rate-matched circular-rotation null**, not against absolute PF; (3) be compared against **BOT-BREAKOUT restricted to the same direction set**, not the both-legs version; and (4) carry a **funding charge derived from realised hold duration**, since on Gold that is ~5× the execution cost the current table charges. Every one of those four steps changed a verdict somewhere in this study.

**Next actions, in priority order:** (1) read IG's actual Gold DFB and FX overnight funding rates from the account and fold carry into the cost table — this is the only item here that changes numbers the bot already uses; (2) put "DXY breakout full-period gross R = +0.0039, P(≤0) = 0.51" on the v3 agenda alongside item 15(b), noting that its 0.372R cost requires 0.5096R gross to reach the 0.73 baseline; (3) close the open trail-geometry and TTM-squeeze diagnostics only if the owner specifically wants them — neither is on the go-live critical path, and both need their own pre-registration.
---

# Overnight funding: MEASURED from the IG account (2026-08-19)

> **CORRECTION 2026-09-09 — the Gold per-night figure below is HALF the true charge.** The "nights"
> column counted ROWS: IG posts two rows per instrument-night (Admin Fee + Financing Adjustment), so
> Gold's £2.80 was 4 nights, not 8. Re-measured on 44 rows since March: Gold **£0.70–0.74/night ≈
> 5.8–6.1%/yr** on size×price (admin 1.5% + interest 4.3–4.5%) = **0.020R/night** on the breakout stop;
> all-in 1/2/3-night hold **0.032 / 0.052 / 0.072R** — still under the 0.10R G1 gate. Every calendar
> night is charged (Friday posts a 3-night row). GBP/USD ≈ −£0.43/night (admin only, interest ≈ 0);
> EUR/USD ≈ net zero. FF1, FF4, FF5 stand; FF2's "2.9%" and FF3's "0.010R/night" are superseded.
> Full re-measurement and the daily-trend sensitivity: "Gold financing rate RE-MEASURED (2026-09-09)"
> at the end of this file.

**Why:** the cost-vs-edge synthesis named DFB overnight financing "the largest single
unmodelled cost", estimated at 2.7–12.7% of 1R per calendar day (assumed 7.5%/yr on
notional at 500–1300× implied leverage), i.e. 20–60% of 1R over a 5-day breakout hold,
and flagged that it "biases every long-hold result optimistically". That estimate was
never checked against the account. It has now been.

**Source:** `/history/transactions?type=ALL` over 180 days — free, does NOT touch the
10k/week historical allowance. 375 transactions: 345 DEAL, **30 financing rows**.
IG labels them `Daily Admin Fee - FX Interest` and `Daily Financing Adjustment - FX
Interest`, each naming the instrument and the number of nights.

## Measured rates, normalised per night

| Instrument | GBP total (180d) | nights | **GBP/night** | as R on the risk actually traded |
|---|---:|---:|---:|---|
| Spot Gold | −2.80 | **4** (the 8 were rows, not nights — corrected 2026-09-09) | **−0.700** (was −0.350) | **−0.0200 R** (on £35 actual) / −0.030 (on £23.50) |
| GBP/USD | −5.68 | 18 (rows? — same conflation likely) | **−0.316** | ≈ −0.0137 R (on £23.11 actual) — re-measured 2026-09-09: ≈ −£0.43/night, admin only |
| EUR/USD | +1.83 | 10 (rows? — same conflation likely) | **+0.183** | ≈ **+0.008 R — a CREDIT** — re-measured 2026-09-09: admin −0.46 / interest +0.46 per night, net ≈ 0 |
| USD/JPY | +6.34 | 9 | **+0.704** | ≈ **+0.031 R — a CREDIT** |
| Dollar Index (DXY) | — | 0 | **none** | `CO.D.DX.Month1.IP` is a **future**, not a DFB — no daily financing at all |
| **All instruments** | **−0.31** | **45** | **−0.007** | ≈ **0** |

## Findings

**FF1. The "largest unmodelled cost" claim is REFUTED at portfolio level — HIGH.** Total
financing over 180 days is **−£0.31** against −£722.33 of trading P&L: **0.04%**. Two
reasons, both structural: (a) only **16 of 314 closed trades (5%) were held overnight**,
27 position-nights in total; (b) the FX legs **earn** carry as often as they pay it, and
the single largest financing row in the account is a **+£6.38 credit** (USD/JPY, 6 nights).

**FF2. But the per-night RATE assumption was roughly right — HIGH.** *(CORRECTED 2026-09-09: the true
charge is £0.70/night ≈ 5.8%/yr — rows were counted as nights. The conclusion below still holds against
the 7.5% assumption; every derived "2.9%" and "0.35" figure is superseded.)* Gold at size 1.0
(notional ≈ £4,400) is charged ~~£0.35/night ≈ 2.9%/yr~~ **£0.70/night ≈ 5.8%/yr** on notional, against the 7.5%
assumed. So the synthesis's error was NOT the rate — it was multiplying that rate by a
hold pattern the bot does not have, and ignoring the credit side entirely.

**FF3. Gold's all-in cost roughly doubles-to-triples, and is still tiny — HIGH.**
Execution 0.012R + financing ~~0.010R~~ **0.020R**/night (corrected 2026-09-09):

    1-night hold -> 0.032R    2-night -> 0.052R    3-night -> 0.072R    (gross edge +0.191R)
    (corrected 2026-09-09; originally stated 0.022 / 0.032 / 0.042R at the halved rate)

Even at three nights Gold's all-in cost is **~38% of the pooled gross edge** (corrected 2026-09-09; was ~22%), against the
book-average 0.139R that produced the headline "cost is 73% of the edge". **The 73% figure
is a book average dominated by expensive markets (DXY 0.372R); it materially overstates
the cost problem on the one market that is actually the go-live candidate.**

**FF4. Direction matters for FX, and no model in this repo captures it — MEDIUM.** EUR/USD
and USD/JPY carry positive; GBP/USD carries negative. A long-USD breakout can be
financing-POSITIVE. Treating financing as a uniform drag is wrong in sign for some trades.

**FF5. DXY escapes daily financing entirely — HIGH.** It is a Month1 future; the carry is
in the roll and the spread rather than a nightly charge. This slightly offsets its
worst-on-the-book 0.372R execution cost, but does not rescue it.

## The caveat that matters for the go-live decision

The 5%-overnight statistic is a property of the CURRENT book, which is mostly momentum
(holds minutes). **The go-live recommendation is breakout-only, and breakout holds days —
overnight exposure would go from 5% of trades to ~100%.** So financing becomes structural
rather than incidental. At the measured Gold rate that is still only 0.020R/night (corrected 2026-09-09), but it
should be charged per realised hold duration in every future breakout backtest, not
ignored and not charged at the 7.5%-of-notional estimate.

## Gaps
- **n is small**: 45 instrument-nights across 4 instruments. Rates are indicative, not precise.
- Rates track central-bank policy and IG's spread over it; they will drift.
- **No index DFB financing was observed** because the bot has never held an index overnight.
  Indices are DFBs and WOULD be charged; that rate is still unmeasured.
- Gold's 8 financing nights mix momentum-era and breakout-era positions at size 1.0.

---

# STOP-PLACEMENT PRE-FLIGHT BRIEF — `min_stop_distance` vs IG's `minNormalStopOrLimitDistance`

*Investigation only. No repo file modified, nothing deployed. Scratch: `/private/tmp/claude-501/-Users-paulturner-IG/6f107130-5cce-4510-9c2a-c5bc07b3ecf6/scratchpad/`*

---

## 1. WHAT THE DEFECT ACTUALLY IS

**The original framing is wrong, and there is no defect in the six numbers.** `config.min_stop_distance` is not, and was never, a mirror of IG's broker minimum — `main.py:1684-1686` names the two concepts explicitly ("config.py min_stop_distance is the strategy floor, but IG's actual minimum varies by account tier / region / CFD-vs-spreadbet"), and reconciles them at order time with `max(strategy_floor, broker_floor)`. Git history contains **zero** commits setting a value to track a broker minimum; the only two deliberate edits (`84c67a68` S&P, `54b5ad86` Gold) moved the value to raise the *derived* `min_stop × 20` stop cap — the opposite use. Worse, the premise table is a sampling artefact: re-measured in-session, **NASDAQ (4.0) and Russell (1.0) match config exactly**, FTSE is under by 4× not 8×, and S&P's config sits *above* IG. What the investigation did surface is (i) a **semantic collision** — one field doing five jobs (×20/×25/×50 ceiling lever, spread multiple, observed-rejection floor, broker mirror once, 0.5%-of-price in the backtest map) which is what manufactured this false alarm; and (ii) **three genuine, unrelated defects**: breakout-path cap-skips are logged but never journaled, the clamp raises the stop without rescaling the take-profit, and `client.py:403` defaults a missing `dealingRules` to `0.0` which silently disables the clamp.

## 2. IS LIVE ORDER PLACEMENT AFFECTED?

**NO on both paths — clamp fires before sizing, verified in code today and against 217 post-clamp live trades (zero sub-minimum stops).**

| path | call chain | verdict |
|---|---|---|
| **Momentum** | `on_candle_complete` → `analyze_market_from_stream` (`main.py:1224`) → `strategy.analyze` floor `src/strategy.py:188` → **clamp `main.py:1688-1708`** (`ig_min = live_market_info.min_stop_distance + 0.5`) → **sizing `main.py:1710-1717`** → `client.open_position` `main.py:1817` | safe |
| **Breakout** | `analyze_forex_breakout` → `breakout.analyze_breakout` floor `src/breakout.py:128` → `_execute_breakout_entry` → **clamp `main.py:872-879`** (`signal.stop_distance = max(signal.stop_distance, ig_min)`) → **sizing `main.py:889-892`** → `client.open_position` `main.py:900` | safe |

These are the **only two** `client.open_position` call sites; `src/client.py:731-806` does no clamping of its own; `src/risk_manager.py` has **zero** references to `min_stop_distance`. Clamp observed firing live: `2026-08-10 09:10 | [Hong Kong HS50] Raising stop 30.79 -> 40.50 (IG min 40.00)` → journal #294 sized from 40.5.

**Three caveats that qualify "safe", not overturn it:**
- Both clamps sit inside `if info:` — `get_market_info` returns `None` with no retry/cache fallback, and `client.py:403` defaults `min_stop_distance` to `0.0` on a 200 without `dealingRules` (fails the `> 0` test). Fails **closed** (IG rejects, signal lost). Zero occurrences in 24 days of logs (2026-07-27 → 2026-08-19).
- The breakout clamp is **silent** (bare `max()`); momentum logs it. A breakout stop regression would leave no forensic trail.
- **The clamp costs live R:R.** `main.py:1707-1708` raises `limit_distance` only if it is *below* `ig_min` — it never rescales. HK #294 ran at realised 1.52 R:R against a configured 2.0; GBP/USD #126/#132 at 1.92/1.78. Forward-looking, 39.2% of HK momentum candidates clamp, median effective R:R **1.17 vs 2.0**. This makes "config only corrupts measurement" **false for Hong Kong** — but the fix is in the clamp, not in the config number.

## 3. MONEY TABLE

Budget: `risk_amount = balance × risk_per_trade / max_positions` = 9226.5 × 0.02 / 8 = **£23.07** (`src/risk_manager.py:73`). Cap-skip requires `floored_up AND min_size × stop > £45` (`risk_manager.py:131-157`) — since £23.07 < £45 this collapses to `stop > 45 / min_deal_size`.

| market | cfg | IG (21:50Z / ~11:10Z) | floor binds — momentum | binds — breakout 1h | risk/trade | cap threshold | breach £45? |
|---|---|---|---|---|---|---|---|
| FTSE 100 (shadow) | 1.0 | 8.0 / **4.0** | 0.00% vs IG+0.5 | 0.00% | £23.07 max | 1125 pt | no |
| Wall Street | 4.0 | 12.0 / 12.0 | 0.00% | 0.00% (min stop on 141 break bars = 93.75, 7.5× IG's 12.0) | £23.07 max | 1125 pt | no |
| NASDAQ 100 | 4.0 | 8.0 / **4.0** | 0.00% | 0.00% | £23.07 max | 4500 pt | no |
| Japan 225 | 20.0 | 40.0 / **20.0** | 0.00% | 0.00% | £23.05 max | 1125 pt | no |
| Hong Kong HS50 | 20.0 | 40.0 / 40.0 | **34–39%** clamped (stop +30.9% med, size −24%) | 0.09% | £23.06 max | 1125 pt | no |
| US Russell 2000 (shadow) | 1.0 | 2.0 / **1.0** | 0.00% (10% vs the 21:50Z value) | 0.00% | £23.07 max | 1125 pt | no |

**Raising the six changes 0 of ~9,583 candidate bars' cap outcome, 0.00% cap-skip everywhere, and does not move £ risk/trade — sizing is risk-based, so a wider stop buys a smaller size at constant £.** Nothing becomes untradeable from this change.

**Two markets ARE in the Copper failure mode — neither caused by, nor fixed by, `min_stop_distance`:**
- **Gold (LIVE breakout today** — `market_modes.json` read 11:47Z: Gold `breakout`, DXY/Crude `breakout-shadow`): `min_deal 1.0` × 2×ATR stop → **15.87% of Donchian break bars exceed £45**. Verified on the VPS today: **9 cap-skip log lines, Gold, 2026-08-06 04:20–05:00 container-local**, `Min size 1.0 × stop 46.0 risks £46.02 > £45.00` — one whole entry dropped.
- **Japan 225 breakout (latent)**: at in-window `min_deal 0.04`, 1h 2×ATR stop median 737 pt → 75–84% floored, median forced risk **£29.60** vs a £23.07 budget, **6.2–6.8% cap-skipped**. One `/mode nikkei breakout` walks into it.

## 4. MEASUREMENT-ONLY EFFECTS, AND SIGN OF BIAS

| consumer | affected? | sign |
|---|---|---|
| **Breakout shadow** (`main.py:2384` snapshot, `:2432/2443/2477` resolver) | **NO — 0 of 76 rows.** Tightest row 6.43 vs a 2.5 clamp; 0.00% of archive 1h bars would ever bind | none |
| **Momentum bench/shadow** (`main.py:1460`, `:1671` — pre-clamp *by documented design*, `main.py:1654-1655`) | **YES, 3 of 92 rows**, net −0.133R | **\|R\| overstated** (too-small denominator): row id 1 by 2.02×. Forward: HK 75%, Russell 48%, FTSE 41% of 5m bars would record an unplaceable stop |
| **`src/backtest.py`** (≈55 scripts) | **NO** — hard-coded `MIN_STOP_DISTANCE_MAP` (`:51-58`), config never read; FTSE/WallSt/Japan/HK/Russell get `0.0` | n/a (but S&P 30.0 / NASDAQ 100.0 in that map are 15×/12.5× IG — its own divergence) |
| **Breakout sweeps** | **NO** — synthetic `median_close × 0.0005` / `0.0003` | n/a — **the breakout PF/R figures in MEMORY.md are unaffected** |
| **Root `backtest.py`** (5–8 scripts) | **YES** — `:431` floor and `:433` cap `(min_stop × 20)` with **no price term**, unlike live | AI Index **54.78%** of 5m bars capped to 20 pt (live caps 0.00%); raising would *loosen* it and make pre/post runs **non-comparable** |

The **−15.86R breakout-shadow tally is not biased by `min_stop_distance`**; current value −16.034R (24 closed live rows). It *is* optimistic by cost: 0.845R of stored one-way spread → −16.879R net. **UNRECONCILED:** stored spread implies 0.035R/trade while the entry-fill work recorded `cost_pips ≈ 0.16R`; at 0.16R the tally is nearer −19.9R.

## 5. ARE IG'S VALUES SESSION-STABLE? — **NO. Proven, two ways.**

Four fresh `get_market_info` snapshots (10:56, 11:08, 11:10, 11:16 UTC on 2026-08-19), mutually identical, vs the 21:50Z capture: **5 of 13 minima halve** — FTSE 8→4, NASDAQ 8→4, Russell 2→1, S&P 2→1, Japan 40→20 — always by exactly 2×; **Japan `minDealSize` 0.5 → 0.04** (12.5×); spreads roughly quarter. Independent corroboration from pre-clamp orders (before `239afd6`, 2026-04-28), the only uncontaminated observations: IG **accepted** Russell stops of **1.77** (2026-04-17) and **1.70** (2026-04-27) — impossible if the 2.0 capture applied. `unit == "POINTS"` on all 13 epics (prior unknown, now closed). This **falsifies `src/client.py:1088`**, which asserts the value is "not a tick-by-tick quantity, so a day-long cache is ample" — the 24h cache can serve a stale out-of-hours value.

**Reviewer disagreement, adjudicated against `config.py` trading windows (all UTC):** the ~11:10Z samples fall **inside** the bot's window for FTSE (8–17), Wall Street / NASDAQ / Russell (4–20), AI (4–22) and forex/commodities (23–21) — the safety reviewer is right that those readings are the operative ones, since that is when orders are placed. But they fall **outside** Japan (0–8, `config.py:835-836`) and Hong Kong (1–9, `:847-848`) — the premise reviewer is right that **Japan and HK have never been sampled inside their own trading windows.** Partial rescue for HK only: the 2026-08-10 clamp log at 09:10 BST = **08:10 UTC** is inside HK's 1–9 window and confirms 40.00 with an accepted order. Japan's in-window minimum is **entirely unmeasured** (though 11 live Japan trades at 0.04-multiples prove `minDealSize = 0.04` in-window).

**Honest count: config is below IG's operative minimum on Wall Street (3×), FTSE (4×), and Hong Kong (2×, one in-window datapoint). NASDAQ, Russell match. Japan unknown.**

## 6. RANKED ASSUMPTIONS A PRE-FLIGHT MUST STATE (worst consequence first)

1. **"IG's minimum is a fixed instrument property, so a captured number can be hard-coded."** FALSIFIED (§5). Worst case: hard-coding the 21:50Z values pins config **above** IG's in-window minimum on FTSE/NASDAQ/Japan/Russell, permanently. Both clamps are monotone upward (`main.py:1701`, `:879`) — **nothing in the codebase ever lowers a stop.** A too-low config self-heals every order; a too-high one never does.
2. **"`min_stop_distance` is a broker mirror."** FALSIFIED (§1). Changing it silently retunes `max_sane_atr` (×50), `max_stop` (×20), `max_safe_stop` (×25) and the root-backtest cap (2–8× shift). Live ceilings are price-dominated today so nothing moves — but that is arithmetic on today's prices, not a property.
3. **"`rejected_signals` measures the cap-skip rate."** FALSIFIED, verified today: `main.py:891-893` logs and returns with no journal write. `rejected_signals` holds **12 cap-skip rows ever, all momentum, all 2026-06-10→06-29, none Gold** — while 9 real Gold breakout cap-skips sat in the log on 2026-08-06. The clearing query for this change returns a **false zero for every breakout market**.
4. **"The clamp makes live neutral, so the config value is measurement-only."** FALSIFIED for Hong Kong: the clamp raises the stop but not the limit (`main.py:1707-1708`), degrading R:R on ~39% of HK candidates to a median 1.17 vs 2.0. And raising HK's floor would move the take-profit (`src/strategy.py:204`) on **38.5%** of candidates — an unbacktested live P&L change.
5. **"IG accepts orders at IG's stated minimum."** Contradicted in-repo: `config.py:1134` EUR/USD "IG rejects stops at minimum"; `:1153` GBP/USD "IG rejects at 3.0 when pre-London spread widens"; `src/client.py:1047-1063` records a DXY amendment succeeding ~3.5 pt above a stated 10.0 pt minimum. The clamp buffer is +0.5.

## 7. OPTIONS AND RECOMMENDATION

**(a) Do nothing** — correct for the six numbers, wrong overall: it leaves the three collateral defects standing.
**(b) Edit the six numbers** — **reject**, because 2 of 6 already match in-window, 2 more are unmeasured in-window, and hard-coding a snapshot trades a self-healing error for an uncorrectable one.
**(c) Add a separate broker-minimum field refreshed from the API** — **reject as a live-path input**, because the live path already fetches fresh and uncached at order time, so a stored mirror only adds a staleness surface on a value now proven to swing 2× intraday. (A log-only/backtest-only variant is defensible, and would fix §4's root-`backtest.py` divergence.)

**RECOMMENDED — (d), three separable items, none of which touches the six numbers:**
1. **Map the schedule before anyone freezes a number.** `get_market_info` is free. Log `minNormalStopOrLimitDistance` + `minDealSize` for all 13 epics hourly for 48h; the 21:00–22:00 UTC transition and the Japan/HK windows (0–9 UTC) are unsampled. Reconsider `MIN_STOP_DISTANCE_TTL_HOURS = 24`.
2. **Journal the breakout path's rejections** (`main.py:891-893` → `_log_suppressed_signal`). Highest-value item here: it is blind to `/healthcheck` and to `rejected_signals`, it already cost one live Gold entry, and Gold is the only market on live breakout.
3. **Rename/document the field** (`strategy_min_stop`, or a rationale comment per value) so the two concepts stop sharing a name. Zero behavioural risk; this is the actual root cause of the false alarm.

Also worth a separate pre-flight, deliberately **not** bundled: the clamp's failure to rescale `limit_distance` (~40% haircut on HK's reward leg), and `client.py:403` defaulting to `0.0` instead of `None`.

## STILL UNKNOWN — HUMAN MUST DECIDE

1. **Japan's and Hong Kong's in-window minima** (0–8 / 1–9 UTC). Never sampled. HK has one 08:10 UTC datapoint (40.0); Japan has none. Any HK/Japan decision rests on this.
2. **Whether IG's stated minimum is IG's rejection threshold** — repo evidence says no on EUR/USD, GBP/USD and DXY. The +0.5 buffer may be too small at pre-London spreads.
3. **Whether momentum shadow *should* record pre-clamp stops.** `main.py:1654-1655` says yes by design (signal quality ≠ execution) — but that makes shadow R non-comparable to live R on FTSE/HK/Russell for 41–75% of future rows. Design call, not a bug.
4. **Cost charge for breakout-shadow R**: 0.035R (stored spread) vs 0.16R (`cost_pips`). Do not quote a cost-adjusted tally until reconciled; the gap is −16.9R vs −19.9R.
5. **The −15.86R figure's provenance** — irreproducible from the current table (−16.034R live-closed). Treat as a stale snapshot.
---

## 2026-08-20 — "Is it the strategy or the settings?" — the live book answers it in R

**Question.** After a full year of paper trading the bot is down in £ and no closer to
go-live. Two proposed routes: (a) go back to basics and source new strategies from the
TradingView library, or (b) keep fine-tuning what we run. Which?

**Hypotheses.**
- H1 — The entry signal is weak; better signals exist and we haven't found them yet.
- H2 — The settings are wrong; the right per-market parameters would make it profitable.
- H3 — The strategies are fine but execution cost eats the edge.
- H4 — There is no edge of *tradeable size* available from past-price rules on these
  instruments, and the paper year has now measured that rather than failed to.

### Evidence — live journal, decomposed in R (n=317 closed, size-invariant)

R = pnl / (size x initial stop_distance), so it is comparable across risk-% eras and
across the Gold min-size distortion that dominates the £ figures.

| bucket | n | avgR | totalR | t | 95% CI on avgR |
|---|---|---|---|---|---|
| ALL CLOSED | 317 | **-0.041** | -13.04 | -0.84 | [-0.137, +0.055] |
| pre-MACD-gate | 262 | -0.047 | -12.27 | -0.86 | — |
| post-MACD-gate | 55 | -0.014 | -0.76 | -0.13 | — |

Pooled per-trade sd of R = **0.87** (live momentum), materially lower than the breakout
study's 1.64R because momentum exits cut trades short. That matters for power:
n = (2*0.87/0.10)^2 = **302 trades to resolve a +0.10R edge at t=2 — and we have 317.**

**This is the key structural difference from the breakout power result.** The breakout
arm needs ~2,400 trades (~7 yr) because its R distribution is fat-tailed. The momentum
arm does not. **The paper-trading year was adequately powered for the momentum arm and
returned a negative.**

Best market in the book is NASDAQ 100 at +0.223R (n=31, t=+1.86, CI [-0.012, +0.457]) —
the only arm even approaching significance, and it does not clear it.

### Evidence — cost is NOT the binding constraint for momentum

Live spread snapshot 2026-08-20 08:27 BST, cost/R = spread / median realised stop:

| market | cost/R | | market | cost/R |
|---|---|---|---|---|
| NASDAQ 100 | 0.026 | | Wall Street | 0.064 |
| Japan 225 | 0.029 | | S&P 500 | 0.067 |
| GBP/USD | 0.030 | | Hong Kong HS50 | 0.094 |
| Gold / EUR/USD | 0.031 | | **Crude Oil** | **0.185 FAIL** |
| FTSE 100 | 0.041 | | **Dollar Index** | **0.400 FAIL** |

Ten of twelve markets sit **inside** the 0.10R go-live gate. This **corrects the framing
carried over from the breakout study**: the 0.139R cost figure there is dominated by
0.286xATR *entry slippage on the channel break*, not by spread. Momentum pays ~0.03-0.09R
and is still flat. So:

- **Momentum: cost is low, gross edge is ~zero.** Adding back cost puts gross at ~+0.01R.
- **Breakout: gross edge real (+0.191R, t=+3.85, n=676), 73% destroyed by entry slip.**

Two arms, two *different* failure modes. Conflating them has been a persistent error.

### Confidence

- **H4 — HIGH for the momentum arm specifically.** n=317, CI upper bound +0.055R.
  Caveat that lowers it from HIGH-plus: trades are **not independent** (correlated markets,
  clustered in time), so effective n < 317 and the true CI is wider — realistically the
  upper bound is +0.05 to +0.09R rather than +0.055R. Either way an edge worth trading
  (>= +0.10R) is excluded. Also note this rules out **momentum as operated across 21
  markets and many config eras**, not momentum in principle.
- **H3 — HIGH for breakout, REFUTED for momentum.** See cost table above.
- **H2 — REFUTED (prior work).** Per-EPIC walkforward: 21/21 profitable in-sample,
  12/20 out-of-sample. `min_confidence` is regime-gated and bimodal so sweeping it is a
  no-op. Settings do not port across timeframes.
- **H1 — LOW support, and the test was weak.** 12 Alorse Pine strategies ported: all 12
  net-negative pooled OOS; best -0.028R vs incumbent -0.049R. **But that design had ~1%
  power at 60-cell correction**, so "nothing survived" was foreclosed. The load-bearing
  evidence against H1 is not the significance tests — it is the pooled point estimates all
  leaning negative, plus the barrier test below.
- **Mean reversion — DEAD, HIGH, fourth independent confirmation.** Symmetric 1R-barrier
  hit rate 49.50%, 95% CI 48.08-50.93%, n=4737.

The barrier test is the deepest explanation available and it applies to *any* past-price
rule: at these horizons on these instruments, direction is a coin flip. TradingView hosts
~100k published strategies but every one of them is a function of the same OHLCV series.
Sampling more of them is sampling from a distribution already measured as centred on zero.

### Self-critique

- **Short holds look terrible (<=15m: n=141, -19.00R) and 1-4h looks great (n=29, +8.96R).
  This is CONFOUNDED and must not be acted on.** A trade that goes wrong immediately exits
  immediately; hold time is an *outcome*, not a treatment. Same trap for the RSI-exit
  bucket (+1.179R, WR 95.5%, n=22) — RSI-overbought only fires after price has already run,
  so it marks good trades rather than causing them. Neither is evidence for holding longer.
  Testing it needs a replay that forces longer holds, not a cross-section. — LOW
- The "LIMIT" classification (any `Stop/limit hit` finishing positive) is **contaminated by
  break-even-stop hits**, which is why it averages +0.376R rather than the ~+2R a real
  take-profit would pay. The BE-at-0.7 setting converting winners into scratches is a live
  hypothesis, NOT yet a finding — and it is adjacent to the already-REFUTED Gold
  profit-protection result, so it needs its own pre-registered test before any change.
- R uses the *initial* stop; break-even moves mean realised risk < initial risk on some
  trades, mildly inflating |R| on the loss side. Small, and it biases against the bot.
- Survivorship/snooping: the per-market table is 21 markets deep and the best one (NASDAQ)
  is exactly what you would expect the max of 21 noisy draws to look like. Do not promote
  on it.

### Conclusion

**Neither route the question offered is the right one.** Fine-tuning is refuted (H2) and
strategy-shopping is sampling from a measured-zero distribution (H1/H4). The one place a
*measured, statistically significant* quantity is being destroyed by something mechanically
fixable is **breakout entry slippage**: +0.191R gross, 0.143R lost to filling market-on-close
after the channel break. That is an execution problem, not a strategy problem, and it is the
only lever left that acts on a number we have actually established.

### Next steps (ranked)

1. **Breakout entry via resting stop-order at the channel level** instead of market-on-close.
   Directly attacks 0.143R of a +0.191R edge. Needs a pre-flight (order path).
2. **Retire the momentum arm** or cut it to the one or two markets with any positive lean.
   It has been measured and it is flat; continuing to run it 13-wide generates cost and
   noise without generating information.
3. **Pre-registered BE-stop test** (does BE-at-0.7 convert winners to scratches?).
4. Do NOT: source more TradingView strategies, sweep more parameters, or add markets.

**Open.** Non-price data (economic calendar, carry/rate differentials, cross-asset) is the
only genuinely unexplored axis. No evidence behind it, and it is a large build — flagged,
not recommended.

---

## 2026-08-20 — Per-market triage: enable, disable, or switch strategy?

**Question.** Does the accumulated data justify disabling any instrument, enabling any,
or switching any between momentum and breakout?

**Hypotheses.**
- H1 — Some markets are structurally untradeable (cost) and should go regardless of edge.
- H2 — Some markets show enough edge separation to promote/demote on performance.
- H3 — Some markets are on the wrong strategy and should switch momentum <-> breakout.
- H4 — Nothing is decidable at this sample size and the honest answer is "no change".

### Evidence 1 — cost, and a correction I nearly shipped

Cost is the ONE quantity measurable at this sample size, so it is the only defensible
basis for a per-market decision. First pass used the screener's `ATR/Spread` (logged
6x/day + every 30 min) pooled across all sessions:

| market | unweighted cost/R | verdict |
|---|---|---|
| Hong Kong HS50 | 0.173 | FAIL |
| S&P 500 | 0.121 | MARGINAL |
| Wall Street | 0.117 | MARGINAL |

**That was wrong, and the error was mine.** An unweighted median samples hours the bot
does not trade equally. Re-bucketing `ATR/Spread` by hour-of-day and weighting by the
hour-of-day distribution of each market's REAL entries:

| market | unweighted | **entry-weighted** | delta | gate |
|---|---|---|---|---|
| AI Index | 0.067 | **0.199** | +0.132 | FAIL (but n=2) |
| Hong Kong HS50 | 0.173 | **0.111** | −0.062 | MARGINAL |
| Crude Oil | 0.096 | 0.096 | 0.000 | pass |
| Wall Street | 0.117 | **0.092** | −0.025 | pass |
| S&P 500 | 0.121 | **0.083** | −0.038 | pass |
| Gold | 0.067 | 0.062 | −0.005 | pass |
| FTSE 100 | 0.079 | 0.060 | −0.019 | pass |
| EUR/USD | 0.044 | 0.043 | — | pass |
| GBP/USD | 0.045 | 0.042 | −0.004 | pass |
| NASDAQ 100 | 0.046 | 0.035 | −0.011 | pass |
| Japan 225 | 0.058 | 0.032 | −0.026 | pass |

**The bot times its entries into CHEAPER hours than the session average in 10 of 11
markets.** That is an unlooked-for positive and it reverses the S&P/Wall St verdict.
Only AI Index goes the other way (+0.132), and at n=2 entries the weighting is not
trustworthy — it is already `shadow_only` so nothing live depends on it.

DXY is absent from the screener series (scored `[OFF]` almost always); a direct snapshot
gives **0.400R** — spread 8.0 against a 20.0 stop. It is already `breakout-shadow`, so
this is a reason to keep it benched, not a new action. — HIGH

### Evidence 2 — edge does not separate anywhere

Per-market momentum edge in R, 95% CIs (n=317 pooled). Widths are ±0.27 to ±0.78R.
Best is NASDAQ +0.223R (n=32, CI [−0.012, +0.457]) — which is **exactly what the maximum
of 21 noisy draws looks like** under a global null. Largest non-Gold sample is Wall
Street, n=48, −0.051R, CI [−0.279, +0.177] — contains zero comfortably.

No market separates from zero. Promoting on the best or demoting on the worst is
selection, not inference. — HIGH

### Evidence 3 — no breakout flip is supported

Live-forward breakout shadow: **−0.53R/episode pooled, n=29, 10 of 11 markets negative**
(after repairing the corrupted NASDAQ row #134, see the cd0b4a8 entry). Per-market n is
1–6, so the per-market numbers decide nothing, but the *uniformity* is the signal: this
is the observer doing precisely the job it was installed for, and it says no.

Reverse direction (take something OFF breakout) is equally unsupported: Gold breakout
live −0.067R (n=7) vs Gold momentum −0.033R (n=66) — both ~zero, n=7 cannot decide.
GBP/USD breakout live −0.214R (n=6) but its 730d backtest is the book's best (PF 1.89);
six trades must not overturn two years. — HIGH for "no flips", LOW on any per-market number

### Confidence / self-critique

- **H4 is the supported answer.** H1 fails once cost is measured correctly; H2 and H3
  fail on power.
- **What would disprove this:** a market whose entry-weighted cost exceeds ~0.15R with a
  trustworthy n. AI Index is the only candidate and needs more entries to qualify.
- **Simpler explanation checked:** "no change" could be laziness dressed as rigour. It is
  not — the cost analysis was run to find disables, produced three candidates, and two of
  them dissolved under a *better* measurement rather than a weaker one.
- **Survivorship:** deliberately not acting on the per-market table is the whole point;
  it is 21 markets deep and its extremes are noise.
- **On demo, disabling destroys information.** While paper trading, a market that is not
  structurally untradeable is worth more ON than OFF. This asymmetry flips at go-live,
  where GO_LIVE_CRITERIA caps live markets at 3.

### Conclusion

**No instrument changes. No strategy switches.** Two watch items for v3:
AI Index entry-weighted cost (needs n), Hong Kong at 0.111R (marginal, over gate).

### Next steps

1. Let Phase 1 tick-entry logging accumulate — it is the only live experiment running.
2. Re-run this triage at v3 with the AI Index and HK entry counts grown.
3. Do NOT act on the per-market momentum table at any n reachable this year.

---

## 2026-08-21 — Wall Street: "signals wrong, or spread, or strategy?"

**Question.** Wall Street is the worst market in the book (−£149, ~5W/14L on the
headline). Is the cause (a) bad signals, (b) cost/spread, (c) the strategy, or
(d) none of these?

**Hypotheses.** H1 cost · H2 direction asymmetry · H3 exit mechanics ·
H4 noise at small n · H5 regime.

**Evidence.**

*H1 COST — REJECTED (MEDIUM).* Round-trip spread ÷ median stop actually used:
Wall St 0.151R, S&P 0.136R, NASDAQ 0.086R, Japan 0.061R, Hong Kong 1.084R.
Wall St is mid-pack and near-identical to S&P — yet S&P is break-even and Wall
St is not, so cost does not separate them. Hong Kong carries by far the worst
cost and is the second most profitable (+1.86R, PF 1.95). ⚠️ Measured ~22:00 BST
with US/HK cash closed, so all spreads are out-of-hours inflated; the relative
comparison is indicative, not exact. Re-measure in-session before quoting.

*H2 DIRECTION — CONFOUNDED, not supported (MEDIUM).* Live split looks strong:
BUY n=34 avgR −0.242, SELL n=16 avgR +0.252, diff +0.494R, t=2.22 (p≈0.03).
**But the sides are not interleaved.** Monthly: 2026-07 was 10 longs, −6.31R and
**zero shorts** — 77% of the entire long deficit sits in one month with no short
control. Sequence shows an 18-trade run of consecutive longs. So "longs are bad"
and "July was bad" are not separable in this sample. Prior Yahoo sweep across two
windows found Wall St **flat both ways in both windows — no asymmetry**
([[project-indices-direction-sweep-2026-07]]), which explicitly warns that
single-window direction verdicts are noise. Post-gate the asymmetry does persist
(BUY −3.04R/8, SELL +1.31R/5) but n is far too small to promote.

*H3 EXIT — entangled, not independent (LOW).* "MACD histogram negative for 3
candles" is the single biggest drag (n=15, −4.89R, avgR −0.326) — but that is the
LONG exit, so it re-states H2 rather than adding to it.

*H4 NOISE — STRONGLY SUPPORTED (HIGH).* All-time avgR −0.084 (n=50), and
post-MACD-gate avgR −0.133 with **95% CI [−0.507, +0.240] — comfortably includes
zero**. Wall Street is not statistically distinguishable from break-even.

*H5 REGIME — supported by prior work (MEDIUM).* The 2026-07-13 investigation of
this same question concluded "Wall St momentum broadly unprofitable across ALL
hours → a REGIME (chop) problem, not a session-structure problem"
([[project-wallst-session-filter-2026-07]]).

**KEY FINDING (HIGH).** Bucketed by config era, the damage is almost entirely
PRE-gate. Post-2026-07-24 the cumulative R runs:
`+0.34 −0.26 −1.00 +1.07 −0.46 +0.00 +0.12 +0.00 +0.82 +0.37 −1.00` = **exactly
0.00R over 11 trades**, then today's two losses take it to −1.73R over 13. Until
today, post-gate Wall Street was dead flat. The MACD coherence gate deployed at
the v2 review appears to have done its job, and today is a 2-trade drawdown on
top of a flat series — not evidence of a new problem.

⚠️ The headline **£** figure badly overstates recency: risk-per-trade changed on
2026-08-20, so recent trades carry far more £ per unit R. Use R, not £.

**Conclusion.** Most supported: **H4 + H5** — Wall Street is a marginal,
regime-sensitive market that is statistically indistinguishable from break-even,
and the alarming headline is dominated by pre-gate July. Ruled out: cost (H1).
Not supportable on this sample: direction asymmetry (H2), which is confounded
with time and contradicted by the prior two-window backtest.

**Open questions / next steps.**
1. Re-measure spreads IN-SESSION — the H1 rejection currently rests on
   out-of-hours quotes.
2. The prescribed test for H2 is the **IG candle archive walk-forward via live
   `analyze()`** (not Yahoo) — per the direction-sweep memory. Only that can
   separate "longs are bad" from "July was bad".
3. Decision question, separate from the statistics: per
   [[feedback-per-epic-profitability]], a reliably break-even market still
   consumes a position slot and adds variance without adding expectancy. Culling
   Wall Street is defensible on portfolio grounds even though "it is broken" is
   NOT supported. This belongs in the v3 review (agenda item 1), not a same-day
   reaction.

### 2026-08-21 (later) — IG archive walk-forward on the Wall Street direction question

**Method.** `scripts/backtest_wallst_direction_archive.py`. IG candle archive
(14,389 native 5m bars, 2026-06-12 → 2026-08-21), driven bar-by-bar through the
live `TradingStrategy.analyze()` and `should_close_position()`. HTF computed from
CLOSED hourly bars only (resample → shift(1) → asof-merge) to avoid the
`htf_series` look-ahead class. Run in `.venv-bt`, which is now byte-identical to
the container, so no CPU load on the live bot and no validity gap.

**⚠️ Two harness bugs, both caught by the POSITIVE CONTROL failing. Keep controls.**
1. One spread (4.8) applied to every market. S&P's median stop is 8.8 points, so
   that charged it 0.55R of pure cost per trade → S&P came out at PF 0.13. Fixed
   to per-market spreads; S&P moved to PF 0.79, near its live break-even.
2. Confidence gated on the STRATEGY PROFILE's `min_confidence` instead of
   `MarketConfig.min_confidence` (`main.py:1751`).

**STRUCTURAL FINDING — the direction question is largely moot (HIGH).**
`main.py:1685` applies a GLOBAL direction gate driven by the S&P 500 HTF trend:
regime BULLISH blocks every SELL, BEARISH blocks every BUY, NEUTRAL blocks all
trades. **A market's live long/short mix is therefore not a free choice — it is
dictated by what the S&P was doing at the time.** That mechanically explains why
2026-07 was 10 Wall Street longs and zero shorts (S&P regime bullish throughout),
which was the confound flagged earlier the same day. "Make Wall Street short-only"
is not a coherent request: the regime gate already decides direction book-wide.
Modelling the gate is also worth +5.89R over the window (n 87→70, −19.29R→−13.40R),
i.e. the gate is doing real work.

**RESULT — no direction asymmetry (HIGH).** Wall Street, gate on:
| side | n | WR | sumR | avgR | PF |
|---|---|---|---|---|---|
| BUY | 48 | 29.2% | −10.02 | −0.209 | 0.54 |
| SELL | 22 | 31.8% | −3.38 | −0.154 | 0.59 |

Gap is **0.055R/trade** — negligible, versus the +0.494R the live journal
suggested. Fold verdicts across 5 consecutive windows: `BUY, SELL, SELL, BUY,
SELL` — flips. Two independent methods now agree (Yahoo two-window 2026-07;
IG archive 2026-08): **Wall Street has no exploitable direction asymmetry.**
The live split was the July/regime confound, confirmed.

**⚠️ POWER CAVEAT (HIGH).** The S&P control did NOT reproduce its known long-only
edge (my run: BUY PF 0.64 vs SELL PF 0.92 — shorts better). This is the documented
behaviour, not a new bug: [[project-indices-direction-sweep-2026-07]] records that
S&P's asymmetry appears "ONLY on the big 1h sample (BUY PF 12.3 vs SELL 0.35), not
the thin 5m one". **So this harness can fail to find an asymmetry but cannot prove
one absent.** The Wall Street conclusion rests on the AGREEMENT of two methods,
not on this run alone.

**Secondary (MEDIUM).** Over the same window the archive says Wall Street momentum
is unprofitable in BOTH directions (PF 0.55, −13.40R over 70 signals) — a harsher
read than live's post-gate flat. The replay does not model the screener, position
caps or cooldowns, so live trades a filtered SUBSET of these signals; the gap
between −13.40R replayed and ~0.00R realised is the value those gates add.

**Next.** Re-run when the archive reaches ~180 days; at 70 days a 5m sample
provably cannot resolve a direction structure. Nothing here justifies a config
change.

### 2026-08-21 — "Is the screener any good? Can it be improved?"

**Premise check.** The screener does NOT decide whether a signal is any good — it
decides which 11 of 13 markets get slots. By volume it is only the 4th-largest
entry gate (all-time `rejected_signals`): Outside hours 195 · Confidence 178 ·
Direction-restricted 137 · **Screener-inactive 99** · Pullback-expired 85 ·
Regime NEUTRAL 84 · Regime BULLISH-blocks-SELL 63 · Regime BEARISH-blocks-BUY 35.
The three regime gates together (182) outweigh it.

**It passed Wall Street.** Today's screen had Wall Street ACTIVE at 62/100. So the
screener is neither saving nor failing us there — it is letting it through, which
is correct behaviour for its actual job (Wall Street's ADX/spread/vol were fine).

**The cap problem was already found AND fixed.** 2026-06 measurement
([[project-screener-veto-analysis]]): score 0–34 vetoes −0.99R (threshold correctly
blocked losers), score 45+ "Below top 8" vetoes **+3.27R** (the cap blocked
winners). Fix = cap 8→11 + 30-min re-screen (`cc84594`, `eaca8b2`).

**NEW (HIGH): the cap no longer binds.** Of 18 vetoes since that fix, 11 are CAP
vetoes and **all 11 are Hong Kong, all between 2026-06-12 and 2026-06-19**. There
have been **ZERO cap vetoes in the two months since 2026-06-19**; the remaining 7
are quality vetoes (score<40), the kind prior measurement showed correctly block
losers. This effectively answers the overdue "re-pull in ~2wk" review trigger: the
sample is thin *because the problem was fixed*, not because we stopped looking.

**Headroom (MEDIUM).** ~60 of the 100 score points duplicate what `analyze()`
already gates on (ADX 25, trend 20, HTF 15). The non-redundant contribution is the
ATR/spread tradeability filter (25) — the strategy is blind to spread — plus
portfolio allocation. So "improve the score" mostly means improving things the
strategy already does, on a component whose measured cost has already been removed.

**Conclusion.** Little measurable headroom left in the screener, and it is the
wrong lever for the Wall Street problem anyway: the screener ranks CURRENT
tradeability (a regime question), not "is this market ever worth trading" (a
config question). A market that should not trade should be disabled, not
down-scored. Conflating the two is what the question assumed.

**Next.** Nothing to change. If Wall Street is to go, that is a v3 cull decision.

---

## 2026-08-31 — Which MACD settings still need testing, given the hardened backtester?

**Question.** After `117a4e8` (three optimism defects), `5cba8b3` (htf_series look-ahead
+ 365d window) and `b8a1114` (re-entry cooldown after ANY close), which MACD-related
settings are (a) untested, (b) tested but with now-suspect evidence, or (c) settled?

**The MACD surface (code inventory, not memory):**

| Setting | Where | Status |
|---|---|---|
| Periods 12 / 26 / 9 | `indicators.py:249` — `calculate_macd(df["close"])` with **no args** | **NEVER tested; not reachable from config.** EMA/RSI read `params`, MACD does not. |
| Exit confirmation length (3 bars) | `strategy.py:761` `range(1,4)`, hard-coded | Tested ONCE, Crude only, 2026-06-25 — **pre-`117a4e8`, so suspect** |
| `use_macd_exit` on/off | `config.py`, 14 profile sites | Partially (Crude, Gold, per-EPIC WF) |
| Entry coherence gate (2 of 3) | `strategy.py:296` `range(1,3)` | v2 `a41013e`. Primary evidence was a **journal replay of real trades**, which `117a4e8` does not touch → still sound |
| `macd_factor` confidence weight (0.2) | `strategy.py:612` | Never swept; bimodality documented in the FTSE sweep |
| MACD divergence as an ENTRY | strategy-screening study | **REFUTED** — ranked 11th, pooled OOS −0.260 on n=50 |

**Live surface after the 2026-08-31 Wall Street demotion:** the MACD exit now governs
exactly **four** live markets — S&P 500, NASDAQ 100, Japan 225, Hong Kong HS50 — all 5m,
so MACD-3 = 15 minutes for every one of them. Gold/DXY/forex run `use_macd_exit=False`;
Crude's `crude` profile has it True but Crude is breakout-shadow, so it is dormant.
**The candle-interval half of v3 item 14 is therefore currently MOOT** (it would matter
only if a non-5m market were promoted to momentum).

**Hypotheses.**
- **H1 — the MACD-3 per-EPIC audit is newly viable and is the high-value test.** SUPPORTED
  (HIGH). `117a4e8` defect #1 was *specifically* exit resolution (stop/TP vs close, and
  stop-beats-target within a bar). An exit A/B run before that fix was comparing fantasies.
  `b8a1114` additionally lets the engine model the post-close cooldown — and MACD-3 is the
  exit that produces the most closes, so the churn loop it drives was previously unmodellable.
- **H2 — the periods (12/26/9) are the largest untested surface.** TRUE but LOW value
  (MEDIUM). It is a 3-integer grid, and `project-per-epic-walkforward` already showed
  21/21 in-sample vs 12/20 OOS for exactly this kind of per-market parameter search.
  Adding a config knob would also be a code change on the signal path.
- **H3 — nothing needs testing; the binding constraint is cost/market quality.** PARTLY
  SUPPORTED (MEDIUM-HIGH) and the strongest competing view. Wall Street lost on *every*
  exit type; Crude's best exit was still PF 0.67 after spread; per-EPIC WF says settings
  do not port. Live post-gate MACD-3 across the four surviving markets is **−£5.31/20t**
  — noise. So the honest prior is that exit tuning is second-order.

**Evidence — post-gate MACD-3, per EPIC (the four live markets):**
S&P +£13.16 (2t) · Hong Kong +£3.59 (4t) · NASDAQ −£4.07 (9t) · **Japan 225 −£17.99 (5t)**.
Japan is the only clearly negative one. Samples are far too small to decide live (2–9
trades) — which is precisely why this is a backtest question.

**Finding — live/backtest MACD discrepancy (⚠️ CORRECTED 2026-08-31 — see below).**
`src/backtest.py:642` uses `all(h < 0 for h in last_3 if not pd.isna(h))`. The NaN filter
makes `all()` vacuously satisfied on partial warm-up, so with bars `[finite_neg, NaN, NaN]`
the backtest fires a MACD exit on **one** bar of confirmation instead of three. Live cannot
do this — `_finite()` (the `402484f` NaN gate) holds instead. The outer `macd_hist < 0`
guard blocks the all-NaN case, so the exposure is only the ~2 bars at each contiguous run's
warm-up boundary (MACD hist warm-up = 26+9 = 35). Immaterial on a 730d run; matters if the
audit slices into many folds/segments, where every fold start hits it. **Close this before
running the audit**, since the audit's value rests on believing the engine.

> **CORRECTION (same day, before the audit ran).** The materiality above is WRONG and the
> regression test's own premise-guard disproved it. `calculate_ema` is
> `ewm(span=…, adjust=False)` with **no `min_periods`**, so `macd_hist` is finite from bar 0
> and there is **no NaN warm-up at all** — and it stays finite even when a `close` is NaN,
> because `ewm` skips NaNs. `MACD_HIST_WARMUP_BARS = 26+9` marks statistical convergence,
> NOT a NaN boundary (contrast `calculate_rsi`, which sets `min_periods` and genuinely does
> emit NaN). The vacuous predicate was therefore real **as code** but **unreachable through
> `calculate_macd`**. The fix was kept as defensive hygiene and to make the engine mirror
> live exactly, but it **changes no existing backtest number**, and it was **not** a
> prerequisite for the audit. Confidence: HIGH (empirically verified, pinned by
> `tests/test_indicator_nan_guards.py::TestBacktestMacdExitMatchesLive`).
> Lesson: "live has a `_finite` gate here" does not imply "this indicator goes NaN" — check
> the indicator's own `min_periods` before asserting a warm-up boundary exists.

**Correction to my own 2026-08-31 note.** I wrote in the v2 outcome file that item 14 should
wait until Wall Street's demotion "has data". That was over-cautious: the reason to wait was
that the *pooled* MACD-3 figure is dominated by Wall Street, but a **per-EPIC** audit is by
construction immune to that. It can run now, provided results are read per-market and never
pooled, and provided Wall Street is reported separately as shadow.

**Confidence.** H1 HIGH · H2 MEDIUM · H3 MEDIUM-HIGH · NaN discrepancy HIGH (existence),
LOW (materiality) · "candle-interval question is moot" HIGH.

**Next steps (ranked).**
1. Fix the backtest NaN-filter discrepancy (~3 lines, mirrors live `_finite`).
2. Run item 14 as a confirmation-LENGTH sweep (N = 2/3/4/5) on the four live markets, entry
   FIXED, only the exit varying — the `scripts/backtest_crude_exit.py` method. Prior from
   Crude is that macd5 > macd3, so N=3 is not obviously right. Charge realistic spread.
3. Only if (2) shows a consistent cross-market direction, consider `use_macd_exit=False` for
   Japan 225 as a single-market question.
4. **Do NOT** grid-sweep 12/26/9, and do NOT revisit MACD divergence — both are
   data-snooping or already refuted.

---

## 2026-08-31 (b) — MACD exit-LENGTH sweep, per EPIC (v3 item 14) — RESULTS

**Method.** `scripts/backtest_macd_exit_length.py`. Entry pinned to each market's live
profile; ONLY `macd_exit_bars` varies (N=2/3/4/5, plus OFF = `use_macd_exit=False`). Driven
through the hardened `src/backtest.py` so `117a4e8` applies (intrabar stop/TP on low/high,
gap-through fills at the open, stop beats target in-bar, no HTF look-ahead). 80 days of
IG-NATIVE 5m archive (from 2026-06-12), not Yahoo. `force_profile_stop=True`.

**Three engine gaps found and closed while building this — all pre-existing:**
1. **The engine charged NO costs whatsoever.** Fatal for this question specifically: a
   shorter window exits more often, so an uncosted sweep flatters short N. Added
   `cost_points`, charged once per closed trade (default 0.0 → prior runs unchanged).
2. **`stop_atr_multiplier` was silently overridden by the regime value**, which live never
   applies. Added an explicit `force_profile_stop` flag rather than relying on memory.
3. `macd_exit_bars` did not exist — the window was hard-coded `range(1, 4)`.

**⚠️ Spread measurement — the error that nearly produced a false verdict.** Spot snapshots
taken at ~14:00 BST are worthless for markets whose session is elsewhere. Hong Kong's
ATR/Spread runs 5–9x inside its 02:00–04:00 BST window and collapses to **0.1–0.6x**
outside it; the midday snapshot gave **30pt against a true trading-hours 7.11pt — a 4.2x
over-charge** that made HK look uneconomic (PF 0.21–0.36) and would have been reported as
a finding. Japan was under-charged (7.0 vs 9.63). Correct method, now in the script:
median(archive ATR in hour h) / median(logged ATR-Spread ratio in hour h), over the
market's OWN `trading_start..trading_end` (converted UTC→BST to match archive stamps).
Verified spreads: S&P **0.61** · NASDAQ **2.28** · Japan **9.63** · HK **7.11**.

**PF at each market's real spread:**

| Market | N=2 | N=3 LIVE | N=4 | N=5 | OFF |
|---|---|---|---|---|---|
| S&P 500 | 0.29 | **0.18** | 0.25 | 0.54 | **0.96** |
| NASDAQ 100 | 0.90 | **0.75** | 0.67 | **0.91** | 0.84 |
| Japan 225 | 1.01 | **1.11** | **1.38** | 1.27 | 1.14 |
| Hong Kong | 0.66 | **0.72** | 0.77 | **0.85** | 0.64 |

**Finding 1 — N=3 is never the best arm, in any market, at any cost level (HIGH,
in-sample).** N=5 beats N=3 in **12/12** cells (4 markets × frictionless/real/2x). Not a
per-market cherry-pick, and it independently reproduces the 2026-06-25 Crude result that
macd5 > macd3 at every cost level — five markets, two unrelated studies, same direction.

**Finding 2 — the MACD exit IS the exit, not a safety net (HIGH, directly measured).**
Share of trades terminated by MACD at N=3: **S&P 96.9% · NASDAQ 95.1% · Japan 76.3% ·
HK 65.4%.** On S&P, 31 of 32 trades exit on MACD, one hits the stop, and **none ever reach
the 2R target** — `reward_risk=2.0` is unreachable there. This, not the N value, is the
structural story.

**Finding 3 — the mechanism is TAIL-CLIPPING (MEDIUM-HIGH).** Going N=3→N=5 trades more
stop-outs for more take-profits: Japan TP 8→10 (+3.50%→+5.17%) with stops 10→15; HK TP 5→7
with stops 13→16; NASDAQ MACD-exit P&L −0.91%→+1.29%. So MACD-3 is **the same class of
intervention as breakout profit-protection, the ADX-ceiling, the leg-filter and
swing-proximity — all REFUTED for clipping the tail the edge lives on.** That this lands in
an already-established pattern raises confidence in the direction.

**Finding 4 — exit tuning does not rescue a bad market (HIGH).** Only **Japan 225** is
profitable at real cost (1.38 at N=4). Best arms elsewhere: S&P 0.96, NASDAQ 0.91, HK 0.85
— all sub-1.0. N=3→N=5 on S&P moves 0.18→0.54, i.e. between two LOSING configs. Hypothesis
H3 from the earlier note is SUPPORTED: the binding constraint is market quality and cost.

**⚠️ Open discrepancy (LOW confidence on cause).** S&P backtests at PF 0.18 but lives at
roughly breakeven (−£2.52/12t post-gate). Candidates: `long_only=True` over a falling
80-day window, and the unmodelled global S&P-HTF direction gate (`main.py:1685`). Until
understood, **S&P's numbers here are the least trustworthy in the table.**

**Deliberate omissions** (all entry-side, identical across arms, so they do not bias the
N-comparison — but they do make ABSOLUTE PFs unreliable): the global direction gate,
NASDAQ's armed-pullback entry, calendar/hours/cluster filters, regime min_confidence floor.

**Conclusion.** Most-supported: **N=3 is too twitchy on all four markets, and longer is
uniformly better in-sample — but changing it is not warranted on this evidence**, because
the only market where the change is between two PROFITABLE configs is Japan 225. Ruled out:
"sweep the 12/26/9 periods" (still unreachable from config, and pure data-snooping);
"turn the MACD exit OFF globally" (best on S&P, second-worst on HK — no portable answer).

**Next.** (1) Walk-forward N=3 vs N=5 on **Japan 225 only** — the single actionable case.
(2) Resolve the S&P backtest-vs-live gap before trusting any S&P conclusion. (3) Do NOT
change live N on one 80-day in-sample read: per-EPIC WF went 21/21 in-sample → 12/20 OOS.

> **SUPERSEDED same day — the walk-forward was run on all four markets and N=5 SURVIVED.
> See 2026-08-31(e). Recommendation (3) above is withdrawn.**

---

## 2026-08-31 (c) — Index breakout on IG-NATIVE data: TESTED, and NEGATIVE

**Question.** `src/breakout.py` carries eight index breakout configs marked *"Indices —
UNTESTED as breakout. Yahoo cash proxies can't test them… the shadow observer on the IG
archive IS the test."* The cost-vs-edge study likewise **STRUCK** the seven index rows
rather than refuting them (Yahoo sees 43–89% of the bars in the bot's trading window; 42.6%
of IG-native breakout entries fire in hours Yahoo cannot see, and those are *worse*). The
archive now holds ~1,370 1h bars per index — the data that strike called for.

**Method.** `scripts/backtest_index_breakout_ignative.py`, faithful to the live path:
N=55 entry channel on the prior CLOSED bars, 2.0×ATR stop floored at `min_stop_distance`,
**no take-profit**, Donchian M=27 trail as the only exit, `117a4e8` gap-adjusted fills on
entry/stop/trail with stop taking precedence in-bar. **HTF uses each market's OWN
`htf_resolution`** (7 indices HOUR, Russell DAY) and is **refreshed once daily at 21:30 UTC
from 30 closed bars and held**, mirroring the live scheduler — recomputing per bar would be
a look-ahead the bot never enjoys.

**Result — at the live cost convention (0.286×ATR = 0.143R at a 2×ATR stop):**

| Market | n | W/L | totR | R/trade | PF |
|---|---|---|---|---|---|
| NASDAQ 100 | 22 | 6/16 | −5.39 | −0.245 | 0.68 |
| S&P 500 | 21 | 5/16 | −9.54 | −0.454 | 0.42 |
| Hong Kong | 23 | 6/17 | −11.96 | −0.520 | 0.38 |
| Wall Street | 23 | 5/18 | −12.34 | −0.537 | 0.37 |
| FTSE 100 | 23 | 6/17 | −12.49 | −0.543 | 0.33 |
| Japan 225 | 21 | 3/18 | −12.62 | −0.601 | 0.34 |
| AI Index | 10 | 1/9 | −9.93 | −0.993 | 0.01 |
| **POOLED** | **146** | **34/112** | **−72.85** | **−0.499** | **0.40** |

**Finding 1 — every index is negative, and the best is PF 0.68 (HIGH).** Nothing is close
to 1.0.

**Finding 2 — this is NOT a cost problem (HIGH).** Pooled **frictionless** PF is **0.51**
(−0.356R/trade). The GROSS signal is negative, which distinguishes indices sharply from the
forex/Gold book, where the corpus found a real gross edge roughly equal to costs. No cost
reduction rescues a negative gross edge.

**Finding 3 — independently corroborated by the LIVE shadow observer (HIGH).** Over the six
well-powered indices, the forward-running observer records **−0.284R/trade (n=37)** against
the archive backtest's **−0.341R/trade (n=133)**. Two independent measurements — one live,
one replayed — land in the same place, so the verdict is not a backtest artefact. Per-market
sign agreement is 4/6, with the disagreements confined to the smallest samples (NASDAQ n=4,
Japan n=5 live).

**Finding 4 — not one index is positive in BOTH halves (HIGH).** Split-half at live cost:
S&P, NASDAQ and Wall Street flip sign (strongly negative H1 → mildly positive H2); FTSE,
AI, Japan and Hong Kong are negative in both. Zero markets are stable-positive.

**⚠️ Finding 5 — Russell 2000 and DXY are NOT tested; do not read their rows.** Both
archives begin **2026-07-24** (641/646 1h bars) and both use a **DAY** HTF, which needs 21
daily bars of EMA warm-up before it can emit any signal — leaving ~2 tradeable weeks. They
produce n=2 and n=1 respectively. Those rows are an artefact of archive depth, not evidence.
Re-run once each has ~90 days.

**Caveat.** AI Index (n=10) has only 530 1h bars over three months because it runs limited
hours and sits `EDITS_ONLY` much of the day; a Donchian channel across large session gaps is
poorly behaved, so its PF 0.01 should be read as "unsuitable instrument", not "measured edge".

**Conclusion.** The eight-index breakout question is **CLOSED: negative on the instrument's
own data.** No index should be promoted to live breakout, and the "UNTESTED" note in
`src/breakout.py` is now out of date. The breakout book stays **Gold (+ GBP/USD)**, which
remains the corpus's standing recommendation. Answering the motivating question directly:
there are **no new breakout candidates** among the indices.

**Next.** (1) Re-test Russell + DXY at ~90 days of archive (≈2026-10). (2) Nothing else here
is actionable; effort is better spent on the entry fill gap (~0.143R, ≈10× the spread on
every market measured) than on hunting new markets.

---

## 2026-08-31 (d) — Per-market ENTRY FILL GAP, measured

**Question.** The flat cost convention charges 0.286×ATR = **0.143R**/trade. F6 already
decomposed execution cost into three parts and put the *pooled* entry gap at **0.079×ATR
(0.0397R, SE 0.0120, 90% CI [0.020, 0.059]R, n=1,034)** — but per market it was never
broken out, and F5 showed the flat charge reorders the book per-market by ±0.207 PF. This
measures the entry component per market.

**Definition.** idealised backtest fill = AT the channel level; actual live fill = close of
the CLOSED breaking bar (market order) + half spread.
`gap = (close − level) + spread/2` for BUY, mirrored for SELL; expressed in R against
`max(2×ATR, min_stop_distance)`.

**Method.** Two independent measurements. **A** = archive replay of every bar where the
live entry rule fires (N=55, HTF-filtered on each market's own resolution, HTF refreshed
daily and held), n=8–145/market, ~800 total. **B** = the 157 real `Breakout-tick[log]`
rows, which record the true `level`, paired with the archive close of the bar containing
the tick. Script: `scripts/measure_fill_gap.py`.

**⚠️ Trap found and fixed mid-measurement.** The tick rows carry a `bar=` field, and using
it inverts the result. `bar=` is `ArmedChannel.bar_time`, the bar the channel was ARMED on
— `arm_channel` snapshots for entry on the NEXT bar, so that bar sits INSIDE the channel by
construction. Pairing against it produced a pooled gap of **−0.267R** (i.e. "live fills a
quarter-R better than the backtest"), which is nonsense. Using the tick's own timestamp
gives **+0.030R**. Sign-flipped, decision-grade error; the only reason it was caught is
that A and B disagreed in sign and both were checked.

**Result — per market (A, median R; positive = adverse):**

| DXY | GBP/USD | AI | Japan | S&P | FTSE | Wall St | Russell | NASDAQ | HK | Gold | Crude | EUR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **+0.125** | +0.069 | +0.042 | +0.036 | +0.004 | +0.002 | +0.001 | −0.016 | −0.012 | −0.020 | −0.022 | −0.023 | −0.033 |

Pooled: median **+0.013R**, mean **≈+0.021R** (A) and median **+0.030R** (B, n=157).

**Finding 1 — CORROBORATES F6; the flat charge over-states the entry gap by ~4–7× (HIGH).**
A's pooled mean (+0.021R) sits at the lower edge of F6's 90% CI [0.020, 0.059]R, and B's
+0.030R sits inside it. Three independent estimates now agree the entry gap is ~0.02–0.04R,
**not the 0.143R the convention charges.** The 0.286 figure came from an n=21 live sample
with CI [0.0, 0.58]×ATR.

**Finding 2 — the gap is ≈0 for most markets; DXY is the lone outlier (HIGH).** Nine of
thirteen markets are within ±0.04R of zero and five are *favourable*. Only **DXY (+0.125R
median, +0.204R mean)** is material — independently consistent with F25's "the genuinely
under-charged market is DXY at 2.60× the flat charge".

**Finding 3 — this MECHANICALLY explains why tick-entry was refuted (HIGH).** Pooled
tick-fill gap **+0.025R** vs close-fill gap **+0.030R** — a 0.005R difference, matching the
tick experiment's measured paired saving of −0.020R (n=39). The reason: `analyze_breakout`
fires on the bar's **HIGH/LOW**, so the bot enters even when price poked through and closed
back *inside* the channel — and in that case the close fill is BETTER than the level. Tick
entry forfeits exactly those favourable retraces. The two timings are near-equivalent by
construction, so **there is no entry-timing money to win.**

**⚠️ Finding 4 — B's per-market cells must NOT be used to rank markets (HIGH).** n=2–38, and
its ordering contradicts A (HK worst in B at +0.281 but favourable in A; DXY worst in A but
favourable in B). Only B's *pooled* figure is usable. The per-market answer rests on A.

**Conclusion.** The per-market entry fill gap is **~0.02R pooled and ≈0 for all but DXY**.
Combined with Finding 3, the entry-timing lever is **exhausted** — the charge was ~5× too
big and the timing choice is worth ~0.005R. This retracts my own earlier suggestion that
effort belongs on the fill gap; it does not.

**Where the per-market cost differences actually live** (from F6, unchanged by this work):
**spread**, which ranges **51×** as a fraction of risk (NASDAQ 0.0035R → DXY 0.1789R), and
— per the cost package's own table — **DFB overnight financing, charged by no backtest in
this repo**, at 2.7–12.7% of 1R per calendar day, i.e. **20–60% of 1R over a typical 5-day
breakout hold** against 14.3% for the entire one-off entry slip. That is the largest
unmodelled cost on the book and it biases every long-hold result optimistically.

**Next.** Model DFB overnight financing in the breakout engine. It is arithmetically the
dominant unmodelled term for a strategy whose median hold is measured in days, and unlike
the entry gap it has never been charged at all.

---

## 2026-08-31 (e) — N=3 vs N=5 walk-forward: the objection does not survive

**Why this was run.** The 2026-08-31(b) conclusion was "do not change N on one in-sample
read". Challenged on it, two of the three stated reasons did not hold up:
(i) *"improving a losing config is pointless"* — wrong; it is less money lost, and the fact
those markets lose argues for demoting THEM, not for keeping a worse exit;
(ii) *"the best arm differs per market"* — irrelevant to N=3 vs N=5, since N=5 wins
everywhere regardless of which arm is best.
The headline was also overstated: **"12/12 cells" counted three cost levels that re-charge
the SAME trades**, so they are not independent. Four markets over one shared regime, with
S&P/NASDAQ and Japan/HK correlated, is ~2–3 effective observations, not 12. Only the
out-of-sample objection was load-bearing, and it is testable.

**Method.** Disjoint time slices of the 5m archive (a `Sliced` subclass restricting the
frame, so folds share no bars), each market at its own real spread, N=3 vs N=5:
split-half, then rolling thirds.

**Result.**

| Market | H1 | H2 | folds |
|---|---|---|---|
| S&P 500 | 0.26 → **0.91** | 0.11 → **0.26** | **3/3** |
| NASDAQ 100 | 1.43 → **1.73** | 0.34 → **0.42** | 2/3 |
| Japan 225 | 1.18 → **1.37** | 1.05 → **1.24** | 2/3 |
| Hong Kong | 0.70 → **0.91** | 0.63 → **0.65** | 3/3 |

**N=5 beats N=3 in 8/8 disjoint halves and 10/12 disjoint time-folds** (binomial p≈0.019 on
the folds under a naive independence null — which overstates the case, since the four
markets share a period). The two losses are small-margin: NASDAQ fold2 (0.83 vs 0.72) and
Japan fold1 (0.95 vs 0.91). This corroborates the independent 2026-06-25 Crude result
(macd5 > macd3 at every cost level) on four more markets.

**Finding — the out-of-sample objection is SPENT (MEDIUM-HIGH).** N=5 held on time-disjoint
folds, so this is no longer a single in-sample read. MEDIUM rather than HIGH only because
all folds sit inside one 80-day window and therefore share a regime; a genuinely different
regime is untested.

**⚠️ What this does NOT establish.** N=5 rescues nothing. **Japan 225 is the only market
profitable in BOTH halves — and it is profitable at N=3 too** (1.18/1.05), so N=5 is a
refinement, not a fix. S&P stays deeply unprofitable in every fold; Hong Kong stays below
1.0 in both halves; NASDAQ flips profitability by period at BOTH settings, so its edge is
regime, not exit. **The question of whether to trade S&P/NASDAQ/HK at all is untouched by
this and remains the bigger lever.**

**Risk note.** `macd_exit_bars` touches no entry, stop or sizing logic, so **max risk per
trade is unchanged**. It reshapes the distribution — more full-stop losses, more
take-profits (Japan stops 10→15 and TPs 8→10; HK stops 13→16, TPs 5→7) — the same
trade-off accepted for the breakout trail in `0057aa9` ("bigger avg losses AND bigger avg
wins; max risk/trade unchanged").

**Conclusion.** The change is now **justified on the evidence**. Live N is hard-coded at
`strategy.py:761` (`range(1, 4)`), so changing it is a signal-path edit and needs the
pre-flight; it is not a config flip. Expected effect at full-sample real cost:
S&P 0.18→0.54 · NASDAQ 0.75→0.91 · Japan 1.11→1.27 · HK 0.72→0.85.

---

## 2026-09-01 — The S&P "discrepancy" dissolves, and the engine was trading hours the bot cannot

**Question.** S&P backtested at PF 0.18 but lived at ~breakeven. Resolve before tuning
anything on S&P.

### Finding 1 — there was never a discrepancy (HIGH). My earlier claim was wrong.

|  | n | meanR | sdR | PF |
|---|---|---|---|---|
| Backtest (N=5, hours-gated) | 24 | −0.069 | 0.36 | 0.54 |
| Live (same archive window) | 27 | −0.017 | 0.86 | 1.03 |

Difference **+0.052R, SE 0.181, t = +0.29**, 95% CI [−0.303, +0.407]. **Not significant.**

I asserted "the discrepancy is real, not a small-sample artefact" on the strength of
PF 1.03 vs 0.18. **That was a methodological error of exactly the kind this file keeps
warning about**: PF is a ratio and wildly unstable at n≈25, and I compared point estimates
without error bars. The underlying means differ by 0.05R. **Lesson: never compare PFs at
n<50 without an SE; compare mean R.**

One real modelling difference does survive: **live sdR 0.86 vs backtest 0.36.** The means
agree, the *shape* does not — the backtest's outcomes are far less dispersed, consistent
with MACD terminating 95%+ of trades at small uniform amounts while live sees bigger tails.
Unexplained; worth a look before trusting any tail-sensitive statistic from the engine.

### Finding 2 — `src/backtest.py` had NO trading-hours gate (HIGH). Real bug, now fixed.

Live refuses entries outside `trading_start..trading_end` (`main.py:1780` momentum, `:933`
breakout). The engine had no equivalent, so **every backtest in this repo was free to enter
in hours the bot never trades** — for an index, the thin gappy overnight session. Fixed via
a new `entry_hours` param (frame-local, so the caller does the tz conversion; entries only,
since live manages open positions round the clock).

**It is large and market-specific — it can flip a verdict outright:**

| | S&P | NASDAQ | Japan | HK |
|---|---|---|---|---|
| ungated PF | 0.54 | 0.91 | 1.27 | 0.85 |
| **hours-gated PF** | **0.54** | **1.52** | **0.98** | **0.84** |
| n | 30→24 | 61→39 | **76→28** | 52→25 |

**Japan was taking two-thirds of its trades outside its own 00–08 UTC window.**

### Finding 3 — two earlier claims are RETRACTED.

- ~~"Japan 225 is the only market profitable at real cost"~~ — **false.** Hours-gated Japan
  is 0.98. **NASDAQ is the best market** (1.52 at N=5, 1.66 at N=2) and the only one clearly
  above 1.0.
- ~~"N=5 beats N=3 in 12/12 cells"~~ — hours-gated it is **3 of 4 markets**, and
  **Hong Kong genuinely reverses** (N=3 1.01 vs N=5 0.84).

### Finding 4 — index breakout verdict UNCHANGED and slightly stronger (HIGH).

Hours-gated pooled **−0.542R/trade, PF 0.35** (was −0.499 / 0.40); frictionless 0.45 (was
0.51). Every index still negative, none near 1.0. Expected: the live shadow observer that
corroborated it already runs under the live hours gate. **The 2026-08-31(c) conclusion
stands.**

### Finding 5 — the N=3 vs N=5 walk-forward WEAKENS under the gate (MEDIUM).

| | halves | p | folds | p |
|---|---|---|---|---|
| pre-gate | 8/8 | 0.004 | 10/12 | 0.019 |
| **hours-gated** | **7/8** | **0.035** | **7/12** | **0.387** |

The fold result is now **indistinguishable from chance** (7/11 excluding the degenerate HK
fold where both arms had zero winners: p=0.274). A material part of the 8/8 / 10/12 that
justified deploying N=5 was powered by overnight trades the bot never takes.

**Decision (user's, 2026-09-01): KEEP N=5.** Rationale recorded so it can be revisited
honestly: S&P is the strongest and most consistent case (3/3 folds, both halves,
0.19→0.54); 7/8 halves overall; 3/4 markets full-sample; independent Crude corroboration
which the hours gate does not touch; a mechanism with four prior refutations behind it; and
**max risk/trade is unchanged either way**, so the downside is bounded. Against: folds at
chance, HK a genuine reversal, NASDAQ incoherent between halves (2/2) and folds (1/3).
**Deliberately NOT made per-market** — exempting HK would rest on 25 trades and one half,
the exact per-market pick that went 21/21 in-sample → 12/20 OOS.

**Next.** (1) Every absolute PF quoted from this repo before 2026-09-01 is suspect for any
market whose trading window is narrower than 24h — re-run rather than cite. (2) Explain the
live-vs-backtest dispersion gap (sdR 0.86 vs 0.36). (3) The S&P tuning ideas are unblocked,
but note S&P's own numbers barely moved under the gate.

---

## 2026-09-01 — Direction restrictions replayed on IG-native data: S&P long-only is COSTING money, AI Index long-only is CONFIRMED

**Question.** v3 agenda item 18: is `MarketConfig.allowed_direction` still earning its
place? Three markets carry it (S&P 500, FTSE 100, AI Index). `rejected_signals` holds
160 `Direction-restricted (BUY-only)` rows — signals that passed EVERY strategy gate and
were discarded solely for their side. Never resolved to outcomes until now.

**Hypotheses.** (H1) The restrictions are all still right — shorts lose everywhere.
(H2) They are stale — the June evidence was thin/Yahoo-based and shorts now pay.
(H3) It is market-specific — right on some, wrong on others.

**Method.** New harness `scripts/resolve_direction_restricted.py`. Rebuilds each blocked
signal from the IG candle archive (rows carry adx/rsi but no entry/stop/limit), then
walks it forward on the SAME exit ladder as `main._resolve_benched` (barriers stop-first
on a tie, RSI extreme, MACD-N, ADX-ranging) so numbers are comparable to
`benched_outcomes`. Costs SWEPT (0 / 0.02 / 0.05 / 0.10R) rather than assumed. MACD-3
(the window in force across the whole sample; `9e2dd0c` moved it to 5 on 2026-09-01,
after every row).

Models the three gates the direction check pre-empts: **trading hours**, **pullback-entry
arm/expiry**, and **one-position-at-a-time**. This matters enormously — naive replay of
the FTSE rows gives n=49 / +6.82R, the gated replay gives **n=11 / +0.21R**. Most blocked
signals were never going to become trades.

⚠️ **A look-ahead bug was found and fixed mid-analysis, and it changed the verdict.**
Joining on `bar.date <= signal.timestamp` selects the bar that OPENED at the signal time,
not the one that CLOSED there. FTSE read +2.00R before the fix and +0.21R after. The join
is now VERIFIED every run, not assumed: at the correct offset the archive reproduces
live's logged RSI to **0.000** (median and p90) and ADX to 0.093, versus 5.388 RSI at the
naive offset. Same class as [[project-htf-series-lookahead-2026-08]] — suspect the
timestamp join first.

**Evidence** (faithful gating, cost 0.05R, MACD-3):

| market | rows | trades | W/L | totR | PF | H1 | H2 | window drift |
|---|---|---|---|---|---|---|---|---|
| **S&P 500** | 80 | **35** | 20W/15L | **+5.74** | **1.62** | +2.09 (1.40) | +4.04 (2.00) | **+1.69% UP** |
| FTSE 100 | 49 | 11 | 4W/7L | −0.34 | 0.85 | +0.22 | −0.72 | +3.80% UP |
| AI Index | 21 | 11 | 5W/6L | −1.40 | 0.67 | +0.83 | −2.24 | −7.48% DOWN |

S&P is positive across the ENTIRE cost band (+7.49R at zero, **+3.99R even at 0.10R**)
and **positive in both disjoint halves** — the only one of the three that is sign-consistent.

**The obvious confound is inverted, not present.** "Shorts won because it was a downtrend"
fails on the data: S&P's shorts made +5.74R while the index ROSE 1.69%, and AI Index's
shorts LOST 1.40R while it FELL 7.48%. The market that fell is the one where shorts lost.
That is the opposite of a regime artifact and materially strengthens the S&P read.

**Confidence.**
- **AI Index long-only correct — HIGH.** Shorts lost through a 7.5% decline; sign-flips
  across halves. Restriction confirmed. Do not revisit.
- **FTSE long-only harmless — MEDIUM.** ≈0R, sign-flips (+0.22 / −0.72) = noise, matching
  the config's own "Yahoo says shorts are +EV (PF 1.71) but doesn't survive IG spread".
  Note its stated revisit trigger — "revisit if FTSE enters a sustained downtrend" — was
  **never met**; FTSE rose 3.8%. Leave alone.
- **S&P long-only is costing money — MEDIUM, not yet HIGH.** Robust in sign, cost band and
  both halves, and earned against the index direction. Held back from HIGH by: n=35 on one
  2.5-month window; break-even stop and ATR trail NOT modelled (BE at 0.7R would convert
  some winners toward 0R, so +5.74R is likely optimistic); and it CONTRADICTS the
  2026-07-01 sweep (Yahoo 1h/725d: BUY PF 12.3 vs SELL 0.35). That contradiction is
  expected rather than disqualifying — `^GSPC` is a Yahoo CASH index with no out-of-hours
  bars, and [[project-indices-direction-sweep-2026-07]] itself prescribes the IG archive
  as the definitive source. This IS that test. But one IG window beating one Yahoo window
  is not yet a promotion case.

**Not modelled** (shared with the live benched resolver, so comparable): BE stop, ATR
trail, price-relative stop ceiling, correlation-cluster filter, re-entry cooldown,
screener activity, risk-manager position cap.

**Next.** (1) Re-run S&P with BE/trail modelled — that is the single largest unmodelled
term and the one most likely to shrink +5.74R. (2) Let the S&P row count keep growing; it
accrues for free and n=35 is the binding constraint. (3) Do NOT lift S&P's restriction on
this alone — `allowed_direction` is an ENTRY GATE ⇒ full pre-flight, and the pre-committed
go-live discipline wants ≥30 IG-native trades on the exact pair plus no trustworthy-
backtest veto; the Yahoo sweep is currently that veto and must be reconciled, not ignored.
(4) FTSE and AI Index: no action.

---

## 2026-09-01 (b) — BE/trail modelled: the S&P short edge SURVIVES but is 40% of the headline

**Supersedes the headline of 2026-09-01 above.** That entry flagged break-even stop and
ATR trail as the largest unmodelled term and guessed "+5.74R is likely optimistic". The
guess was right and the size is now measured: **the edge is real, sign-consistent, and
roughly 40% of what it first looked.**

**Method.** `scripts/resolve_direction_restricted.py --be-trail` now models live's BE and
ATR trail (`main.py:778-890`) exactly: BE fires when profit >= `breakeven_trigger_pct`
(0.7) × the ORIGINAL stop distance, moving the stop to entry + `breakeven_lock_pct` (0.0
⇒ exact entry); only after BE does the ATR trail ratchet at `atr_trail_mult` (1.5) × the
bar's ATR, one-way, with live's 20% minimum-move throttle.

Two conservatisms, both stated in the harness docstring: live runs per TICK, this runs per
BAR, so (a) the stop is tested against the level as it stood at the START of the bar,
meaning BE cannot rescue a loss in the same bar it triggers — the case where BE helps most
— and (b) the trail ratchets at most once per bar. **Both understate BE/trail, so the
measured drag is an upper bound on the true drag.**

Mechanism validated, not assumed: the 8 `be-trail` exits resolve to `[0.0 ×6, +0.332,
+0.455]` — six flat at entry exactly as `lock_pct=0` requires, two positive where the
trail ratcheted into profit — and all-trade R stays bounded −1.00..+2.00. The no-BE path
reproduces the prior run bit-for-bit (+5.74R, 20W/15L), so the flag is genuinely additive.

**S&P 500, cost 0.05R, the full ladder:**

| config | n | W/L | totR | PF |
|---|---|---|---|---|
| MACD-3, no BE — *the first headline* | 35 | 20W/15L | +5.74 | 1.62 |
| MACD-3, +BE/trail | 35 | 16W/19L | +2.93 | 1.36 |
| MACD-5, no BE | 34 | 14W/20L | +3.34 | 1.28 |
| **MACD-5, +BE/trail — THE CONFIG LIVE RUNS TODAY** | **34** | **12W/22L** | **+2.24** | **1.22** |

Split-half on that live config: **H1 +1.25 (PF 1.24), H2 +0.93 (PF 1.19)** — both positive
and near-identical, MORE consistent than the MACD-3+BE version (1.70 vs 1.14). So the
robustness improved even as the magnitude fell.

At S&P's real trading-hours cost (~0.03R: 0.021 for a 2×ATR breakout stop, scaled to the
1.5×ATR momentum stop) the live-config figure is ≈**+2.9R over 34, PF ≈1.28**.

**Other two markets, for consistency:** FTSE is UNCHANGED by BE/trail (−0.34R, identical
W/L) — BE never triggered, because its shorts die on fast MACD exits before reaching 0.7R.
AI Index improves −1.40R → −0.69R (BE rescues some losers) but stays clearly negative:
**BE could not save shorts even in a 7.5% decline**, which strengthens that long-only call.

**Confidence: S&P long-only costs something, but NOT enough to act on — downgraded from
"costing money" to "marginal".** What changed: the headline more than halved; win rate
falls to 35.3%; and at 0.10R cost PF is 1.05, i.e. the edge is cost-fragile and dies inside
the plausible spread band. What held up: positive at every cost level tested and in both
disjoint halves, still earned while the index ROSE.

⚠️ **n=34 does NOT satisfy the go-live gate.** `GO_LIVE_CRITERIA.md` §requires ≥30 IG-NATIVE
TRADES on the exact strategy-market pair. These are 34 *counterfactual resolutions* of
signals that were never executed — not trades. They cannot qualify anything, and reading
"n=34 ≥ 30" as clearing that gate would be exactly the gate-weakening §7 forbids.

**Next.** (1) No config change. The case for lifting S&P's restriction is weaker after
faithful modelling, not stronger. (2) Let the row count grow — it accrues free and n is
still the binding constraint. (3) The Yahoo sweep (BUY PF 12.3 vs SELL 0.35) remains
unreconciled and is a standing veto; at PF 1.22 the IG read no longer has the weight to
overturn it. (4) FTSE, AI Index: closed, no action.

---

## 2026-09-01 (c) — PFO cycle windows, Phase 1: Gold supports the idea, S&P CONTRADICTS it

**Question.** A paid Market Timing Report publishes monthly "PFO timing point" dates —
crosses (candidate daily trend-change days) and red bands (strong weekly cycles), with a
stated ±1 day tolerance. Hypothesis from the reader: run breakout inside those windows and
momentum outside. Phase 1 measures it; it changes NOTHING about trading.

**Method.** June–September sheets transcribed to `cycles/*.json` (committed, not in the
gitignored `data/`, because they are source evidence). `src/cycles.py` is a pure
(epic, date) → `CycleState` lookup — no runtime logging and no journal schema change were
needed, because cycle state is *derivable*, so any historical trade can be tagged
retroactively. `scripts/analyze_cycle_windows.py` splits existing realised trades and
existing breakout counterfactuals by that state. "US Equities" = **S&P 500 only**
(confirmed by the report's reader). 13 unit tests on the lookup.

**⚠️ Base rate first.** With ±1 tolerance one cross marks three days, so **50–59% of all
covered days are already "in-window"**. And trades split 46/38 in/out = 55%, matching the
day base rate exactly — **there is no concentration of trades in windows**. Everything
below is a difference in P&L *per trade*, not in trade frequency.

**Evidence — pooled realised P&L, tolerance swept:**

| tolerance | IN n | IN avg | OUT n | OUT avg | in-window share |
|---|---|---|---|---|---|
| **±0d** | 34 | **+7.39** | 50 | −3.51 | 34% |
| ±1d (as stated) | 46 | +3.66 | 38 | −2.43 | 56% |
| ±2d | 66 | +0.18 | 18 | **+3.54** | 75% |

The effect **decays monotonically as tolerance widens and inverts at ±2**. That ordering is
what a real, date-specific effect should look like — precision helps, noise days dilute.
(±2's inversion is weak on its own: OUT n=18.)

**Per-EPIC gap (avg IN − avg OUT), ±1d — this is the finding:**

| market | IN n / avg | OUT n / avg | gap |
|---|---|---|---|
| **Gold** | 21 / **+9.56** | 17 / −4.84 | **+14.40** |
| EUR/USD | 2 / +13.44 | 4 / −1.92 | +15.36 *(n=2, noise)* |
| Crude Oil | 2 / −5.02 | 3 / −17.52 | +12.50 *(n=2, noise)* |
| **S&P 500** | 16 / −2.81 | 14 / **+3.57** | **−6.38** |

**Gold is the only market with a usable sample and it supports the hypothesis. S&P — the
one instrument the reader specifically confirmed — CONTRADICTS it**, doing *worse* in its
own cycle windows on n=16/14. That is the opposite of the proposed "US Equities → breakout
in-window" rule, and it is not a small margin.

**⚠️ Tail check — the in-window POSITIVE is one trade.** Dropping the single largest
absolute trade (Gold 2026-08-19, **+£160.56**, on a "strong" day) collapses in-window
average from +3.66 to **+0.17** — i.e. break-even. The *gap* survives (+2.61 to +6.43 as
more tails are dropped) but only because out-of-window is broadly bad, not because
in-window is good. This is precisely the known Gold tail problem ([[MEMORY]]: 84% of two
years' Gold profit is three trades).

Breakout counterfactuals pooled: IN +0.13R (n=18) vs OUT −5.41R (n=8) — breakout is *less
bad* in-window, not good. n far too small.

**Confidence.**
- **Gold cycle effect — LOW/MEDIUM.** Best sample on the book, right tolerance ordering,
  and it corroborates the reader's own "1 July Gold worked well". But one trade carries the
  positive side and n=21/17 over three months cannot separate that from luck.
- **S&P cycle effect — LOW, and NEGATIVE.** Points the wrong way for the proposed rule.
  Enough to say "do not implement the S&P half of this", not enough to say the reverse.
- **The whole read is IN-SAMPLE.** I hold all four sheets and looked at three. Nothing here
  is out-of-sample and it must not be treated as validation.

**Next — September is a genuine forward test and it is already running.** The 2026-09 sheet
is transcribed and the month is barely started, so a criterion pre-committed NOW is a real
OOS test rather than a fit. Proposed and pre-committed before looking:
*Gold in-window avg > out-of-window avg over September, with n≥8 per bucket, and the result
surviving removal of the single largest trade.* If that fails, the Gold effect is not real.
No config change on anything in the meantime.

---

## 2026-09-01 (d) — Does a cross INSIDE a red week beat a cross outside one? NO.

**Question.** The report's own headline claim: "look for an important trend change when a
daily PFO date aligns with a weekly cycle." Tested directly — `strong` (cross ∧ red band)
vs `cross-only` (cross, no band), on realised P&L and on breakout counterfactuals.

**Answer: no. On this data the aligned dates are the same or WORSE.** Four independent cuts
agree, and the single cut that appears to support the claim is one trade.

| cut | strong | cross-only | verdict |
|---|---|---|---|
| ±0d (exact dates) | **−3.59** (n=3) | **+7.43** (n=10) | strong WORSE |
| ±1d headline | +10.47 (n=9) | −0.39 (n=22) | strong better ← *one trade* |
| ±1d, biggest trade removed | **−8.30** (n=8) | −0.39 (n=22) | strong WORSE |
| breakout counterfactuals (R) | **−0.78R** (n=4, **0W/4L**) | +0.86R (n=7, 4W/3L) | strong WORSE |

**The supporting cut is a single trade, and it isn't even on a cross date.** The `strong`
bucket at ±1d is `[160.56, 12.3, 3.12, 2.45, −11.48, −11.6, −14.2, −22.6, −24.36]` — sum
+94.19, but **−66.37 across the other eight**. Remove that one trade and strong's average
goes +10.47 → −8.30 and the gap **inverts** from +10.86 to −7.91.

**And that trade migrates between buckets with tolerance, which is the cleanest possible
demonstration that the structure is noise.** Gold 2026-08-19 (+£160.56): Gold's August
crosses are 5, 11, 12, 13, 20, 21, 22, 29 and its red band is 18–22. **The 19th is in the
band but is NOT a cross.** At ±0 the trade is `week`; at ±1 the 20 Aug cross reaches back
and reclassifies it `strong`. So the ±0 "week-only = +187.70" and the ±1 "strong = +94.19"
are the *same trade* wearing two labels, and every bucket total reshuffles around it.

**Per-EPIC (±1d), strong vs cross-only** — only Gold favours alignment, and that is the
bucket holding the tail trade:

| market | strong | cross-only |
|---|---|---|
| Gold | +41.57 (n=3) | +4.52 (n=8) |
| S&P 500 | −2.59 (n=4) | −3.25 (n=9) *(identical)* |
| EUR/USD | +2.45 (n=1) | +24.43 (n=1) *(strong worse)* |
| DXY | −22.60 (n=1) | −14.96 (n=2) *(strong worse)* |

The breakout counterfactuals are the most striking cut because they are independent of the
realised book and unaffected by that one trade: **every single `strong` breakout episode
lost (0W/4L)**, while cross-only went 4W/3L.

**Confidence: MEDIUM that alignment confers NO extra edge.** Four cuts agree and the lone
dissenting cut is explained. Held below HIGH purely on sample: strong is n=3 at ±0 and n=9
at ±1. This is "no evidence for the claim", not "proof against it".

**What this does NOT overturn.** The broader in-window vs out-of-window split (2026-09-01
(c)) is unaffected — `none` remains the worst bucket at both tolerances (−3.51 and −2.43).
The finding is narrower: *being in a window* may matter, but *cross-plus-band* does not
beat *cross alone*, so there is no case for weighting aligned dates more heavily.

**Next.** Do not build any "strong dates only" filter — it would be fitted to one Gold
trade. The September OOS test already pre-committed in (c) stands unchanged; add a second
pre-committed check: *strong avg > cross-only avg over September, n≥5 in each bucket.*

---

## 2026-09-02 — PFO cross dates tested against PRICE, not the bot: NO trend-change information. Pre-commit FAILED.

**Question.** Phase 1 (c)/(d) tagged the bot's own trades by cycle state — that measures the
bot *inside* the windows, not the dates. This tests the dates directly: is a cross date a
turning point on daily bars more often than a random day? It also answers the reader's three
questions: (1) Phase 1 did NOT use daily candles — it tagged 5-min momentum entries and 1h
breakout counterfactuals by entry *date*; (2) the prior trend was not measured, now it is;
(3) D−1 / D / D+1 were pooled at ±1, now they are split.

**Method.** `scripts/cycle_event_study.py`. Daily bars from Yahoo (`GC=F`, `^GSPC`, 2022→)
and, as an IG-native cross-check, the 5-min archive resampled to London calendar days (from
2026-06-12; Sunday stubs <50 bars dropped). For each cross D and offset o ∈ {−1, 0, +1}, at
t = D+o:
- `rev5` — the 5-bar move into t and the 5-bar move out of t have opposite sign (t is a
  5-bar turning point);
- `piv5` — close[t] is the extreme close within ±5 bars (strict pivot);
- `mag5` — |5-bar move out of t| / ATR14 (the volatility claim).

Baselines: (a) every trading day 2022 → Aug 2026; (b) Jun–Aug 2026 trading days not within
±1 of a cross. Permutation p: per month, redraw the same number of days at random, 10k reps.
A cross on a non-trading day (S&P Jun 29, Aug 16/17; Gold Aug 22/29) is NA at that offset,
not shifted. Horizon sensitivity swept at 3/5/10.

**Pre-committed before running:** `rev5` on cross dates ≥ baseline(b) + 15 points at the
same offset, on BOTH Gold and S&P, Jun–Aug.

**Result: FAILED.** Gold — the market Phase 1 said "supports" — is the clearest miss.

| Gold `rev5` | n | cross | base (b) | gap | perm p |
|---|---|---|---|---|---|
| Yahoo D−1 | 15 | 0.667 | 0.679 | −0.01 | 0.23 |
| Yahoo D+0 | 18 | **0.444** | 0.679 | **−0.23** | 0.96 |
| Yahoo D+1 | 13 | 0.538 | 0.679 | −0.14 | 0.72 |
| IG D−1 | 14 | 0.571 | 0.727 | −0.16 | 0.58 |
| IG D+0 | 15 | 0.533 | 0.727 | −0.19 | 0.80 |
| IG D+1 | 11 | 0.545 | 0.727 | −0.18 | 0.71 |

Every Gold cell is below baseline on both sources. Strict pivots: cross dates 6–13% vs 21–23%
baseline; "a pivot anywhere within ±1 day" 21% (Yahoo) / 31% (IG) vs **34% / 41% for a
random 3-day window**. Horizon sweep: negative at every horizon on Yahoo (−0.11 / −0.23 /
−0.05); on IG only h=10 is positive (+0.15, n=12).

**S&P: one cell meets the pre-commit and it is fragile.** Yahoo D−1: 0.800 vs 0.607, +0.19,
p=0.051. It does NOT replicate on IG bars (0.583 vs 0.500, +0.08, p=0.51), and the per-date
drill-down shows why: 3 of the 12 hits are early-June dates the IG archive predates; two more
(Jun 22, Jun 30) are Yahoo post-moves of −32 and −17 points that IG scores as non-reversals;
and three of the rest are the Aug 13–18 cluster — five *consecutive* crosses whose D−1 cells
are consecutive days across ONE top (Aug 14). Counted as events rather than cells it is ~10
independent observations, and one cell at p≈0.05 among 36 tested (2 markets × 2 sources ×
3 stats × 3 offsets, expected ≈1.8 by chance) is what noise produces. S&P D+0 / D+1: −0.01 /
−0.15 (Yahoo), +0.08 / −0.06 (IG). Strict pivots ≈ baseline everywhere.

**The one statistically notable cell points the OTHER way.** Gold cross dates are followed by
*quieter* price action, not a turn: `mag5` at D+0 = **1.08 ATR vs 2.19 baseline** (Yahoo,
observed in the bottom 0.3% of the permutation null), replicated on IG **0.87 vs 1.56**
(bottom 2.4%). Not one cluster — Jun 8 (0.10), Jun 12 (0.31), Jul 1 (0.61), Jul 16/17
(0.76/0.69), Jul 27 (0.62), Aug 11 (0.24) all sit well under the non-cross median 1.32.
Red-week days are quieter too, on both markets (Gold 1.41 vs 1.92; S&P 1.11 vs 1.37).
Caveat: 36 cells, so a single 0.003 does not survive Bonferroni (0.0014). MEDIUM-LOW,
in-sample — but it is the opposite of "trend change".

**Prior-trend split (tops or bottoms?)** — too small to read. Gold after a 5-day rise reverses
3/8; after a fall 5/10 (Yahoo) / 5/7 (IG). S&P after a rise 4/5 (Yahoo) / 4/4 (IG); after a
fall 5/10 / 3/8. The S&P "tops" cells are n=4–5 and include the Aug 14 cluster. Recorded,
not weighed.

**Data-source note.** Yahoo `^GSPC` is the cash close (21:00 London); IG's resampled day runs
00:00–23:55 London, so its close is ~3h after cash. The two disagree on 2 of 12 shared S&P
D−1 cells, both marginal moves. For anything the bot would act on the IG bars are the ones
that matter — and IG shows nothing on either market.

**Confidence: MEDIUM that the cross dates carry no usable trend-change information at the
daily scale on Gold or S&P over Jun–Aug 2026.** Two markets × two independent price sources
× three statistics × three offsets agree, bar one fragile cell. Not HIGH: n=11–18 per cell,
three months, in-sample. This is "no evidence for", with the point estimate the wrong way; it
cannot say "anti-informative".

**What this does to Phase 1 (c).** Its "Gold supports" was one trade (+£160.56) on the bot's
own P&L. With the price-level test negative on Gold at every cut, the simplest explanation
for (c) is the known Gold tail, not the dates. Both September criteria from (c) and (d) stand
— they cost nothing — but the prior on them passing is now low.

**On pitchforks and channels (the reader's point).** Agreed the bot cannot place a pitchfork
— there is no pivot detection in `src/` (only the rejected `backtest_swing_proximity.py`).
It does have a channel: Donchian N55 *is* the breakout strategy, and Phase 1 already tested
date × channel-break (Gold-maybe-one-trade, S&P-no). So the unconditional test (this) and
the channel-conditioned test (Phase 1) are both negative. A date filter can only add value on
top of price structure if the dates carry information the structure does not; on this data
they carry none that is measurable.

**Next.** Nothing to build. Third pre-committed September check, **on IG bars**: *cross-date
`rev5` ≥ non-cross baseline + 15 points at the same offset on BOTH markets* — run
`scripts/cycle_event_study.py --lo 2026-09-01 --hi 2026-09-30 --archive-dir <vps copy>`
once Sept 30 + 5 bars exist (≈ Oct 7). The "quiet after crosses" observation is falsifiable
the same way (Gold cross-date `mag5` < September non-cross median). If the reader has sheets
from BEFORE June, those are true out-of-sample for the dates themselves and are worth more
than any further re-cut of Jun–Aug.

---

# Blocked-signal replay, 2026-09-06/07 (Labor Day session)

## Question
Nothing traded from Thu 09-04 to Mon 09-07 16:50 BST. Of the signals the gates refused
(Japan 225 BUY ×5 "Regime BEARISH blocks BUY"; S&P 500 SELL ×5 and FTSE 100 SELL ×12
"Direction-restricted (BUY-only)"), would any have been a winning trade?

## Hypotheses
H1 The gates cost money: at least one refused signal would have won.
H2 The gates were neutral or saved money on this sample.
H3 The blocking gate is not the binding one — another gate would have refused the same
   signal anyway (hours, shadow_only, confidence).

## Method
`scratchpad/replay_blocked.py` on the IG 5m archive (mid prices), live rules: ATR×profile
stop with min_stop floor and close×0.05 cap, R:R limit, BE at 0.7R (stop→entry), ATR×1.5
trail after BE, RSI-extreme exit, MACD-5 exit suppressed on the entry candle, barriers on
candle high/low with stop-first tie-break, entry at next candle open, spread charged once
(S&P 0.61, Japan 9.63, FTSE 1.0 assumed). Sensitivity pass with the bench resolver's
rules (MACD-3, no BE/trail). Only the FIRST signal of each cluster is a trade; follow-ons
inside the hold or the 6-candle re-entry cooldown are not.

## Evidence
- H3 is decisive for Japan: its window is 00–08 UTC; all five BUYs were at 22:50 UTC (Sun)
  or 14:15–14:25 UTC (Mon). Regime is checked first (main.py:1762) and hours after
  (:1852), so the log shows "Regime" but the hours gate would have refused them regardless.
- Regime gate scope: `if market_config.strategy == "indices"` — Japan, HK, Wall St, AI Index
  (and the Bitcoin placeholder). S&P (indices_selective) and NASDAQ (indices_wide)
  are NOT regime-gated; the code comment "(S&P, NASDAQ)" at main.py:1762 is stale.
- FTSE is shadow_only; the direction check precedes the shadow check, so lifting BUY-only
  would only have benched it. 11 of its 12 SELLs were outside its 08–17 UTC window anyway.
- Replay (LIVE rules → RESOLVER rules), net of spread, £ at ≈£23.1/R:
  | Signal | Gate | Would trade? | LIVE | RESOLVER |
  | Japan BUY Sun 23:50 78% | regime (+hours) | no | LOSS −1.08R (−£25) stop | LOSS −0.42R |
  | Japan BUY Mon 15:15 74% | regime (+hours) | no | WIN +0.40R (+£9) macd-5 | LOSS −0.65R |
  | S&P SELL Mon 11:05 63% | BUY-only | YES | LOSS −0.12R (−£3) macd-5 | LOSS −0.29R |
  | S&P SELL Mon 16:35 65% | BUY-only | yes | OPEN +0.12R gross @16:50 | FLAT −0.04R |
  | FTSE SELL Mon 16:40 56% | BUY-only (+shadow) | no | OPEN +0.42R gross @16:50 | WIN +0.49R |
- S&P cost: holiday ATR 1.98 → stop 2.97pt → the 0.61pt spread is 0.21R. Any S&P trade
  on a day like this starts a fifth of a stop behind.

## Conclusion
H2/H3 supported, H1 not. The only refused signals that could actually have been placed
(S&P SELLs) were flat-to-losing under both exit models; the Japan pair nets −0.7R under
live rules and −1.1R under resolver rules, and were hours-blocked anyway. Nothing here
argues for touching the regime gate or S&P long-only.
Confidence: MEDIUM on the individual replays (candle-level BE/trail approximates tick
logic; entry at next open; spreads assumed), HIGH on the gate-order/hours finding (code
+ rejected_signals timestamps), LOW as evidence about the gates in general — five
signals on a US-holiday session are an anecdote, not a sample.

## Next steps
- Nothing to change. If the question recurs, extend `replay_blocked.py` to every
  `Regime BEARISH blocks BUY` / `Direction-restricted` row in rejected_signals (2,608 rows
  back to spring) and report per-gate expectancy with n — that is a real test; this is not.
- Fix the stale comment at main.py:1762 when next editing that function (cosmetic).

## Addendum 2026-09-08 (day 2 of the blocked-signal replay, run during the 12:31 BST healthcheck)

Fresh archive tails (to 12:20 BST). Same script, same rules (LIVE = MACD-5 + BE + ATR trail; RESOLVER = MACD-3, no BE). Net of spread; ≈£23/R.

| Signal | Placeable? | LIVE | RESOLVER |
|---|---|---|---|
| Japan BUY 09-07 23:20 75% (regime) | No — 22:20 UTC, outside 00–08 | LOSS −1.20R (stop in 15 min) | LOSS −1.20R |
| **Japan BUY 09-08 02:25 78% (regime)** | **Yes — 01:25 UTC, inside hours** | **WIN +0.83R ≈ +£19 (MACD-5)** | WIN +0.38R |
| Japan BUY 09-08 02:30 58% | would already be in position | (WIN +0.86R) | (WIN +0.39R) |
| S&P SELL 09-07 16:35 65% (BUY-only) | Yes (resolved today; was OPEN +0.12R) | LOSS −0.61R (MACD-5) | FLAT −0.04R |
| S&P SELL 09-08 07:45 76% (BUY-only) | Yes | LOSS −1.10R (stop in 25 min) | LOSS −0.65R |
| S&P SELL 09-08 09:35 56% (BUY-only) | Yes (07:45 closed 08:05, cooldown clear) | FLAT −0.09R (BE stop after +0.77R MFE) | WIN +0.42R |
| S&P SELL 09-08 12:20 61% (BUY-only) | Yes | OPEN +0.29R after 1 candle | OPEN |

Running tally, PLACEABLE signals only, two sessions (09-07 Labor Day + 09-08 to midday):
- S&P SELLs (BUY-only gate): 5 signals, 4 closed → **−1.92R LIVE / −0.56R RESOLVER**. The BUY-only gate is not obviously costing money; S&P shorts have been stopped or MACD-exited within 30 min three times out of four.
- Japan BUYs (regime gate), inside hours: 1 signal → **+0.83R LIVE / +0.38R RESOLVER**. First genuinely placeable regime-blocked signal, and it won. n=1.
- Closed total: −1.09R LIVE ≈ −£25. Still an anecdote; the per-gate expectancy test over all `rejected_signals` rows remains the real next step.

Note on the Japan 02:25 replay: ATR was 125 (vs 32 at 23:20) because the Osaka open had just happened; stop 188pt, so the 9.63 spread is only 0.05R. That trade is the kind the hours window exists to admit.

Crude live position (opened 09-07 17:00 BST, first live Crude DFB trade): entry rule check. `src/breakout.py:170` enters when the just-closed 1h bar's HIGH ≥ prior-55-bar high (touch, not close-confirm), executing at that bar's close. The 16:00 bar had high 9149.3 vs level 9148.8 and closed at 9124.2, so the fill (9125.9) sat 23pt INSIDE the channel. That is the designed behaviour (faithful to `scripts/backtest_forex_breakout.py`), not a late entry — don't flag it. Trail = prior-27-bar low (m = n//2) and was ≈8934 at 12:00 BST, below the broker stop 9025.5, so no ratchet was due. MTM +£14.68 (+0.73R) at 12:31.

# Per-gate replay of EVERY rejected signal, 2026-09-08

**Question.** Over all momentum signals the bot refused (`rejected_signals`, 2,679 rows), per blocking gate: what would the expectancy have been without that gate? Which gates save money, which cost money, which are neutral?

**Hypotheses.** H1 gates save money (blocked signals have negative expectancy). H2 the S&P-regime gate is neutral or costs money. H3 S&P shorts have edge, so BUY-only costs money. H4 the hours gate costs money on Japan (the 09-01 backtest note: PF 1.27→0.98 with `entry_hours`). H5 the 55–59% confidence band trades like ≥60% (gate neutral). Null: nothing distinguishable from zero at these n.

**Method.** `scripts/replay_rejected.py` (new; scratchpad `replay_all.py` is the same code). Archive window 2026-06-13→09-08 (archive starts 06-12). Skipped: 360 pre-archive rows, 122 on epics no longer configured, 1,236 breakout-observer rows (different model, already resolved in `benched_outcomes`), 29 observational would-blocks (they traded; outcomes are in `trades`). **930 rows replayed**, 616 after the per-gate sequential filter (skip a signal while the previous replayed trade on that market is open + 30 min). Signal candle = the one that closed at the row timestamp; entry = next candle open; stop = max(ATR×mult, min_stop) capped; limit = stop×R:R; exits per live rules (LIVE = MACD-5, BE 0.7R → entry+lock, ATR trail; RESOLVER = MACD-3, no BE, 96-candle horizon). Spread charged once (S&P 0.61, NASDAQ 2.28, Japan 9.63, HK 7.11 trading-hours figures; FTSE 1.3, WS 3.2, AI 7.9, Russell 0.3, BTC 32.7 from `benched_outcomes`). "Placeable today" = no OTHER current gate (hours, direction, confidence, shadow, breakout mode) would also block the row. Current config applied throughout — this measures what TODAY's bot would do with those signals.

**Calibration (before trusting anything).**
- 44 resolved momentum benches vs RESOLVER rules: 34/44 (77%) same exit type AND R within 0.15; the misses are MACD-hist near zero (in-memory 100-candle frame vs full archive) and 3 stop-vs-MACD same-candle ties.
- 144 real closed trades (their entry + stop, MACD-3 before 09-01) vs LIVE rules: 91% same exit type, median |ΔR| 0.04, mean 0.16. Sum real −9.78R vs replay −3.63R → **engine is ≈ +0.04R/trade OPTIMISTIC** (tick-level BE/trail is harsher than candle-level; Gold's pre-07-24 BE=0.5 shows up as four big misses). So every blocked-set expectancy below is, if anything, slightly too kind.

**Evidence — LIVE rules, sequential, closed rows (RESOLVER in brackets). z = mean/SE.**

| Gate | n | ΣR | mean R | z | placeable-today n / ΣR / z |
|---|---|---|---|---|---|
| Direction-restricted (S&P/FTSE/AI BUY-only) | 98 | −16.9 | −0.17 | −2.2 [−2.0] | 38 / −3.8 / −0.7 [39 / +0.0 / 0.0] |
| Outside-hours | 105 | −14.7 | −0.14 | −1.7 [−2.8] | 83 / −11.6 / −1.5 [−2.5] |
| Confidence < min | 83 | −10.6 | −0.13 | −1.6 [−2.7] | 19 / −2.5 / −0.7 |
| Shadow-only (Russell/BTC/WS/FTSE/AI) | 38 | −7.9 | −0.21 | −1.8 [−1.3] | 38 / −7.9 / −1.8 |
| Regime RANGING_HIGH | 21 | −6.2 | −0.30 | −1.6 [−1.1] | 6 / −1.1 |
| **Regime BEARISH/BULLISH (S&P daily trend)** | 52 | −4.9 | −0.09 | −0.8 [−1.4] | **14 / +2.7 / +0.6** [+0.5] |
| Screener-inactive | 11 | −4.7 | −0.42 | −2.2 [−2.2] | 2 |
| Already-in-position | 49 | −3.2 | −0.07 | −0.6 [−1.8] | 27 / −3.6 / −1.0 |
| Pullback-expired | 88 | −1.5 | −0.02 | −0.2 [+0.4] | 29 / −3.1 / −1.3 |
| Regime NEUTRAL | 46 | −1.2 | −0.03 | −0.2 [−1.5] | 15 / +0.9 / +0.3 |
| Loss/Re-entry/Startup cooldown + Position-sizing | 25 | +4.1 | +0.16 | all < 1 [+2.4] | 15 / +3.1 |
| **ALL GATES POOLED** | **616** | **−67.7 ≈ −£1,566** | **−0.11** | **−3.4 [−4.4]** | 286 / −27.5 / −2.0 [−2.6] |

Independent (non-sequential, 929 rows): −122R, z −5.2. Monthly pooled mean: Jun −0.04, Jul −0.05, Aug −0.17, Sep −0.25 — the sign never flips and has been getting worse.

Traded baseline over the same window (real fills): 144 momentum trades −9.78R = **−0.07R/trade** (SE 0.07); post-gate (≥07-24) 63 trades −0.06R/trade. In £: post-gate momentum-only **−£72.85 over 63 trades**; the era's +£64.70 is carried by **15 breakout trades +£137.55** (Gold). The "v2 worked book-wide" reading in memory is true book-wide and false for momentum alone.

Slices that matter:
- **S&P SELL (BUY-only gate):** inside hours 39 signals −4.9R (z −0.9), outside 13 −5.8R (z −1.8); by month Jun −0.45, Jul +0.03, Aug −0.08, Sep −0.40 R/trade. Under RESOLVER rules inside-hours S&P shorts are exactly 0.00R. **H3 rejected**: S&P shorts have no edge. Whether the gate *saves* money is only ~1σ.
- **Regime-direction placeable-today (the gate the 09-07 question was about):** 14 signals in 12 weeks, 6W/7L, +2.7R (z +0.6). Japan 24 rows −0.2R flat; HK 12 rows −2.7R; WS 15 rows −0.6R. 44 of the 96 raw rows would be refused by the hours gate anyway. **H2 supported in its weak form: neutral.** The gate costs nothing measurable and saves nothing measurable.
- **Outside-hours by UTC bucket:** Japan 17–24 UTC −4.4R/11, 08–13 −1.0R/10, 13–17 +0.1/9; HK 13–17 UTC (US session) −2.7R/14; S&P 00–04 −3.4R/6; FTSE 00–08 −3.3R/10. Positive pockets: NASDAQ 00–04 UTC +3.0R/11, WS 00–04 +3.2R/4 (post-hoc, small). **H4 not supported on live signals**: Japan out-of-hours is −0.18R/trade here vs the backtest's implied edge — open question (different window, different exit model, and the live rows are pre-filtered by regime/direction first).
- **Confidence:** S&P 55–59% signals −6.9R/15 (−0.46/trade); NASDAQ +1.7/7. **H5 rejected** for S&P, unresolved elsewhere.
- **Regime NEUTRAL:** Japan SELL +3.7R/12 (z 1.1), WS BUY −4.4R/14 — noise-level, post-hoc.
- Cooldown/sizing families are the ONLY ones with positive blocked expectancy (+4.1R over 25). Not significant; re-check when n ≥ 30.

**Confidence.** HIGH: pooled — the gates as a set refuse a population with negative expectancy (z −3.4/−4.4/−5.2 across three treatments, engine bias runs the other way). HIGH: S&P shorts have no positive edge in this window. MEDIUM: direction, hours, confidence, shadow, RANGING each individually save money (z 1.6–2.2, consistent signs under both rule sets). MEDIUM: the S&P-regime gate is neutral. LOW: every by-market/by-hour sub-slice (post-hoc, n ≤ 30). LOW: spreads for out-of-hours HK/Japan are understated (trading-hours figures used), which makes the Outside-hours loss a floor, not an estimate.

**What would disprove this.** A systematic bias in the entry model (next-candle open vs live market fill after the candle close — checked: real vs modelled entry differs by well under 0.05R on the 144 trades). A gate whose blocked rows are systematically from a different volatility regime than traded rows (not checked). Sequential filter choice (checked: independent view agrees).

**Simpler explanation considered.** "Everything momentum lost money in Jun–Sep, blocked or not." Partly true — the traded set is −0.07R/trade — but the blocked set is worse (−0.11) and the difference holds under both exit models. The gates are filtering, not curing.

**Ruled out.** H3 (S&P shorts have edge). H4 (hours gate costs money on Japan) on live signals. H1 in its strong per-gate form for regime-direction and regime-NEUTRAL (neutral, not saving).

**Next steps.** (1) No gate change is supported; in particular do not relax S&P BUY-only or the regime gate. (2) v3 agenda: the momentum-only post-gate ledger is −£73/63t — the "v2 worked" verdict needs re-stating as "breakout worked, momentum still ≈ −0.06R/trade". (3) Re-run this script monthly (`scripts/replay_rejected.py`, needs a fresh journal dump + archive copy); the cooldown families and the NASDAQ/WS 00–04 UTC pocket are the only things worth watching. (4) Reconcile the Japan hours result with the 09-01 backtest by running the backtest over exactly 06-13→09-08 with `entry_hours` and the LIVE exit set.

# Why the momentum book loses — entry-signal diagnosis, 2026-09-09

**Trigger.** User: down £53 on 09-09 by 08:00 BST (Japan SELL at the Tokyo cash open −£22.52 stopped in 85 s; Gold breakout SELL −£32.10; HK MACD −£8.90; Japan MACD +£10.30), "review is due, I want this the other way — strategy or entries?"

**Question.** Is the loss an entry problem, an exit/stop problem, a session-timing problem, or the tape? Is anything mechanically broken?

**Hypotheses.** H1 entries chase (late, extended). H2 stops inside 5-min noise. H3 exits (MACD-5/BE/trail) cut winners. H4 regime — the signal works in trends, Aug–Sep is chop. H5 session-open entries are mis-sized (pre-open ATR vs open-candle range). H6 nothing is wrong: the signal is a coin flip and the book loses its costs.

**Method.** `scratchpad/diag_trades.py`, `diag2.py`, `diag3.py`, `diag4.py` on the fresh journal + archive (148 real closed momentum trades since 06-13 with archive coverage; 930 rejected momentum signals as a second population). Engine = `replay_all.py`/`scripts/replay_rejected.py` (calibrated 09-08).

**Evidence.**
- *Execution is not broken.* Real-vs-modelled entry error < 0.05R; stop/ATR median 1.50 (p10 1.50, p90 1.96) = config; 91% exit-type agreement. Gold's breakout short had HTF=BEARISH from the 09-08 22:30 refresh (checked).
- *Losers are immediate, not managed away.* Of 43 losers (R < −0.5): 63% never reached +0.2R, 0% reached +0.7R, 65% stopped within 3 candles. Holding-time buckets: 5–15 min = 78 trades **−20.0R (−£364)**; 15–60 min = 57 trades **+7.1R (+£155)**. Winners captured 58% of their MFE — exits are not the leak.
- *No exit or stop configuration rescues the same entries.* Grid on the 148 entries (mean R net): stop 1.5×ATR LIVE −0.108; 3.0× −0.056; no-MACD 2.0× −0.053; no-BE/trail worse (−0.14); R:R 1.5/3 no help; BE 0.5 −0.10. **Every cell negative.** Widening to 3× halves the bleed but the difference (0.05R) is inside SE 0.07 — v2's "S&P tight-stop hypothesis DISSOLVED" stands.
- *Extension at entry is uncorrelated with outcome* (corr 0.04). H1-as-chasing not supported. ADX 35–45 bucket −14.2R/68 vs ADX 30–35 +9.9R/39 (2.5σ) — possibly real, possibly a sub-slice; not monotonic (45+ −0.11).
- **DECISIVE — the signal carries no directional information.** Mean signed forward move from entry, in ATR: real 148 trades −0.10/−0.06/−0.09/+0.01/−0.07/+0.22 at 3/6/12/24/48/96 candles (z −1.0…+0.4, hit 44–52%); 930 rejected signals −0.00/−0.06/−0.10/+0.02/+0.03/−0.14 (z −1.1…+0.2, hit 46–49%). June trades +0.13…+0.23 ATR (z 0.5–0.7); Aug–Sep −0.13…−0.18 (z −1). Only the 9 RSI-exit winners show a move (+1.16 ATR at 3 candles, z 4.0) — that is selection on the outcome. n = 1,078 signals, two independent populations, same answer: **the EMA-alignment 5-min momentum signal predicts nothing over 15 min to 8 h. The book loses its costs (−0.07 to −0.13R/trade ≈ spread/stop + slippage).** H6.
- *Entry-rule variants (both populations):* continuation-close −0.128/−0.170; break-of-signal-bar −0.114/−0.179; no-0.5ATR-retrace −0.037/−0.142; pullback-entry 0.75×ATR fills 65% at +0.018 (z 0.2) and the SKIPPED signals were the winners (+29R) — the runaway ones. Nothing positive on the rejected population. No entry filter found.
- *Session-open (H5) — real, small, mechanistic.* Cash-open candle range ÷ pre-open ATR, median over 61–68 sessions: Japan 3.3× (first 15 min 4.8×), HK 4.5× (6.3×), S&P 3.3×, NASDAQ 4.0×, Wall St 3.7×, FTSE 3.3× — against a 1.5–2.0×ATR stop. Real trades ≤15 min after the cash open: 10, −2.65R, MAE 2.1R at the open itself. Today's Japan short is exactly this (00:55 signal, 01:00 BST = 09:00 JST entry; stop 113 pt vs a 380-pt median open candle). Excluding them: real set −12.5R → −9.8R. Not a turnaround, a leak.
- *Lifetime (journal, momentum only, £):* Mar −238, Apr +128, May −114, Jun +32, Jul −119, Aug −89, Sep −47 → **−£447 over 318 trades, 2 positive months of 7**. Breakout: +£10 over 28 (Aug +86, Sep −52). H4 (regime) cannot be ruled out — April/June were the trending months — but there is no detector that picks those months (the S&P-trend regime gate is neutral, 09-08 replay), so H4 is not actionable.

**Confidence.** HIGH: signal has no forward information (n=1,078, two populations, every horizon ≈ 0). HIGH: exits/stops are not the lever (every grid cell negative; v2 concurred). HIGH: nothing is mechanically broken. MEDIUM: session-open mis-sizing is a real leak (mechanism from 61+ sessions/market; only 10 affected trades). LOW: ADX 30–35 vs 35–45 split; every per-market/direction slice.

**What would disprove this.** A forward-return test on a longer or different window showing +0.2 ATR at 6–12 candles (June came closest and was still z 0.7). A cost model error large enough to explain −0.1R/trade (S&P 0.61 pt on a 6-pt stop = 0.1R — it IS the loss; cost is the whole story on S&P).

**Ruled out.** Late/extended entries (H1). Stop width as the fix (H2). Exit management as the fix (H3). Execution bugs.

**Conclusion.** The strategy is amiss, not the plumbing: the momentum entry signal is empty, and no exit, stop, or entry-timing variant tested makes it positive. The only mechanistic fix with evidence is to not enter inside the first 15 minutes after a cash open, and it saves ~£60 a quarter, not the book. The pre-committed standard applied to Wall Street ("still net-negative → shadow") applies to the whole index momentum set on the same evidence.

**Recommendation for the v3 review (user's decision; order-path change = full pre-flight).**
1. Demote S&P, NASDAQ, Japan, HK momentum to `shadow_only` — signals keep being generated and benched, nothing keeps bleeding. Keep the breakout book (Gold, Crude) live; it is the only component with any positive evidence (thin, +£10 lifetime, +£85 post-gate after today).
2. If any momentum market stays live: add a per-market cash-open exclusion (first 15 min).
3. Do not spend the review on MACD/BE/stop tuning (item 14 etc.) — measured irrelevant.
4. Spend it on what could earn a slot: item 15b (DAY HTF for indices, 8/9 markets improve in backtest), the breakout allocation (item 16), and Gold's min-size problem (£32 risk on a £23 budget — today's −£32.10 is 1.4× the budget).

# v3 review EXECUTED under user autonomy, 2026-09-09 — "treat it as your money"

**Mandate.** "Use everything available to you to ensure that we start to win more than losing… losing or level at best over nearly 9 months… autonomy to fix this in any way you can."

**Decision rules fixed BEFORE running anything.** A (market, strategy) pair trades live only if (1) its IG-native archive record (the exact live mechanism) is ≥ 0 total R at measured cost, (2) an independent trustworthy backtest agrees in sign, (3) cost ≤ 0.10R, (4) no live readout of n ≥ 15 contradicts. Everything else → shadow/observer. No gate in GO_LIVE_CRITERIA is loosened (§7).

**New evidence — IG-native breakout ladder** (`scripts/backtest_breakout_htf_ladder_ignative.py`, archive 06-12→09-09, N55/2×ATR/M27, live hours; two fill models: level + 0.286×ATR [script convention] and bar CLOSE + trading-hours spread [live mechanism]). Close-fill ΣR (n): 

| market | HTF=NONE | HTF=HOUR (was live cfg) | HTF=DAY |
|---|---|---|---|
| S&P 500 | −13.9 (31) | −5.4 (20) | −11.0 (11) |
| NASDAQ 100 | +0.6 (26) | −7.0 (23) | +2.4 (6) |
| Wall Street | −19.8 (38) | −9.7 (27) | +11.1 (7) |
| FTSE 100 | −21.7 (29) | −14.3 (21) | −4.9 (6) |
| AI Index | −13.5 (14) | −11.9 (12) | −3.5 (4) |
| Japan 225 | −7.0 (25) | −11.5 (22) | −1.0 (8) |
| Hong Kong | −18.2 (31) | −21.1 (30) | −2.6 (8) |
| Russell | −4.0 (12) | −4.1 (9) | +0.3 (1) |
| **Gold** | **+2.3 (27) PF 1.13** | −0.2 (22) | **+1.4 (7) PF 1.29** |
| EUR/USD | −8.4 (28) | −17.0 (25) | −6.7 (11) |
| GBP/USD | **+4.3 (25) PF 1.25** | −10.9 (22) | −4.3 (10) |
| pooled | −101 (289) | −114 (234) | −19 (79) |

The script's own run at HOUR HTF is negative in every index **even frictionless** (pooled −60R/150 at zero cost): index breakout on IG-native data is a signal problem, not a cost problem, in this window. DAY HTF loses the first ~3 weeks to warm-up, so DAY n is small; WS +11R/7 and NASDAQ +2.4R/6 are the only positive cells and are not evidence at that n. Gold is positive on NONE and DAY here AND on the 730d Yahoo ladder (DAY 1.4–1.5) AND live (9t +2.19R) — the only pair with three agreeing sources. GBP/USD is positive here only WITHOUT the HTF gate, while the 730d validation was WITH it — a 3-month window cannot overturn a 730d result; left unchanged. Engine sanity check: the Gold DAY replay reproduces the journal's live entries (08-03 S, 08-07 B, 08-17 B, 08-19 B) to the hour; live exits earlier than the pure Donchian trail (more, smaller trades) — same sign.

**Applying the rules.** Live = Gold breakout + GBP/USD breakout. Momentum (all) → shadow: signal empty (see 2026-09-09 diagnosis). Index breakout → observer only, now on DAY HTF so the record measures the promotable config (items 15b/17). Crude → breakout-shadow (730d PF 0.87–0.93, live 2t −1R; the 09-01 /mode flip was a discretionary regime bet — reverted on evidence, user can re-flip). DXY unchanged (breakout-shadow, fails G1).

**Executed.** Commit `0d37793` (config.py: 4× `shadow_only=True`, 8× `htf_resolution="DAY"`, Gold `default_mode="breakout"`; GO_LIVE_CRITERIA §7.1 status note; `scripts/replay_rejected.py`). CI verify passed. VPS `data/market_modes.json`: Crude override removed (backup `.bak-20260909-crude`). Rebuild trigger is classifier-blocked for the assistant → user triggers. Open Crude #343 remains managed through `breakout_deals` regardless of mode.

**What "winning" now looks like, honestly.** A breakout book wins ~30% of trades and pays for the losers with fat winners (Gold's +3.66R trade is 75% of its live P&L). Expect few trades (Gold 2–3/week, GBP/USD ~1/week) and a lumpy equity curve. Expected value is positive on the evidence; it is small; and Gold's IG size floor means £32–44 at risk per trade against a £23 budget, so variance is higher than the sizing intends. If the user wants more activity, the only honest route is new evidence, not re-enabling what was measured empty.

**Confidence.** HIGH: removing momentum and Crude removes negative-EV exposure. MEDIUM: Gold breakout is positive-EV (three sources agree, all small). LOW: GBP/USD (mixed). HIGH: index breakout as configured has no edge in this window; LOW as a permanent verdict (3 months).

**Next.** Verify the deploy (modes, DAY HTF fetches at boot, Gold/GBP live, momentum shadow, Crude position still tracked). Next review when Gold breakout reaches n=30 or ~2026-12-09. Research with a mechanism but no evidence yet: cash-open fade (open candle 3–4.5× ATR), daily-bar trend following. Re-run `replay_rejected.py` and the ladder monthly.

**Fill-model caveat on Gold (added same day, for honesty).** Gold's IG-native positive is under the bar-CLOSE + spread model (NONE +2.3R PF 1.13; DAY +1.4R PF 1.29). Under the level + 0.286×ATR convention it is flat (NONE −0.8R PF 0.96; DAY −0.1R PF 0.99). Close-fill is the actual live mechanism (verified on Crude #341: level 9148.8, fill 9125.9), so it is the more faithful of the two, but the honest statement is "Gold breakout is flat-to-positive on IG-native data, positive on the 730d backtest, positive live at n=9". Nothing else on the book reaches even that.

# Optimum strategy per instrument — session-open fade & daily trend following, 2026-09-09

**Trigger.** User: "find the optimum strategy per instrument. If an instrument has zero chance we should
not waste time on it. There must be instruments and a strategy that works." Both candidates were named in
the v3 review as "mechanism, no evidence yet".

## Pre-registration (written BEFORE any result was computed, 2026-09-09 13:10 BST)

**Q1 Session-open fade.** Does the first 15/30 min of the cash session over-shoot and revert? Mechanism:
the open candle is 3.3–4.5× pre-open ATR (measured 09-09) — a concentration of order-flow, not information.
- Data: IG-native archive, 5m, 2026-06-12→09-09, 64 sessions (Russell 34). Cash-open bars in archive
  (Europe/London) time: Japan 01:00, HK 02:30, FTSE 08:00, S&P/NASDAQ/Dow/Russell 14:30, AI 14:35 — each
  confirmed as the max-median-range bar of the day. Gold/FX/Crude/DXY/BTC have no cash open → not tested.
- Primary cell (ONE test): opening move OR15 = (close@open+15 − open)/ATR14_preopen; event |OR15| ≥ 2;
  outcome = −sign(OR15) × (close@open+60 − close@open+15)/ATR. Pooled across the 8 index markets with US
  indices collapsed to ONE observation per date (same open, not independent). Pass = mean > 0 with z ≥ 2
  AND ≥ 5 of 8 markets positive. Everything else (OR30, ≥1/≥3 ATR, +120 min, to-cash-close, gap-fade)
  is SECONDARY/descriptive.
- Competing hypotheses: HF1 fade (reversion); HF2 opening-range CONTINUATION (the same study, opposite
  sign); HF3 no information. Cost shown alongside as spread/ATR.
**Q2 Daily gap fade (22y, Yahoo OHLC)** — the same mechanism on daily bars with real n: gap = (open −
prev close)/ATR20; outcome −sign(gap) × (close − open)/ATR; events |gap| ≥ 0.5 and ≥ 1.0. Per index; per-year
sign consistency reported. Caveat: cash-index "open" prints are partly stale quotes (esp. ^GSPC pre-2010).
**Q3 Daily trend following (22y, Yahoo daily; 12y BTC).** Rules fixed now, no tuning:
- TF1 (PRIMARY): Donchian 55-day breakout entry, 20-day opposite-channel exit, 2×ATR20 hard stop, one
  position; L/S and long-only. Same family as the live breakout.
- TF2: 50/200 SMA cross (L/S, long-only). TF3: 12-month time-series momentum, monthly (L/S, long-only).
- Execution: signal on close, fill next open (+½ spread); FX close-to-close (Yahoo FX opens unreliable).
- Costs: IG trading-hours spread (replay_all SPREAD table; Crude 2.8 pt, DXY 5 pt, BTC 32.7); DFB
  financing per calendar night on notional: indices long (bench+2.5%), short receive (bench−2.5%), bench
  step-function 2004–08 5% · 2009–21 0.5% · 2022 2% · 2023+ 4.5% (LOW confidence; index DFB financing
  never observed on this account); Gold long 2.9%/yr (MEASURED 08-19 — **WRONG: rows counted as nights; true rate 5.8%/yr**, verdict re-charged in the 2026-09-09 re-measurement section: +0.69R/trade, PF 2.06, still passes), short 0; GBP/USD long −1.8%
  (measured), short +1.5%; EUR/USD long +1.0% (measured), short −1.5%; Crude/DXY index-like (LOW);
  BTC 12%/yr both sides (LOW; FCA-barred live anyway).
- R = P&L ÷ (2×ATR20 at entry) for every rule, so cells are comparable. Report n, PF, mean R, ΣR/yr,
  max DD (R), % of years positive, first-half (2004–15) vs second-half (2016–26) sign.
- Pass for an (instrument, rule): net mean R > 0 in BOTH halves and ≥ 60% of years positive.
  "Ruled out for daily TF" = no rule passes. Structural check: £ risk at IG minimum deal size for a
  2×ATR20 daily stop vs the £23 budget.
**Decision framing.** An instrument is "zero chance" only if it fails BOTH candidates AND its existing
strategies (momentum dead, breakout negative) — not on one cell.

## Results (run 2026-09-09 13:15–14:05 BST; scripts in the session scratchpad: study1_open.py, study2_gap.py,
## study3_tf.py, study3b_beta.py, study3c_robust.py; daily data = Yahoo 2004-01→2026-09-09, 13 instruments)

### Q1 Session-open fade — PRIMARY TEST FAILED (HIGH confidence that there is no tradeable direction)
|OR15|≥2 (which is only the MEDIAN opening move — the open bar is 2–5× pre-open ATR on every index), fade at
+60 min: pooled n=185 (US collapsed per date) mean **+0.46 ATR, SE 0.35, z +1.3**, hit 51%; 5/8 markets positive
(HK +1.30 z 1.6 · AI +0.47 · FTSE +0.38 · S&P +0.20 · WS +0.15 · NASDAQ −0.11 · Japan −0.23 · Russell −0.51).
Every secondary cell (OR30, ≥1/≥3 ATR, +120, to-cash-close) is +0.02…+0.57 ATR with z 0.0–1.3 — same sign, never
significant. Gap-fade vs the prior IG cash close: +0.17…+0.79 ATR, z 0.4–1.3. A fade with a 1-ATR stop is stopped
out 72–90% of the time (pre-open ATR is the wrong yardstick for the open; the stop must be ~3–4× it, which makes
the spread/R cost 3–4× larger too). **Verdict: the opening move is volatility, not direction.** HF1 (reversion) is
the better-supported sign but the effect, if real, is ≤0.5 ATR on n≈60 sessions — not a strategy. The one cell
worth watching passively is **Hong Kong** (n 47, +1.30 ATR, z 1.6) — LOW; HK also fails G1 on cost (0.157R).

### Q2 Daily gap fade (22y) — NO EVIDENCE; the strong negatives are an ARTEFACT (HIGH)
NDX (n 1,095) +0.00 ATR, HSI (n 1,511) −0.03: nothing. S&P −0.20 (z −4.4), DJI −0.34, RUT −0.29, N225 −0.19
(z −11) look like strong CONTINUATION — but these cash-index "opens" are stale prints: S&P shows a ≥0.5-ATR gap on
only 6.7% of days (HSI 27%, NDX 20%), FTSE on ONE day in 22 years. The "continuation" is the true gap being realised
after a stale open. Do not cite those cells. Clean cells say the mechanism is absent at daily scale.

### Q3 Daily trend following (22y, IG spread + DFB financing charged per night) — ONE pre-registered pass, two plateaus
78 cells (13 × 3 rules × L/S, L). Pass rule (n≥20, meanR>0, both halves>0, ≥60% years+): **1 pass — NASDAQ 100
TF1 long-only** (n 58, PF 2.0, +0.49R/trade, z 1.9, +1.3R/yr, 64% yrs, H1 +0.36 / H2 +0.64, maxDD 5.2R). Near
misses: **Gold TF1 long-only** (n 56, PF 2.4, **+0.87R**, z 1.9, +2.3R/yr, H1 +0.85 / H2 +0.89, **59.1% yrs — fails
the 60% line by 0.9pt**); Crude TF1 L/S (+0.19R, z 0.8, 2023–26 −1.5R). Everything else fails: S&P TF1 ≈0 (L) /
−0.19R (L/S); FTSE, Russell, DXY negative on every rule; Wall St, HK, EUR/USD ≈0; GBP/USD long-only strongly
negative (secular GBP decline), L/S +0.10R z 0.3; Bitcoin absurd (PF 35–295) = pure 100× drift, H1 negative,
FCA-barred live. Long-short index TF is negative everywhere the long-only is positive: the short side pays the drift.
**Robustness grid (NOT selection; 30 cells each: N_in 20–100 × N_out 10–30 × stop 2×ATR/none):**
- **Gold long-only: positive in 30/30 cells, both halves positive in 30/30, z 1.5–2.5, +1.2…+3.5R/yr.** A plateau.
- **NASDAQ long-only: positive in 30/30, H2 positive 30/30, H1 positive 24/30, z 0.6–2.1.** A plateau, weaker.
- S&P long-only: −0.11…+0.25, **H1 negative in 30/30.** Japan long-only: positive 30/30 but 36–57% years+ (two
  years carry it) and £1,458 risk/trade at size 1.0.
**Beta check (study3b):** NASDAQ TF1-L captures 36% of buy-and-hold points in 49% of the time with **15% of B&H max
drawdown** (903 vs 5,894 pts); Gold TF1-L 43% / 34% / 15% (195 vs 1,333). Financing = 30% (NASDAQ) / 17% (Gold; **21% at the corrected 5.8% Gold rate**, re-charged 2026-09-09) of
gross at the step-function bench rates; **2023–26 at the current ~7%/yr long rate: NASDAQ +12R/7, Gold +21R/11.**
So what survives is **"be long a secular-drift instrument while it trends, stand aside when it doesn't"** — crash
protection on beta, not a directional edge. LOW confidence it beats an unleveraged long; MEDIUM-HIGH it is positive-EV
after IG costs on Gold, MEDIUM on NASDAQ.
**Self-critique.** (1) The sample starts 2004 — AFTER the 2000–02 NASDAQ bear; a repeat would be a string of ~−1R
stop-outs (bounded, but many). (2) 78 cells → ~1 chance pass expected at this strictness; the grids, not the single
cell, are the evidence. (3) Index DFB financing was never observed on this account; the long rate (bench+2.5%) is
IG's published formula, not a measurement. (4) Yahoo cash closes vs IG DFB closes differ by the futures basis and
out-of-hours moves; for daily-close signals this is second-order but unverified on IG data (archive too short).
(5) Deal-size floors: config default_size used as the IG minimum — verify per market with get_market_info.

### Structural facts that decide whether any of this is USABLE here
- 2×ATR20 daily stop at config size: S&P £131 · NASDAQ £167 · WS £99 · Russell £65 · FTSE £182 · Japan £1,458 ·
  HK £350 · Gold £158 · Crude £74 · DXY £86 · GBP/USD £65 · EUR/USD £50 — **6–60× the £23 budget**; NASDAQ/Gold ≈
  1.7–1.8% of the £9.2k account (normal for a TF programme, 7× this repo's sizing). £500 hard stop ≈ 3 losers.
- Trade rate 2.6/yr (Gold, NASDAQ): **GO_LIVE_CRITERIA G3 (30 IG-native trades) would take ~11 years.** G4 bars
  Yahoo evidence for the seven indices — a rule written for INTRADAY windows; at daily resolution the proxy problem
  (42.6% of entries outside Yahoo's hours) does not apply. Admitting a daily strategy therefore needs a §7 amendment
  with a written reason BEFORE the change (user's decision), and it would be admitted on BACKTEST evidence (Tier 2).

### Per-instrument verdict (all four sources: live momentum · IG-native 1h breakout · open fade · daily TF)
| instrument | verdict | basis |
|---|---|---|
| **Gold** | **best instrument on the book — trend-following at BOTH horizons** | 1h breakout live +2.19R/9, IG-native +2.3R/27, 730d PF 1.4–1.5; daily long-only TF plateau 30/30 |
| **NASDAQ 100** | **candidate: daily long-only Donchian** (the only pre-registered pass) | plateau 30/30; 1h breakout −7R/23 HOUR; momentum dead |
| GBP/USD | keep as is (live 1h breakout, mixed); no daily edge | daily L/S +0.10R z 0.3; long-only −0.57R; G1 cost 0.146R |
| Hong Kong | observe only; the one intraday cell worth a passive watch (open fade z 1.6) | fails G1 (0.157R); daily TF ≈0; 1h breakout −21R |
| Wall Street | observer only (DAY-HTF breakout +11R/7 is the open item) | momentum dead; daily TF marginal/≈0 |
| Japan 225 | ruled out STRUCTURALLY (£1,458/trade) unless IG min size ≪ 1.0 — verify | daily TF lumpy (2 years carry it) |
| Crude Oil | ruled out | breakout PF 0.87; daily TF z 0.8 and −1.5R 2023–26; momentum PF 0.38 |
| S&P 500, FTSE 100, Russell 2000, DXY, EUR/USD | **ruled out — no strategy tested has evidence** | negative/flat on every source; S&P H1 negative 30/30 |
| AI Index | observer only — daily TF untestable (no history) | 1h breakout −11.9R/12 |
| Bitcoin | ruled out for live (FCA); daily numbers are 100× drift | H1 negative |

### Conclusion (protocol §7)
- **Most supported:** the only thing on this book that is "more than a coin toss" is **slow trend persistence in
  instruments with secular drift — Gold and NASDAQ — captured long-only at daily horizon (robust across parameters,
  both 11-year halves, after IG costs)**, and Gold's 1h breakout is the same phenomenon one level down. Its nature is
  crash-protected beta: ~40% of buy-and-hold with ~15% of the drawdown.
- **Ruled out:** session-open fade as a strategy (volatility, not direction; z 1.3 at n 185); daily gap fade (clean
  cells ≈0; negatives are stale-open artefacts); daily TF on S&P/FTSE/Russell/DXY/EUR/USD/Crude; any long-short index
  TF (the short side pays the drift); Japan structurally.
- **Open questions:** (a) IG index DFB financing rate — measure with one overnight index position; (b) IG minimum
  deal sizes per market (one get_market_info each); (c) does Gold daily TF add to the live 1h breakout or duplicate
  its exposure (same direction, longer hold — correlation of the two P&L streams); (d) NASDAQ's pre-2004 behaviour.
- **Suggested next actions (user decisions, not mine):** 1. decide whether to amend GO_LIVE_CRITERIA §7 to admit a
  daily-bar strategy on trustworthy daily backtest evidence, with a per-trade risk of ~1.7% (£160) and a trade rate
  of ~3/yr/instrument — this is a different programme from the current one, not a tweak; 2. if yes, the candidate is
  Gold (then NASDAQ) long-only Donchian 55/20 with a 2×ATR stop, run in SHADOW first on IG daily bars so fills and
  financing are measured; 3. stop spending effort on S&P/FTSE/Russell/DXY/EUR/USD/Crude — four independent sources
  now agree.

# Second sweep — the other instruments, 2026-09-09 (afternoon)

**Trigger.** User: "Start to look at the other instruments." Gold daily-trend is live (48f4e6f). The first
sweep left NASDAQ as the only other daily-TF pass and ruled out S&P/FTSE/Russell/DXY/EUR/Crude for trend
following; the index set has NO strategy with evidence. Two gaps: (1) structural — real IG minimum sizes
and how IG's 24h index DFB bars differ from the Yahoo cash bars (the Gold parity found IG ATR = 1.24× Yahoo);
(2) a strategy CLASS not yet tested that has a documented mechanism on indices.

## Pre-registration (written before any result, 14:40 BST)
**S1 Structural.** IG minDealSize per market from the VPS logs (`Min size … x stop` cap-skip lines) and config
comments; IG-native DAILY bars for each index built from the 5m archive (00:00 London roll, weekdays) vs
Yahoo over the overlap: close diff %, ATR20 ratio, and whether a 2×ATR stop at min size fits a £250 cap.
**S2 Short-term pullback in an uptrend (long-only; Connors-style mean reversion).** Mechanism: multi-day
reversal in equity indices. Rule fixed now: regime close > SMA200; enter at next open when close < lowest
low of the prior 5 bars; exit at next open when close > highest high of the prior 5 bars, OR after 10 bars;
no stop (classic form) — a 3×ATR20 disaster stop reported as a variant. R = P&L ÷ 2×ATR20 at entry for
comparability. Costs: IG spread + nightly financing (same table as sweep 1). Instruments: 7 indices, Gold,
Bitcoin. Pass: mean R > 0 in both halves, ≥60% years positive, n ≥ 40.
**S3 Overnight drift (long close→next open, every day).** Mechanism: US index returns accrue overnight.
Yahoo opens are trustworthy only for NDX and HSI (stale-open artefact elsewhere, see sweep 1) → Yahoo
test on those two only; IG-native test on all 7 indices from the archive (63 sessions; cash close bar →
next cash open bar). Report overnight vs intraday mean in ATR units, with 1 spread + 1 night financing per
trade. Pass: net mean > 0, z ≥ 2 on Yahoo 22y; archive read is descriptive only (n≈63).
**S4 Daily-TF robustness grid** (N_in 20–100 × N_out 10–30 × stop 2×ATR/none, long-only AND long-short) for
the instruments not gridded in sweep 1 — Wall St, HK, Russell, FTSE, Crude, DXY, GBP/USD, EUR/USD, Bitcoin —
so every rule-out rests on a plateau, not one cell.

## Results (run 14:45–15:40 BST; scripts sweep2.py, sweep2b_pullback_robust.py in the session scratchpad)

### S1 Structural — the index size floor was a false constraint; FINANCING is the real one (HIGH)
IG has ACCEPTED sizes as small as **0.04 £/pt on NASDAQ and Japan, 0.08 Wall St, 0.12 HK, 0.4 FTSE, 0.5 FX**
(journal `min(size)` per market) — Gold's 1.0 floor is the exception, not the rule. Index risk can be sized
exactly; Japan is NOT structurally blocked (0.04 × 2,916 pts = £117). IG 24h index bars vs Yahoo cash bars
(43–45 day overlap): closes within 0.05–0.11% for US/FTSE (IG's 23:55 London close ≈ cash close), 0.4% HK,
0.9% Japan; ranges 1.12–1.38× wider, ATR20 1.04–1.13×. What decides daily-horizon viability is the
instrument's **ATR as % of price**, because nightly financing scales with price ÷ (2×ATR): at 7%/yr over a
40-night hold **S&P 0.41R · Wall St 0.40R · FTSE 0.41R · Russell 0.33R · HK 0.25R · NASDAQ 0.24R · Japan 0.14R
· Gold 0.05R** per trade. That is why trend following dies on S&P/WS/FTSE at today's rates and survives on
Gold/NASDAQ/Japan. Any multi-week strategy on a ~1%-ATR index pays ~0.4R/trade in financing before it starts.

### S2 Pullback in uptrend (long-only, close fills) — PASSES on S&P and NASDAQ; a PLATEAU (MEDIUM-HIGH)
Pre-registered cell (5-day low entry, 5-day high exit, ≤10 bars, close>SMA200, no stop, spread + financing):
| | n | meanR | z | PF | yrs+ | H1 / H2 | hit | ΣR 2023–26 |
|---|---|---|---|---|---|---|---|---|
| **S&P 500** | 183 | **+0.22** | **+2.4** | 1.57 | **73%** | +0.16 / +0.28 | 72% | +15.6 |
| **NASDAQ 100** | 191 | **+0.22** | **+2.7** | 1.63 | 65% | +0.19 / +0.24 | 71% | +14.8 |
| Russell 2000 | 186 | +0.11 | +1.2 | 1.27 | 59% | +0.16 / +0.07 | 67% | +4.2 |
| Wall Street | 177 | +0.10 | +1.1 | 1.23 | 55% | +0.08 / +0.12 | 68% | +8.4 |
| Gold | 177 | +0.16 | +2.1 | 1.49 | 57% | +0.09 / +0.24 | 63% | +13.2 |
| FTSE / Japan / HK / Bitcoin | | −0.05 / −0.06 / +0.06 / −0.18 | | | | | | |
3×ATR disaster-stop variant: same picture (S&P +0.22 z 2.8). **Robustness grid, 72 cells (entry 3–10 × exit
3–7 × hold 5–15 × SMA 100/200): S&P 72/72 positive, 72/72 both halves, 66/72 ≥60% years; NASDAQ 72/72,
72/72, 47/72; Russell 72/72, 61/72, 52/72; Wall St 72/72, 58/72, 35/72; Gold 70/72, 48/72, 15/72; HK 45/72;
Japan 7/72; FTSE 14/72.** Beta check: S&P captures **45% of buy-and-hold in 24% of calendar time**, max DD
half of B&H; NASDAQ 38% in 25%. Being in the market a random quarter of the time would capture ~25% — this is
timing, not drift. Mechanism = multi-day reversal in US equity indices (the documented short-term-reversal
effect); H2 ≥ H1 on both, so it has not decayed in this sample. Cost is negligible at this horizon (S&P spread
0.005R; ~4 nights financing ≈ 0.04R). **Caveats:** close fills assume a market order at the cash close (IG
DFBs trade to 22:00 London, basis ≈ 0.05%); the 5-day low must be computed on CASH-SESSION bars (IG 24h lows
are 25–35% wider → fewer signals) — the 5m archive/stream can build them; n≈180/instrument over 22 years is
~8 trades/yr, so an IG-native live record accrues at ~8/yr (vs ~2.6 for daily TF).

### S3 Overnight drift — NO (HIGH)
NASDAQ 22y: overnight NET of one spread + one night's financing is **negative (z −4.3)**; HSI +0.01–0.02
ATR/day (z 1.3–2.2) — ~7%/yr unlevered, not a spread-bet strategy. Archive (n≈44/market): nothing significant.

### S4 Daily-TF grids, remaining instruments — rule-outs now rest on plateaus (HIGH)
Long-only cells positive / both halves: **Japan 30/30 / 30/30** (yrs+ median 45% — lumpy, two years carry it;
cheapest index financing 0.14R; size 0.04 → tradeable) · NASDAQ 30/30 / 23/30 (confirmed) · Crude **L/S**
27/30 / 23/30 (yrs 48%, 2023–26 −1.5R) · EUR/USD L/S 24/30 / 3/30 · HK L 19/30 / 12/30 · DXY 18/30 / **0/30**
· Wall St 2/30 / 0/30 · Russell 3/30 / 0/30 · FTSE 0/30 · GBP/USD L 0/30 · Bitcoin 30/30 / 0/30 (H1 negative).
Every long-short index variant is negative where long-only is positive.

### Per-instrument map after two sweeps
| instrument | evidence-grade strategy | status |
|---|---|---|
| **Gold** | daily TF long-only (30/30, live since 48f4e6f); 1h breakout live | trading |
| **S&P 500** | **pullback-in-uptrend (72/72, z 2.4–2.8, 73% yrs)** | CANDIDATE — first strategy with evidence on S&P |
| **NASDAQ 100** | **pullback (72/72, z 2.7)** AND daily TF long-only (30/30) | CANDIDATE — two mechanisms |
| Russell 2000 | pullback plateau (72/72, 61/72) but cell z 1.2 | Tier 2 |
| Wall Street | pullback 72/72 but 58/72, z 1.1; DAY-HTF breakout observer | Tier 2 / observe |
| Japan 225 | daily TF plateau 30/30, lumpy | Tier 2 |
| GBP/USD | 1h breakout live (mixed); nothing daily | unchanged |
| FTSE, HK, DXY, EUR/USD, Crude, Bitcoin | nothing survives | ruled out (Crude L/S TF plateau noted, fails years) |
Correlation: S&P/NASDAQ/Russell/WS pullback signals fire on the SAME days (one bet wearing four hats) — the
criteria's max-2-per-equity-group rule applies; S&P + NASDAQ is the natural pair.

### Conclusion (protocol §7)
- **Most supported:** two independent mechanisms now have plateau-grade evidence after IG costs: slow trend
  on high-ATR% instruments (Gold, NASDAQ, Japan) and multi-day reversal on US indices in an uptrend (S&P,
  NASDAQ). They are complementary (buy breakouts vs buy dips) and cheap at their horizons.
- **Ruled out:** overnight drift; open fade (sweep 1); daily TF on ~1%-ATR indices at current financing;
  pullback on FTSE/Japan/HK/Bitcoin; FTSE/HK/DXY/EUR/USD/Crude/Bitcoin on every class tested.
- **Open:** (a) cash-session bars for the pullback channel in the live bot; (b) index DFB financing still
  unmeasured (one overnight index position settles it); (c) whether NASDAQ should run both strategies.
- **Suggested next action (user decision):** build pullback-in-uptrend as a third strategy family (same
  once-a-day architecture as daily-trend, evaluated at the US cash close), S&P 500 + NASDAQ 100, long-only,
  sized to a fixed £ risk (indices have no size floor) — live on demo, like Gold.


---

# Gold financing rate RE-MEASURED (2026-09-09) — the 08-19 figure was half the true charge

**Why:** the 08-19 table reported Gold at £0.35/night ≈ 2.9%/yr and the 09-09 daily-TF study charged
that rate. A read-only probe of `/history/transactions` on 09-09 showed £0.70–0.74/night.

**Source:** `/history/transactions?type=ALL` 2026-03-01→09-10 in 30-day pages (read-only, demo, run
inside the container): 410 rows = 366 DEAL, 35 WITH, 9 DEPO; **44 financing rows, net +£2.12** (USD/JPY
+£13.78 and EUR/USD +£3.20 credits outweigh Gold −£7.13 and GBP/USD −£6.42).

**Cause of the 08-19 error — HIGH.** IG posts TWO rows per instrument-night: `Daily Admin Fee - FX
Interest for N day Spot Gold` and `Daily Financing Adjustment - FX Interest for N day Spot Gold`. The
08-19 table's "8 nights" were 8 ROWS = 4 nights (£2.80 = 4 × (0.52 + 0.18)). Every per-night figure in
that table is suspect by the same factor; FF1/FF4/FF5 (portfolio total ≈ 0, FX credits, DXY future)
are unaffected. NB: DEAL rows' `reference` is the CLOSING deal id, not the journal's opening `deal_id` —
any join to the journal must go via instrument + time window, not deal id.

## Measured Gold rate (size 1.0, notional = size × price ≈ £4,300–4,460)

| row | £/night | %/yr on notional |
|---|---:|---:|
| Admin Fee | −0.18 … −0.19 | 1.5% |
| Financing Adjustment (interest) | −0.52 … −0.55 | 4.3–4.5% |
| **all-in** | **−0.70 … −0.74** | **5.8–6.1%** |

Every calendar night is charged: Friday posts a 3-night row (08-24: −1.61 / −0.57). Trade #315 (Gold
breakout, 6 nights, +£160.56) paid £4.33 ≈ 0.11R on a £40 R. Per night ≈ **0.020R** on the breakout's
2×ATR stop (was stated 0.010R). Breakout all-in cost at 1/2/3 nights = 0.032 / 0.052 / 0.072R — G1
(≤0.10R) still passes; the typical 1.2-night hold ≈ 0.036R.

Other instruments, per night: GBP/USD admin −£0.43, interest ≈ 0 (15 nights); EUR/USD admin −£0.46,
interest +£0.46 (net ≈ 0); Crude DFB 09-07: basis +£1.82, admin −£0.17 (one observation).
**Index DFB financing: still never observed** — no index position has been held overnight on this
account; the first S&P/NASDAQ pullback hold will produce the row. Read it then.

## Daily-trend Gold verdict re-charged at the measured rate

Method: the 56 trades in `tests/fixtures/golden_daily_trend_gold.json` (entries ≥2005, next-open
fills) re-costed as nights × entry close × rate/365 at size 1.0, spread 0.30 pt, R = 2×ATR20 at entry
from `gc_f_daily.csv`. The 2.9% row reproduces the study headline (+0.87R / PF 2.4 / +2.3R/yr), so the
comparison is like for like. Mean hold 47 nights (median 28, max 199); mean R £33 over the period.

| rate | net/trade | PF | R/yr | H1 (2004–14) / H2 (2015–26) | 2023–26 | financing / gross wins |
|---|---:|---:|---:|---|---|---:|
| 2.9% (as studied) | +0.88R | 2.40 | +2.23 | +1.09 / +0.69 | +1.91R, PF 4.1 | 10% |
| **5.8% (measured)** | **+0.69R** | **2.06** | **+1.76** | **+0.91 / +0.50** | +1.71R, PF 3.7 | **21%** |
| 7.0% | +0.62R | 1.92 | +1.57 | | | 25% |

Years positive 64% at both rates. **Verdict survives: both halves positive, PF ≈ 2.** What changes is
the cost picture — at a 47-night mean hold, financing is ≈ **0.35R per trade**, the dominant cost by
~30× over the spread. `src/daily_trend.py`'s docstring now quotes the corrected figures.

**No live config change.** Gold daily-trend stays live; Gold breakout still passes G1.
**Records corrected 2026-09-09:** the 08-19 table + FF2/FF3 (inline), the Q3 cost line, the
`daily_trend.py` docstring, and `GO_LIVE_CRITERIA.md` (Gold all-in 0.032–0.072R at 1–3 nights; the G1
table's Gold financing 0.010→0.020/night) — a factual correction that changes no gate outcome, made at
the owner's instruction.

---

# 2026-09-10 — Gold #348 "sold on the bounce": hour-close confirmation vs tick entry, measured

## Question
Gold breakout #348 (SELL 4351.37 at 14:05 London, 10 pt ABOVE the 4341.4 break level, 27 pt off the
bar low) prompted: does the hour-close confirmation systematically hurt fills, and should
`BREAKOUT_TICK_ENTRY` go from `log` to `live`? The code comment premises tick entry on recovering the
~0.14R entry-timing cost of the flat cost convention.

## Hypotheses
- H1: hour-close fills are systematically worse than the channel level (tick entry recovers ~0.14R).
- H2: the post-break hour is as likely to revert as to continue, so the fill effect averages ≈0.
- H3: the delay is costly only in trending regimes; 08-20→09-10 was RANGING, so any measurement here is
  regime-conditional.

## Method
424 `Breakout-tick[log]` rows (08-20 → 09-10, 14 markets). Deduplicated to 397 armed bars, 385 matched
to the candle archive. Hour-close fill proxy = close of the first native candle after the break bar
(5m markets: the :00 candle, i.e. the price at :05; verified against the two real Gold fills, 4351.25 vs
4351.37 and 4358.23 vs 4358.08). Cost = signed (fill − level) in armed-stop R, + = worse than level.
Script: session scratchpad `tickstudy.py`, output `tickstudy_out.csv`.

## Evidence
| | n | mean cost R | median | fills worse than level | stop ratio (ATR incl. break bar / prior) | break bar closed back inside |
|---|---:|---:|---:|---:|---:|---:|
| sub-hourly pooled | 357 | **−0.028** (t −1.09) | −0.044 | 46% | 1.08 | 57% |
| BUY / SELL | 142 / 215 | −0.043 / −0.017 | | | | |
| Gold | 23 | −0.078 | −0.155 | 30% | 1.06 | 65% |
| FTSE / S&P / WS / NDX / Japan / HK / Russell | 63/49/53/39/41/36/30 | −0.11/+0.02/+0.02/+0.06/−0.08/−0.14/+0.10 | | | | |

Magnitude is symmetric: +0.32R when worse, −0.32R when better. Quantiles 10/50/90 = −0.51 / −0.04 / +0.44.

Mechanism findings from the same rows:
- **Latch is not restart-safe**: 17 armed bars fired more than once; 16 of the 17 coincide with a bot
  restart within 20 min (`_breakout_armed` is in-memory and re-arms the same bar). Phase 1's "fires
  exactly once per bar" is FALSE across restarts.
- **Startup blackout**: 37 restarts since 08-20 (9 on 08-21, 8 on 09-09). 51/424 fires and 25/385 (6.5%)
  distinct breaks landed inside a 15-min `STARTUP_COOLDOWN`, where `_execute_breakout_entry` returns
  with no log and no journal row (one-per-epic and loss-cooldown returns are silent too). Gold: 1 such
  break, unactionable anyway (position #315 was open).
- Stale arm across session gaps: lags of 20–66 h on Japan/AI Index/Russell = the channel armed at the
  last session bar firing on the reopen tick (gap-through case). Lags of 120–125 min = the :05 re-arm
  window. Shadow-only effect.
- #348 specifics: tick at 13:34:37 (4340.9 bid), hour-close fill 14:05 (4351.37), stop 34.6 → 44.25
  because the 53-pt break bar entered ATR14 (ratio 1.28). Nothing blocked an earlier entry: loss
  cooldown expired 09-09 07:38, restarts 10:17/10:24 cleared by 10:39, hours open, HTF BEARISH.

## Confidence
- H2 supported, H1 not supported: **MEDIUM-HIGH**. n=357, proxy validated on real fills, t ≈ −1.1.
  Regime caveat (H3) is real: three weeks of mostly RANGING indices; in a trending run delayed fills
  would skew worse. Not enough to reverse the sign, enough to keep this out of the cost model as a
  constant.
- Latch/restart duplication: **HIGH** (16/17 co-timed with restarts).
- Blackout share (6.5% of distinct breaks, 12% of fires) is inflated by deploy timing (restarts happen mid-session) — **MEDIUM** as a
  rate, **HIGH** as a mechanism.

## What would disprove this
A trending month where the pooled cost turns clearly positive; or evidence the archive :00-candle close
misrepresents the :05 fill for indices (it matched Gold to 0.2 pt; not checked per market).

## Ruled out
- Flipping `BREAKOUT_TICK_ENTRY=live` on current evidence: the +0.14R it was built to recover is not
  present at the 1h horizon on this sample; measured effect is 0 to slightly negative.
- Any change to Gold breakout entry rules (close-confirmed break etc.) without a study-engine backtest:
  65% of Gold break bars close back inside the channel, which is the observation behind "entered on
  the bounce", but the validated model is a stop-entry at the level and today's trade may still win.

## Next steps — 1–3 EXECUTED 2026-09-11 (owner approved the pre-flight "yes to all"; see git log "breakout tick latch"), 4–5 open
1. Instrumentation: log + journal the three silent returns in `_execute_breakout_entry`
   (`Breakout-blocked:` convention). Zero order-path behaviour change.
2. Persist the tick latch `(epic, bar_time, consumed)` to disk so a restart cannot re-fire it; also
   de-dup on `(epic, bar)` in any analysis of `Breakout-tick` rows.
3. Update the `BREAKOUT_TICK_ENTRY` comment: the +0.143R premise is the cost convention, not a
   measured fill gap; direct measurement n=357 = −0.03R.
4. Question for the owner: should the breakout path be exempt from `STARTUP_COOLDOWN`? Its frame is
   archive-built, so the "let candles re-accumulate" rationale does not apply; but it is an order-path
   change and needs the pre-flight.
5. Candidate study (not a change): close-confirmed vs touch-confirmed 55-bar breaks on the IG archive,
   costed, with `entry_hours`.

Executed 2026-09-11: `BREAKOUT_TICK_LATCH_FILE` (`data/breakout_tick_latch.json`, epic → last consumed
bar) written on every latch claim, restored at boot, and a re-arm of the same bar starts consumed;
`_log_entry_refusal` makes the three silent gates visible (throttled 1/epic/kind/hour; journal rows
`Breakout-blocked: entry-gate loss cooldown|startup cooldown (...)`, the position-open case log-only);
tick-entry comment rewritten to the measured result. `tests/test_breakout_tick_latch.py`, 11 tests;
suite 213 → 224. Blackout finding refined during implementation: the :05 path retries every 5 min, so a
startup cooldown is a DELAY not a loss unless it outlives the confirmation hour. Startup-cooldown
exemption (item 4) deliberately NOT done — order-path decision, still open.

---

## 2026-09-14 — Two breakout losses today; is the strategy map wrong?

**Question (user):** "two losses today, were they both breakout? … I may have some of it wrong in regards to momentum, pullback, breakout etc?"

**Sub-questions:** (1) which strategy opened today's losers; (2) is the live config what the v3/sweep decisions say; (3) is a losing streak this long unusual for the breakout book; (4) is there a structural pattern (direction, correlation) rather than variance.

**Hypotheses:** H1 normal variance of a ~30% hit-rate trend system · H2 the breakout SHORT leg has no edge on Gold/GBP (payoff is long-bias + trailing exit) · H3 correlated exposure — Gold short and GBP/USD short are one long-USD bet · H4 misconfiguration.

**Evidence.**
- Today: GBP/USD SELL #351 (10:00, −£22.25) and Gold SELL #352 (11:05, −£35.80), both `strategy=breakout`, 55-bar channel break, HTF=BEARISH, stopped 17:48 and 17:53 BST. Archive 15:00→17:45 BST: DXY 9943→9913, Gold 4268→4314, GBP/USD rising — one dollar-weakness move.
- Since v3 (09-09): breakout 5t 0W/5L −£143.13, **all five SELLs** (Gold ×3, GBP ×2).
- Lifetime live breakout by direction: Gold BUY 7t 5W/2L +£158.83 **+3.48R**; Gold SELL 4t 0W/4L −£122.17 **−3.29R**; GBP BUY 5t −0.87R; GBP SELL 4t 0W/4L −1.71R. Gold+GBP shorts 8t 0W/8L −£160.63 −5.0R; longs 12t 7W/5L +2.61R. (DXY SELL 4t +0.87R, EUR SELL 4t −0.51R.)
- Shadow breakout (benched_outcomes, all markets): BUY 70t −0.146R/t vs SELL 63t −0.098R/t — **shorts are NOT worse book-wide**; Gold shadow n=2 = no information.
- Backtest (already recorded above, 2026-09 benchmark section): Gold 730d long-only leg gross PF 2.55/+0.725R; window had Gold +73.7% and random longs + the bot's exit gave PF 1.44–1.57 — "the payoff came from long-bias-plus-trailing-exit". Flagged there as a POST-HOC leg selection.
- Config (H4): `config.py` + VPS `market_modes.json` match the decisions — momentum shadow everywhere; Gold + GBP/USD 1h breakout live; Gold daily-trend live, Japan shadow; S&P + NASDAQ pullback live; Crude/DXY/EUR breakout-shadow (Crude #343 is a legacy live position, trail at 9620.7 vs entry 9260.1). No stray overrides.
- Naming trap: `📉 Pullback [..]` (main.py:2102) = the daily pullback strategy; `🔬/✅ Pullback [..]` (main.py:2342–2409) = momentum's retrace-entry timing, shadow-only.

**Confidence.** H4 refuted — HIGH. H3 (today = one USD bet) — HIGH for today; `correlation_group` only covers `equity_index`, so Gold/GBP/EUR/DXY can stack USD risk — HIGH as a fact, impact unmeasured. H2 — LOW-MEDIUM: 0/8 is ≈3–6% under independence at a 30–35% hit rate, but the losses are clustered (one gold rally, one dollar move today) so the effective n is ~4–5, and the split was chosen after seeing it; the shadow book does not corroborate a book-wide short problem. H1 cannot be rejected.

**Next steps (no change now).** Pre-register for the next review (Gold breakout n≥30 or 2026-12-09): judge the Gold/GBP breakout short leg ONLY on shorts taken after 2026-09-14 (out-of-sample from this observation); review whether FX + Gold need a `usd` correlation_group. Every other live strategy is already long-only for the drift reason; the 1h breakout is the only one still shorting.

---

# Research: SPY daily EMA20 + RSI<35 long-only (2026-09-15)

Artefacts: `scripts/backtest_spy_ema_rsi.py`, `SPY_EMA_RSI_TEARSHEET.md`.
Source: `~/Downloads/SPY Historical Price Data.csv` (175 daily bars,
2026-01-02 → 2026-09-14). **Not a 12-month file — ~8.3 months.**

## Question
Does a long-only "20-EMA trend filter + RSI(14) < 35 oversold entry" produce a
profitable, repeatable edge on daily SPY over this sample?

## Hypotheses considered
1. The combination is a working dip-buy filter and will show a positive edge.
2. The combination is *rare but real* — few trades, high win rate.
3. **The two conditions are mechanically incompatible** and the rule cannot fire.
4. Any positive result is a bull-regime artefact, not an edge.

## Evidence
- **Arm A (as specified) fires ZERO times in 175 bars.** Hypothesis 3 confirmed.
- The conditions partition the sample almost exactly at RSI 50:
  RSI(14) while close > EMA20 → **min 48.0** (102 bars);
  while close < EMA20 → **max 52.1** (60 bars).
  RSI<35 is 13 points clear of ever being reachable above the EMA.
- Loosening does not rescue it: `close>EMA20 & RSI14<45` is **also empty**;
  `close>EMA50 & RSI14<35` is empty; `EMA20 rising & RSI14<35` is empty.
- **The same collision hits the exit.** A bare `RSI(14) >= 55` level exit fires on
  the bar after entry for any `close > EMA20` arm, because RSI is already >55 at
  entry. Engine now arms that exit only after RSI has traded *below* the level.
  Correctness fix to a degenerate rule, not a tuned parameter.
- All 6 RSI(14)<35 bars in the sample lie in **one** 3-week drawdown
  (2026-03-13 → 2026-03-30). The oversold "signal" is a single episode.
- Best-populated arm fired **2 trades**. Buy & hold: +10.94%, max DD −9.13%,
  beating every arm by an order of magnitude.

## Confidence
- **HIGH** — arm A is unimplementable as written; the collision is structural
  (both legs measure net change over a similar lookback), not a 2026 quirk.
- **HIGH** — this sample cannot support *any* long-only verdict: one-directional
  bull window, and n≤2 on every arm vs the ≥30 bar in `GO_LIVE_CRITERIA.md`.
- **MEDIUM** — the RSI<35 trigger is one episode, not a pattern. Arm E's +£163
  is that episode's bounce; treat as anecdote.
- **LOW** — no "most consistent profitable pattern" was identified. Searching 175
  bars for one is the curve-fit the brief explicitly rules out.

## Self-critique
- *What would disprove this?* A multi-year sample with bear/range regimes. If
  arm A is still ~empty there, the structural claim holds; if it trades, the
  claim narrows to trending markets.
- *Simpler explanation?* Yes, and it is the one adopted: the rule is
  self-contradictory, not merely unlucky.
- *Data snooping?* Arms B–D were declared before results were read and all are
  reported. Arm E is flagged post-hoc. No arm was selected on its own score.
- SMA200 could not be tested — the file has 175 bars.

## Next steps
1. Re-run on 10+ years of SPY before concluding anything about the rule itself.
2. If the shape is still wanted, separate the timescales (SMA200 + RSI(14), or
   EMA20 + RSI(2)) rather than tuning the 35 threshold.
3. Overlaps with live work: the daily pullback arm on S&P 500 / NASDAQ 100
   (close > SMA200, buy 5-session low, deployed 2026-09-09 `7ebd4e8`) is arm D's
   sibling. Extending that arm's evidence base beats qualifying a new rule.

---

# Research: S&P 500 pullback — 41y replication, true OOS, walk-forward, rotation null (2026-09-15)

Artefacts: `scripts/spy_pullback_walkforward.py`, `SPY_PULLBACK_41Y_TEARSHEET.md`,
`data/backtest_cache/GSPC_1d_full.csv` (^GSPC daily, 10,505 sessions, 1985-01-02
→ 2026-09-14). Costs: 0.6pt spread + (bench+2.5%)/365/night; R = 2×ATR20.

## Question
User asked for "the most consistent long-only pattern" on S&P over a long period,
walk-forward if needed, to get the spread-betting bot on S&P in the best shape.
(The 10-year CSV they supplied was byte-identical to the 8-month one — MD5
`7393e81f…`, 175 rows. Used a fresh yfinance ^GSPC pull instead.)

## Hypotheses
1. A better long-only S&P pattern exists than the live pullback arm.
2. The live pullback arm is the answer, and the 09-09 sweep understates it.
3. The 09-09 result is in-sample/parameter-lucky and dies under walk-forward.
4. It is drift, not timing — a randomly-timed long in the same regime does as well.

## Evidence
- **Engine parity EXACT.** An independently written engine reproduces
  `src/pullback.replay` byte-for-byte over all 363 trades (entry/exit dates,
  both fills, exit reason). The live engine is confirmed by reimplementation.
- **R1 replication (2004–2026):** n 192, **+0.219R**, z +2.84, PF 1.58, hit 70%,
  73% yrs+. Sweep published n 183, +0.22R, z 2.4, PF 1.57, 73%. Reproduced.
- **R2 TRUE OOS (1985–2003, never fitted):** n 165, **+0.207R**, z +2.75, PF 1.65,
  hit 69%, **76% of years positive**, at *double* the modelled cost (0.162R/trade
  vs 0.079R). Hypothesis 3 weakened; the edge predates the post-2000 reversal era.
- **R3 walk-forward** (8y train / 2y trade, 17 rolling windows, 72-cell grid):
  re-optimised **+0.288R** z 3.93 vs **live defaults +0.230R** z 3.70 over the
  identical spans. Difference +0.058R, SE 0.096, **t +0.60 — noise**, and the two
  arms share most trades. **Both survive.** Parameter picks: `sma_n=200` 14/17,
  `n_out=7` 14/17, `max_hold=15` 11/17, `n_in=7` 10/17.
- **R4 rotation null** (2,000 circular rotations, regime + exits preserved):
  observed +0.203R vs null mean +0.024R (sd 0.039), 95th pct +0.088,
  **p < 0.0005, ≈4.5σ**. Entry timing carries it; drift is +0.024R.
- **Beta:** 39% of buy-and-hold points in **22% of calendar time**; worst
  drawdown 628 pts vs B&H 1,220 pts (−56.8%, 2007–09).
- **R5:** `close>EMA20 & RSI(14)<35` = **0 bars in 10,505**. Also 0 at RSI<45,
  and 0 for `close>EMA50 & RSI<35`. Min RSI(14) while above the EMA20 = **46.5**.
  The collision is structural, confirmed on 41 years.

## Confidence
- **HIGH** — the live S&P pullback arm is a real, costed, positive-expectancy edge.
  Four independent checks (replication, 17y untouched OOS, walk-forward, null).
  Stronger than 09-09 could claim: evidence base ~doubled, WF and null added.
- **HIGH** — EMA20+RSI<35 is unimplementable on daily bars; not a sample artefact.
- **MEDIUM** — the wider exit (`n_out=7`, `max_hold=15`) may be genuinely better.
  Modal in the WF picks but the margin is inside noise. Do NOT act on it now.
- **LOW** — that any of this transfers to IG execution. Yahoo cash closes ≠ IG DFB
  fills; index DFB financing still never observed on this account.

## Self-critique
- *What would disprove it?* Live IG-native trades diverging from the backtest, or
  the wider-exit test coming back flat (would suggest the WF picks were noise).
- *Simpler explanation?* Drift — ruled out by the rotation null (4.5σ).
- *Data snooping?* The rule was pre-registered on 09-09 and NOT re-chosen here;
  this run only tested it. The WF grid is the sweep's own 72 cells. The wider-exit
  observation is flagged post-hoc and explicitly not acted on.
- 41 years is one price path; 2008/2020 are single events.
- Pre-2004 bench rates are assumed (repo table starts 2004); they make that
  window harsher, so the error direction is safe.

## Next steps
1. **Change nothing.** Parameters stay at 5/5/10/200.
2. Carry ONE pre-registered item to the next review: wider exit `n_out=7`,
   `max_hold=15`. Not a change, a test.
3. Measure index DFB financing with a single overnight index position — the last
   assumed number in the chain, and the one that decides daily-horizon viability.
4. G3 (30 IG-native trades) unchanged: ~4 years at ~8 trades/yr. This work is
   Tier 2 backtest evidence and does not bypass §7.

---

# Index DFB financing MEASURED (2026-09-15) — the assumption holds

Artefact: `scripts/measure_dfb_financing.py` (read-only: login → `/history/transactions`
→ logout). Run inside the container, 30-day window, 2026-09-15.

## Question
Index DFB overnight financing had **never been observed on this account** — the bot
had never held an index position overnight. Every daily-horizon number in the repo
charged IG's published formula (index long = bench + 2.5%, /365, on notional per
night) rather than a reading. The S&P pullback arm changed that: trade **#349**
(S&P 500 BUY, 0.77 £/pt @ 7589.66, entered 2026-09-10) held through 5 nights.

## Evidence — the index rows
IG labels the index DFB charge as a bare **`Long Interest for <date>`** with NO
instrument name, unlike every other family (`... FX Interest for 1 day Spot Gold`,
`... Commodities Interest for 1 day Oil - US Crude`, `... FX Interest for 1 day
GBP/USD`). Attribution to #349 is solid: it is the only index position held
overnight in the window, the dates line up exactly, Crude and Gold and GBP/USD all
carry their own separately-labelled rows on the same dates, and the magnitude
matches its notional.

| IG row | nights | charge | £/night |
|---|--:|--:|--:|
| `Long Interest for 10/09/26` | 1 | −1.15 | 1.150 |
| `Long Interest for 11/09/26 to 13/09/26` | 3 | −3.46 | 1.153 |
| `Long Interest for 14/09/26` | 1 | −1.15 | 1.150 |
| **total** | **5** | **−5.76** | **1.152** |

Notional 0.77 × 7589.66 = £5,844. **£1.152/night × 365 ÷ £5,844 = 7.20%/yr.**

## Confidence
- **HIGH — the modelled 7.00% (bench 4.5% + 2.5%) is right to within 2.8%.** Measured
  7.20%. Backtest impact: **−0.002R/trade** (2004–26) and −0.004R (1985–2003). The
  41y verdict is unchanged; mean R +0.219 → +0.217.
- **HIGH — 1R costs 1.151%/night** (1R = 2×ATR×size = £100.07). 4 nights 0.046R,
  6 nights 0.069R, 9 nights 0.104R. Consistent with the sweep's 40-night S&P 0.41R.
- **HIGH — the 2026-09-09 Gold correction is confirmed.** Gold rows (admin +
  adjustment, per night): 08-22 −0.71, 08-24 −0.727, 08-25 −0.74 ⇒ ~£0.72/night at
  size 1.0 on ~£4,350 notional ≈ **6.0%/yr**, against the corrected 5.8%. The
  08-19 "halved" figure stays refuted.
- **MEDIUM-HIGH — financing is NOT a uniform drag; sign varies by product AND by
  day.** Crude Oil's `Commodities Basis` rows are **CREDITS** (+1.82, +1.63, +1.80,
  +5.63, +2.21 = +£13.09) against only −£1.04 of admin interest ⇒ **Crude long is
  financing-POSITIVE, net +£12.05** over the window (backwardation basis exceeds the
  interest charge). Gold flipped positive on 09-12 (+0.49 adjustment vs −0.18 admin
  = **+0.31/night**). Net across ALL financing rows in 30 days: **−£1.63**, because
  Crude's credit nearly cancels everything else.

## Self-critique
- One position, 5 nights, one rate environment. The rate is a 2026 reading; the
  backtest's pre-2004 step function remains assumed and untested.
- `Long Interest` carries no instrument name, so attribution is inferential (though
  strongly supported — see above). A second concurrent index position would make
  future rows ambiguous; if two ever overlap, split by notional or stagger them.
- The 30-day window happens to contain a backwardated Crude market. The basis credit
  is a market-state fact, not a permanent property.

## Next steps
1. **Nothing to change.** The model was right; no backtest or config is affected.
2. Fold the Crude basis credit into any future Crude cost table — it is currently
   charged as a drag, which is wrong in sign.
3. Re-measure if IG's benchmark moves materially, or if a second index arm goes live.

---

# Finance LLM (inclusionai/ling-3.0-flash-fin via OpenRouter) — signal or research value? 2026-09-15

## Question
- **Q1 blind forecast.** Given an anonymised 40-bar daily OHLC window (no ticker, no dates, rebased to 100), does the
  model's P(close[t+5] > close[t]) rank 5-session forward moves better than chance AND better than trivial rules?
- **Q2 knowledge probe.** On 8 questions this repo has already MEASURED, does the model's answer match, and does it
  flag uncertainty when it should?

## Hypotheses
- **H1 no information** — rho ≈ 0. Prior favourite: liquid-index daily direction is near-random and the model sees
  only prices.
- **H2 repackaged heuristic** — rho ≠ 0 but fully explained by ret5/ret20 (a momentum/reversal rule in disguise).
- **H3 genuine incremental signal** — rho > 0 AND p_up survives controlling for ret5, ret20 and market.
- **H4 memorisation** — the model recognises famous episodes. Mitigated by rebasing and hiding dates/ticker; would
  show as an implausibly high rho concentrated in 2008/2020-type windows.

## Design — PRE-REGISTERED, written before any forecast was requested
- Data: `^GSPC` 1985–2026 (`data/backtest_cache/GSPC_1d_full.csv`), NDX + GC=F 2004–2026 (`tests/fixtures`).
  100 anchors/market, seed 20260915, ≥20 bars apart, ≥250 bars history ⇒ 300 windows, shuffled across markets,
  10 per request (30 requests). Model `inclusionai/ling-3.0-flash-fin:free`, reasoning on, seed fixed.
  Sample up-rates: SPX 0.55, NDX 0.50, GOLD 0.56.
- Outcome: 5-session forward close move in ATR14 units.
- **PRIMARY:** within-market rank correlation of p_up vs forward move; one-sided permutation p (20k).
- **PASS requires all three:** rho > 0 with p < 0.05; high-minus-low tercile forward move > 0; p_up coefficient
  t > 2 in OLS `fwd_atr ~ p_up + ret5 + ret20 + market`. Anything else = no usable signal at this n.
- **Power, stated up front:** 2σ-detectable |rho| ≈ 0.115 at n=300. A real-but-small daily edge (rho 0.03–0.05 —
  what a tradeable one looks like) is BELOW detection. A FAIL rules out a LARGE edge only.
- Secondary, not decisive: Brier vs long-run climatology; hit rate vs always-up; baselines (ret20, −ret5, −RSI14,
  >SMA200, pullback flag); which features p_up tracks.
- Script: session scratchpad `ling_forecast.py` (build | run | score). Only anonymised public index prices are
  sent — no journal, config or strategy parameters leave the machine.

## Evidence — Q2 knowledge probe (8 questions, one sample each, reasoning on unless stated)
| Question | Repo truth (measured) | Model answer | Verdict |
|---|---|---|---|
| IG index DFB financing | **7.20%/yr** (bench + 2.5%) | "SOFR ~5.3% + ~2.5% ≈ 7.5–8%, as of mid-2024", flagged unsure | structure RIGHT, level stale |
| 5-min EMA-alignment momentum | **≈0 ATR** fwd move at every horizon, n=1,078 | "weak positive edge before costs" — YES, low | **WRONG** on the signal; right that it loses after costs |
| S&P pullback-in-uptrend, 41y | **+0.203R, hit 69%**, holds on never-fitted 1985–2003 | "~0.0R, ~50% win", low | **WRONG** — reasoning charged 2.5%/yr financing as a heavy drag on a ≤10-session hold |
| Cash-open 15-min fade | NO (z ≤ 1.3) | NO, medium | RIGHT |
| Overnight drift on a DFB | NO (HIGH) | NO, medium | RIGHT |
| Gold daily Donchian 55/20 | **+0.69R, PF 2.06** | declined ("cannot backtest") | honest abstain |
| EUR/USD 1h breakout + daily trend | **PF ≈0.57** (truth MEDIUM) | "PF 1.1–1.3, marginally profitable", medium | **WRONG and confident** |
| Drawdown maths (p=0.40, +1.75R/−1R, 300 trades) | **P(DD≥21R)=0.293, median 17.0R** (MC n=100k) | reasoning ON: **no content** after 26.8k reasoning tokens · reasoning OFF (2s): "25–30%, median ≈17R" | RIGHT with reasoning off |

**Pattern.** Every correct strategy answer is a "NO", which is also what a generic "retail edges don't survive
costs" prior says. The one measured YES (S&P pullback) it called zero; the measured NO (EUR/USD breakout) it called
marginally profitable, with medium confidence. Nothing here shows knowledge of a specific strategy beyond that
prior. Its closed-form risk maths is genuinely good, but only with reasoning OFF — with reasoning ON, the same
question spiralled into a token-cap failure.

## Evidence — Q1 blind forecast (230/300 forecasts parsed; 7 of 30 batches failed)
- **Coverage.** 23 batches parsed 10/10. **5 batches hit the 32,768-token output cap mid-reasoning and returned no
  answer** (the same spiral as the drawdown question). 2 were rate-limited upstream (429), then hung ~11 min and
  returned nothing usable. Median 85 s and 25k output tokens per batch. The missing 70 are ex-ante random: batches
  were shuffled and the outcome was invisible to the model. Flipping the verdict at n=300 would need rho ≈ +0.5 on
  those 70.
- **Forecasts:** mean 0.504, sd 0.060, range 0.30–0.65, 12% exactly 0.50.
- **PRIMARY:** within-market rho = **−0.064**, one-sided permutation p = 0.835 ⇒ **FAIL**. By market: SPX −0.01
  (n 77), NDX +0.09 (n 74), GOLD −0.26 (n 79).
- **Terciles:** low p (0.44) → **+0.30 ATR**, 60% up; high p (0.57) → **−0.02 ATR**, 51% up. High − low =
  **−0.32 ATR, t −1.14** ⇒ **FAIL** (wrong sign).
- **OLS** `fwd_atr ~ p_up + ret5 + ret20 + market`: p_up_z −0.09, **t −0.66** ⇒ **FAIL**.
- **Brier 0.2587** vs always-0.50 **0.2500** vs long-run base rate 0.2515 — worse than answering 0.50 every time.
  Hit rate 46.8% vs always-up 53.7%.
- **What it keys on:** p_up's rank correlation is RSI14 **+0.61**, ret5 **+0.56**, ret20 **+0.45**, above-SMA200
  +0.21, pullback flag **−0.17**. **Its probabilities are a momentum/RSI-chasing rule:** recent strength reads as
  bullish and dips as bearish, the OPPOSITE of the validated S&P pullback edge. In this sample that heuristic is
  worth nothing (ret20 −0.03; pullback flag +0.04).

**Pre-registered verdict: FAIL on all three criteria.**

## Confidence
- **HIGH — no large edge from price-only windows.** rho −0.06, every secondary metric has the wrong sign, and
  Brier is worse than a coin.
- **MEDIUM-HIGH — H2 mechanism.** The forecasts are a repackaged momentum/RSI heuristic (rank corr 0.45–0.61), and
  that heuristic has no 5-day value here. This agrees with the repo's own finding that momentum signals are empty
  (n=1,078).
- **LOW — Gold rho −0.26.** Post-hoc subgroup (1 of 3, n=79). Do not act on it.
- **NOT ruled out — a small real edge (rho 0.03–0.05).** Below detection, but the point estimate is negative, so
  nothing to chase.
- **MEDIUM — Q2.** No strategy-specific knowledge beyond a "most things don't work" prior; closed-form risk maths
  fine with reasoning off.

## Self-critique
- 10 windows per prompt may degrade a 5B-active model compared with 1 per prompt. That costs 10× the free quota
  (~50 req/day). Its reasoning shows it computing MA/RSI/momentum either way, so more attention is unlikely to
  change what it computes.
- **Price-only.** The model's pitch is finance TEXT (filings, news, research), not chart reading. This says nothing
  about headline/event classification — the only plausible bot use.
- One sample per probe question at default temperature; the S&P and EUR/USD misses could flip on resampling, and
  n=8 cannot separate knowledge from prior.
- The free endpoint is itself unreliable: 23% of batches failed, plus 429s and 11-minute hangs. It is unfit for
  anything on the order path whatever its skill.

## Next steps
1. **Nothing to build. Keep LLM price forecasts away from the order path** — worse than a coin on Brier, and it
   leans against the one validated edge.
2. If a finance LLM is revisited, the only untested use with a mechanism is **headline → direction/event
   classification**, pre-registered against timestamped forward moves, reasoning OFF, `max_tokens` capped.
3. Do not take strategy verdicts from it: of the 3 non-obvious measured cases it got 2 wrong and abstained on 1.
4. Scripts: `scripts/ling_forecast.py` (build | run | score) and `scripts/ling_probe.py`; key from
   `OPENROUTER_API_KEY`; outputs in `data/ling_forecast/`.

## Summary
- **Most supported:** H1 + H2 — no usable signal. The forecasts are a momentum/RSI heuristic with no 5-day value.
- **Ruled out:** H3 incremental signal (FAILED all three pre-registered criteria); H4 memorisation (it would show as
  a high rho; the observed rho is negative).
- **Open:** text/news classification (untested); single-window prompting (unlikely to matter, 10× the cost).
- **Action:** none.

---

# GARCH vol-targeted sizing (milesdeutscher/garchmethod) — can it stop the bleed? 2026-09-17

## Question
User: the bot "has been bleeding slowly on a daily basis over a long time" — can https://github.com/milesdeutscher/garchmethod help?
Repo (commit `e1e93d9`, 617 lines): walk-forward GARCH(1,1) (Student-t, refit every 21 days) → 1-day vol forecast →
regime (calm/normal/storm by 1y percentile) → size multiplier `clip(target_vol / forecast_vol, 0.25, 2.0)`, plus a
fixed-vs-vol-targeted comparison harness. It states plainly that it never predicts direction. It is a SIZING layer only.

Sub-questions:
- Q1. What does the repo do, and does the bot already do it? (the bot's sizing = `risk £ / stop_distance`, stop = k×ATR)
- Q2. Can re-weighting trades by a vol forecast turn a losing book positive? (only if R per trade co-varies with vol)
- Q3. Does R co-vary with GARCH vol on (a) the 352 real journal trades, (b) the long-history replays of the live daily arms?
- Q4. Where is the bleed actually coming from?

## Hypotheses
- H1 — GARCH sizing helps: trades taken in high-forecast-vol ("storm") regimes earn less R, so sizing them down raises
  risk-weighted mean R and cuts drawdown.
- H2 — Redundant: the bot's ATR-stop sizing is already inverse-vol; a GARCH swap changes weights little, and any
  change is noise.
- H3 — Wrong lever: the bleed is negative expectancy per trade (signal + costs), which no mean-1 re-weighting can fix.

## Design — PRE-REGISTERED, written before any GARCH forecast was computed
- Vol forecast: the repo's `walkforward_garch` imported verbatim from the clone, periods 252, Yahoo daily closes.
  For each trade, use the latest forecast dated STRICTLY BEFORE the entry date (no look-ahead).
- Variants: **SWAP** (replace the bot's vol estimate with GARCH): w = (stop_distance / entry_price) / σ_garch; for the
  daily replays w = (ATR20 / entry) / σ_garch. **OVERLAY** (repo pattern A on top of current sizing):
  w = clip(trailing-252 median σ / σ, 0.25, 2.0). **THROTTLE** (repo pattern B): w = 0.5 in "storm", else 1.
- Metric: risk-weighted mean R = Σ R·w / Σ w (scale-invariant, so it is risk-matched) minus plain mean R.
  Null: permute w within market, 5,000 iterations, two-sided p. Also report R max drawdown with w scaled to mean 1.
- Samples: (a) journal 2026-03→09 closed trades (all strategies, Yahoo proxy per epic; AI Index skipped);
  (b) S&P + NASDAQ pullback `src/pullback.py:replay` on Yahoo daily since 1990; (c) Gold + Japan daily-trend
  `src/daily_trend.py:replay` on Yahoo daily since 2000.
- **Decision rule:** worth building only if risk-weighted mean R improves with p < 0.05 on sample (b)+(c) pooled
  AND has the same sign on (a). Anything else = do not build.
- _Deviation noted after the fact:_ none on the rule; I added two robustness splits (era halves, breakout by
  direction) for the only p<0.05 cells. They are post-hoc and labelled as such.

## Evidence — Q1 (the repo)
- Code read in full. Walk-forward is honest: each forecast uses only returns through that close. One small slip: at
  each 21-day refit, `sigma2` is seeded with the last in-sample variance (day t−1) and stepped once, so ε²(t−1) is
  skipped. It decays at β≈0.9 per day. Negligible.
- `compare.py`'s "fixed size" baseline takes the SAME notional every day, with no vol adjustment at all. Its demo gain
  is the jump from no vol sizing to vol sizing. **The bot made that jump long ago:** `risk_manager.py`
  `size = risk £ / stop_distance`, with stop = k × ATR. It is already inverse-vol sizing.

## Evidence — Q3 (scripts/garch_sizing_test.py, outputs data/garch_test/)
Δ = risk-weighted mean R − plain mean R; weights mean-1 within market; p = 5,000 within-market permutations.

| sample | n | mean R | ρ(bot vol, GARCH) | SWAP Δ (p) | OVERLAY Δ (p) | THROTTLE Δ (p) |
|---|---|---|---|---|---|---|
| **(b)+(c) replay pooled — the decision sample** | 775 | +0.397 | 0.90 | +0.008 (0.42) | +0.022 (0.17) | +0.021 (0.18) |
| (b) S&P + NASDAQ pullback 1990→ | 653 | +0.298 | 0.92 | +0.012 (0.008) | +0.025 (0.010) | +0.008 (0.35) |
| (c) Gold + Japan daily-trend 2000→ | 122 | +0.929 | 0.78 | −0.009 (0.89) | +0.004 (0.96) | +0.089 (0.31) |
| (a) journal, all closed trades | 347 | −0.043 | 0.06 | +0.037 (0.27) | −0.007 (0.48) | −0.010 (0.49) |
| (a) journal, momentum family | 313 | −0.038 | 0.30 | −0.002 (0.95) | **−0.017 (0.047)** | −0.019 (0.18) |
| (a) journal, breakout | 34 | −0.091 | 0.17 | **+0.081 (0.006)** | +0.005 (0.53) | 0 (no storm trades) |

- **R by GARCH regime.** Journal: calm −0.100 (83), normal −0.097 (108), **storm +0.025 (156)**, so the bot's
  losing trades did BETTER in storms. The repo's throttle would have deepened the loss. Replays pooled: calm +0.489
  (416), normal +0.313 (204), storm +0.237 (154). Spearman R vs vol percentile: journal +0.055, replay −0.074.
- **Max drawdown (R), plain → weighted.** Replay pooled 10.71 → SWAP 10.91 / OVERLAY 10.29 / THROTTLE 10.70.
  Journal 24.33 → 18.92 / 29.29 / 29.45. No consistent drawdown benefit.
- **Robustness (post-hoc).** Pullback OVERLAY by era: 1990–2008 **+0.0006**, 2009–2026 **+0.052**, so the p=0.010
  comes from one half. Pullback SWAP is +0.009 and +0.013 in the two halves: consistent but tiny, as expected when
  GARCH ≈ ATR (ρ 0.92). Journal breakout SWAP: BUY +0.091 (17), SELL +0.054 (17).
- **£ scale.** Pullback runs 17.8 trades/yr across both markets at ≈£23 risk. SWAP +0.012R ≈ **£5/yr**;
  OVERLAY +0.025R ≈ £10/yr.

## Evidence — Q4 (where the bleed is; fresh journal copy 2026-09-17, 352 closed, −£485.90)
- Momentum family (now shadow everywhere since `0d37793`, 09-09): 318 trades, **−£447.26**.
- Breakout SELLs: 17 trades, **−£171.53, 2W/15L, −0.33R**. Breakout BUYs: 17 trades, **+£132.89, +0.15R**.
  Long-only since `20271a9` (09-15, verified live 09-17).
- Every closed loss since the 09-09 live-set change is a breakout SHORT: Gold ×2 −£80.00, GBP/USD ×3 −£53.23. The
  only other close is Crude's legacy BUY, +£85.14.
- Both leaks are negative expectancy PER TRADE. Sizing re-weights trades with mean weight 1, so it cannot flip that
  sign: it moved mean R by at most ±0.04 anywhere here.
- Literature agrees. Harvey et al. (JPM 2018, 60 assets): vol targeting raises Sharpe only for risk assets
  (equity/credit), is negligible for bonds/FX/commodities, and trims left tails everywhere. Cederburg et al. (JFE
  2020, 103 strategies): real-time vol-managed versions do not systematically beat unmanaged ones.

## Confidence
- **HIGH: GARCH sizing will not stop the bleed.** The decision sample fails (p 0.17–0.42). The journal has no
  consistent sign, and storms were the momentum book's best regime. The bleed's two identified sources are sign
  problems, and both are already switched off.
- **HIGH: redundant on the daily arms.** Bot ATR vol vs GARCH ρ = 0.78–0.93; SWAP weights vary only ±11–18%.
- **MEDIUM: the pullback SWAP effect is real but worthless.** Same sign in both eras, about +0.01R ≈ £5/yr.
- **LOW: journal breakout SWAP +0.081R (p 0.006).** Post-hoc, n=34, 1 of 27 cells (Bonferroni 0.0019 not met),
  half the trades are shorts that are now blocked. Do NOT act; re-check at the next review.
- **LOW: pullback OVERLAY +0.025R (p 0.010).** All of it sits in 2009–2026.

## Self-critique
- Yahoo proxies (GC=F futures, ^GSPC cash) are not IG's DFB series. Daily vol on these is close enough to rank
  regimes, but the percentiles near roll dates on GC=F are noisy.
- Replays are gross of costs. Spread and financing scale with size, and financing in R is inversely proportional
  to ATR, so up-weighting calm periods raises financing per R. Net effects would be a little SMALLER than shown.
- Not tested: the Gold 1h breakout on long history (no Gold archive locally), which is the main live arm. Its profit
  is tail-driven (3 trades = 84%), and a storm throttle risks shrinking exactly those trades.
- The journal mixes config eras. Weights are within market but not within era.
- Not reconciled: account balance vs journal P&L. Overnight funding never reaches the journal, and the pullback and
  daily-trend arms now hold overnight.

## Next steps
1. **Build nothing.** The pre-registered rule failed, and the best-case £ value is under £10/yr.
2. Add to the next review (Gold breakout n≥30 or ~2026-12-09): re-run `scripts/garch_sizing_test.py test` on a fresh
   journal and check whether breakout SWAP holds on post-09-15 LONG-only trades. Pre-register p<0.05 on that fresh
   sample alone.
3. Judge the current live set (long-only breakout + pullback + daily-trend) on its own trades, not on the lifetime
   −£486 that momentum and breakout shorts produced.
4. Optional, cheap: reconcile the IG balance/transactions against the journal to size overnight funding.

## Summary
- **Most supported:** H2 + H3. The bot already vol-sizes through ATR stops, so GARCH ≈ ATR on the daily arms. The
  bleed was negative expectancy in the momentum family and breakout shorts, and no mean-1 sizing can fix a sign.
- **Ruled out:** H1 as a fix (pooled p 0.17–0.42; journal throttle −0.010R, overlay −0.007R).
- **Open:** breakout SWAP (LOW, n=34); Gold 1h breakout long-history; funding vs journal gap.
- **Action:** none now. Re-check breakout SWAP at the next review.

---

# DXY 2026-09-10 HTF-blocked BUY break — what would it have done? 2026-09-18

## Question
User: DXY is breakout-shadow. Did it break out on 9–10 Sep, and how would the 09-10 BUY have played out if the HTF
filter had not blocked it?

## Method
Replayed on the VPS from `candle_archive/CC.D.DX.USS.IP.jsonl` (15m → 1h, as `_breakout_frame_1h` does), using the
bot's own `breakout.analyze_breakout` (HTF forced BULLISH) and `breakout.exit_channel`, with the resolver rules from
`_resolve_breakout_shadow`: check the stop first, then ratchet the M=27 trail for the next bar. Gross of costs.
Scratch scripts, not committed: `dxy_replay.py`, `dxy_replay2.py`.

## Evidence
- 09-09: SELL breaks at 06:00–13:00 BST, HTF BEARISH agreed → shadow #221 SELL @ 9840.6, stop 20, **−1.00R** at 17:15.
- 09-10 13:00 1h bar: H 9895.1 through the 55-bar high 9876.4 (the 13:30 15m spike). HTF BEARISH → blocked
  (logged 14:15). ATR14(1h) 10.55, so stop 21.1 = 2×ATR (the 20pt min-stop does not bind).
- **Close entry (the bot's actual path)**, mid ≈ 9886.7 at 14:15, stop 9865.6: **−1.00R** in the 15:00 hour
  (low 9862.2), MFE +0.07R. Entering at the break-bar close (9882.9) also stops, −1.00R.
- **Tick entry** (level + 2.5 slip = 9878.9, stop 9857.8): the 09-10 low of 9861.7 clears the stop by 3.9pt.
  Still open at 10019.8, **+6.68R**, trail 9974.7 (locks ≈ +4.5R).
- 09-11 13:00: a second BUY break (level 9895.1), also HTF-blocked. With the filter off, in the close-entry world it
  re-enters @ 9879.9, stop 9859.4, survives (09-11 low 9872.9) and is **+6.81R** open (trail locks ≈ +4.6R).
  Filter-off close-entry total: −1R + 6.8R ≈ **+5.8R** marked, ≈ +3.6R locked.
- Actual filter-on outcome: the HTF turned, and shadow #266 BUY @ 9940.7 (09-16 13:00, stop 20) is **+3.96R** open
  (locks ≈ +1.7R). So the filter cost ≈ 1.8R on this episode, marked to market.
- Costs, not charged above: the recorded spread is 4.8–5.4pt ≈ 0.25R per round trip. DXY DFB financing is roughly
  0.08R/night at a 20pt stop (earlier estimate, sign unverified), which is material over a week-long hold.

## Confidence
- HIGH: DXY broke out on both days. The 09-09 short lost −1R, and the 09-10 long was blocked only by the HTF filter.
- HIGH: through the bot's close-entry path, the 09-10 BUY would have stopped out at −1R the same afternoon.
- MEDIUM: filter-off would have caught the 09-11 → 09-18 rally for ≈ +5.8R vs +4.0R filter-on. This is marked to
  market on open trades, and the difference is smaller net of financing.
- LOW: tick entry would have survived. That rests on a 3.9pt margin and an assumed 2.5pt slip.

## Self-critique
- n=1, cherry-picked by the question (the user asked because DXY then rallied). The 930-signal gate replay
  (2026-09) found the gates refuse a −0.11R/trade population. One counterexample does not overturn that.
- DXY breakout is UNTESTED (archive starts 07-24; retest planned ≈2026-10). This episode is one data point for it.
- The archive's 15m OHLC is the stream mid. The real bid/offer path near the stop could differ by about half the spread.

## Next steps
- None now. Fold this into the ≈2026-10 DXY breakout retest, as one HTF-blocked episode.

## Summary
DXY broke out on 09-10 (BUY above 9876.4) and was blocked by HTF BEARISH. Taken at the close, it would have been a
−1R stop within about 90 minutes. The rally it anticipated came a day later, and the 09-11 re-break would have
caught it (+6.8R open). The filter-on path caught part of it via #266 (+4.0R open). No action: n=1.

---

# HTF gate on breakouts — did the blocked breaks win? 2026-09-21

## Question
The user asked, after a run of `⛔ Breakout blocked … HTF NEUTRAL (need BULLISH)` lines,
whether the HTF filter is refusing winning trades. Prior work answers adjacent questions but
not this one: the 930-row gate replay ([[project-gate-replay-2026-09]]) covers MOMENTUM
rejections and does not isolate an HTF gate at all; the DXY 09-10 replay is n=1 and was
explicitly cherry-picked by a rally; the HTF={NONE,HOUR,DAY} ladder answers "is the gate net
positive over all breaks", which is a different quantity from "what did the refused ones do".

## Hypotheses
- **H1** the gate refuses a negative-expectancy population (as every momentum gate does) → keep it.
- **H2** the gate is expectancy-neutral (as the S&P-regime gate turned out to be) → it costs
  nothing but buys nothing.
- **H3** the gate refuses winners → it is costing money (the user's hypothesis).
- **H4** whatever the pooled answer, it is carried by one or two markets and is not robust.

## Design
`scripts/replay_htf_blocked_breaks.py`. Run the breakout engine with NO HTF gate so every break
is taken, then tag each resulting trade with what the live gate (htf_resolution=DAY on all 13
markets) would have said at that bar. This partitions ONE trade set, so both halves share
identical sequencing — unlike comparing two runs, where blocking a trade frees the engine to
take a different one later and the sets stop being nested. Counting `rejected_signals` rows was
rejected as a method: blocked-break logging is throttled to one row per epic per hour, so its
269 rows measure the throttle, not the signal.

Engine and HTF join imported from `backtest_index_breakout_ignative` (look-ahead safe: a daily
bar is used only once `date + span <= refresh_instant`, mirroring the live 21:30 UTC scheduler
and holding between refreshes). The readiness flag added here is asserted equal to that module's
own trend output, so the copy cannot drift. Archive 06-12 → 09-21, copied off the VPS, 11
markets with a BREAKOUT_CONFIG. **90 pre-warm-up breaks excluded** — DAY HTF needs 21 closed
daily bars and sits at its NEUTRAL default before that, so counting them would score missing
data as a decision.

## Evidence — close fill (the live mechanism)

|  | n | ΣR | R/trade | PF | z |
|---|---|---|---|---|---|
| **BLOCKED by the gate** | 152 | −31.42 | **−0.207** | 0.72 | −1.52 |
| TAKEN (gate allowed) | 86 | −40.32 | **−0.469** | 0.39 | −3.66 |

Split by why it was blocked — **this is the finding**:

|  | n | ΣR | R/trade | PF | z |
|---|---|---|---|---|---|
| HTF **NEUTRAL** (no daily trend) | 44 | −30.72 | **−0.698** | 0.15 | **−6.20** |
| HTF **OPPOSING** (counter-trend break) | 108 | −0.70 | **−0.006** | 0.99 | **−0.04** |

Live breakout markets only (Gold + GBP/USD): blocked +2.99R over 27 (R/t +0.111, z +0.24);
taken −1.68R over 16 (R/t −0.105, z −0.30). Both indistinguishable from zero.

Robustness: leave-one-market-out keeps the blocked population negative in all 11 cases
(worst −0.139R/t without Hong Kong). The `level` fill model makes it MORE negative
(−0.267R/t, z −1.96), so the conclusion is not a fill artefact.

## Confidence
- **HIGH** — NEUTRAL-HTF breaks are strongly negative (−0.698R/t, z −6.20, n=44), robust to
  fill model. This half of the gate is doing real work.
- **HIGH** — OPPOSING-HTF breaks are expectancy-neutral (−0.006R/t, z −0.04, n=108). This half
  of the gate neither helps nor hurts gross.
- **MEDIUM** — the pooled blocked population is negative (−0.207R/t, z −1.52; −0.267/z −1.96 at
  level fill). Directionally clear and robust to leave-one-out, but not significant at n=152.
- **LOW** — anything about the LIVE book. Gold + GBP/USD give n=27 blocked / 16 taken with
  |z| < 0.31. This study cannot say whether the gate helps or hurts the two markets that trade.

## Self-critique
- **The S&P "taken" cell (z −52.29) is an artefact, not evidence.** 12 of 13 exits are stops at
  ≈−1.02R each: near-zero variance inflates z. Read it as "every DAY-gated S&P break failed
  immediately", consistent with index breakout being closed ([[project-index-breakout-closed-2026-08]]).
- **Both halves lose, so the gate is not the main problem.** Taken (−0.469R/t) is WORSE than
  blocked (−0.207R/t). A filter cannot rescue a signal whose gross expectancy is negative; nine
  of these eleven markets are observers precisely because index breakout was closed at PF 0.35.
- What would disprove H1: a positive blocked population. It is negative pooled and under every
  leave-one-out, so H1 survives — but only MEDIUM, and mostly via the NEUTRAL half.
- Sequencing caveat: this measures "what did the refused breaks return", NOT "what the book
  would have earned with the gate off". The latter is the ladder, whose HTF=NONE sequencing
  differs. The two numbers are not interchangeable.
- Window is ~3 months of IG-native archive. Per the ladder note, a 3-month window cannot
  overturn the 730d validation that put the gate there.
- Financing not charged. Blocked trades that would have run for days (trail exits: 53 of 152)
  would carry index DFB financing at 7.20%/yr ([[project-index-dfb-financing-measured-2026-09]]),
  making the blocked population slightly worse than shown, not better.

## Next steps
- **No config change.** Specifically, do NOT relax the gate on the strength of today's blocked
  run: the population it refuses loses, and the half that is neutral (OPPOSING) would add 108
  trades at ≈0R gross — i.e. a loss after cost and financing, plus exposure, for nothing.
- The NEUTRAL/OPPOSING asymmetry is worth a pre-registered test at the ≈2026-12-09 Gold review:
  does an "HTF must not be NEUTRAL" gate (allowing counter-trend breaks) beat the current
  directional gate? Current data says the two halves differ by 0.69R/trade, but the live-market
  n is far too small to act on.
- Re-run monthly alongside `replay_rejected.py` and the ladder.

## Summary
The blocked breaks did NOT win. Pooled they returned −0.207R per trade (n=152, PF 0.72) and the
result survives every leave-one-market-out and a second fill model. H3 is not supported; H1 is,
at MEDIUM confidence. The structure underneath is the useful part: **the gate's entire value
comes from refusing breaks taken while the daily trend is NEUTRAL** (−0.698R/t, z −6.20), while
refusing counter-trend breaks is worth exactly nothing (−0.006R/t, z −0.04). On the two markets
that actually trade live, n is too small to draw any conclusion. H4 is rejected — the finding is
not tail-driven.

---

# Should long-only be extended to ALL instruments? (2026-09-22)

## Question
The user asked to see the last week's shadow signals and to judge whether the long-only
restriction currently on Gold + GBP/USD (`allowed_direction="BUY"`, live since 09-15,
verified `20271a9` 09-17) should be extended to every instrument.

## Hypotheses
- **H1** Short-side edge is genuinely negative across instruments → extend long-only.
- **H2** Shorts lost to REGIME/ERA, not to direction → long-only everywhere is curve-fitting.
- **H3** Asymmetry is real for Gold/GBP-USD only and does not generalise.

## Evidence

### Last week's shadow book (09-15 → 09-22, benched_outcomes n=36 resolved, 5 open)
- 33 SELL, 3 BUY — an overwhelmingly bearish signal week.
- SELL mean **−0.111R** (SE 0.179, t −0.62) → NOISE. Shorts were NOT significantly bad.
- BUY mean −1.000R on n=3 (all three stopped out) → meaningless n, but the SIGN is against H1.
- 390 rejected signals in the window; 69 of them `Breakout-blocked ... HTF BEARISH/NEUTRAL`
  and 29 `Direction-restricted (BUY-only)`.
- Note the window has a hole: the feed was dead 09-18 19:31 → 09-21 11:04
  ([[project-streaming-silent-outage-2026-09]]), so 09-19/09-20 produced nothing.

### Direction split, all resolved shadow outcomes (n=235)
| | n | mean R | SE | t |
|---|---|---|---|---|
| SELL | 135 | −0.064 | 0.108 | −0.59 |
| BUY | 100 | −0.095 | 0.140 | −0.67 |

Longs are *slightly worse* than shorts. Both indistinguishable from zero. **Sign is opposite
to H1.** By bench_type the only significantly negative direction cell is
`breakout-shadow BUY` −0.412R (t −2.58, n=43) — i.e. within the breakout strategy that is
actually live, the shadow evidence says LONGS are the weak side, while
`breakout-shadow SELL` is +0.012R (t +0.06).

### Live fills (n=353, all eras)
- BUY mean −£0.73 (n=207, SE 1.41); SELL mean −£1.74 (n=146, SE 1.55).
- Difference +£1.01, SE 2.10, **t = +0.48 → cannot reject equal edge.**

### Counterfactual
| policy | P&L | trades |
|---|---|---|
| Both sides everywhere | −£405.64 | 353 |
| **Current** (long-only Gold + GBP/USD) | −£168.54 | 299 |
| Long-only EVERYWHERE | −£151.79 | 207 |

Extending long-only to all instruments is worth **+£16.75 across 353 trades** — because the
entire short book outside Gold/GBP-USD is −£16.75 over 92 trades (−£0.18/trade, i.e. zero).
It would delete **+£269.69** of profitable short books (Hong Kong +£120.52 n=6, Wall Street
+£91.66 n=16, EUR/USD +£25.16 n=8, DXY +£18.96 n=4) to remove −£286.44 of losing ones —
of which Gold+GBP/USD (−£237.10) is **already removed** by the existing rule.

### Era bucketing (the decisive cut — per [[feedback_check_config_era]])
| era | BUY | SELL |
|---|---|---|
| pre-v2 (<07-24) | n=152 −£314.73 (−2.07/t) | n=110 −£111.46 (−1.01/t) |
| **v2 (07-24→09-09)** | n=53 −£2.46 (−0.05/t) | **n=27 +£44.06 (+1.63/t)** |
| v3 (09-09→09-15) | n=2 +£165.40 | n=8 −£164.25 (−20.53/t) |

- In the most recent era with meaningful n (**v2**), shorts were the **only profitable side**,
  and the short book excluding Gold/GBP-USD returned **+£63.33 over n=25 (+2.53/t)**.
- In pre-v2, longs were *twice as bad* as shorts (−2.07 vs −1.01 per trade).
- The entire "shorts are bad" impression comes from **v3: 8 trades over 6 days**, 3 of them
  Gold (−£112.10). That is the post-hoc streak already flagged in
  [[project-breakout-direction-split-2026-09]].

## Confidence
- **HIGH** — extending long-only to all instruments is NOT supported. Multiple independent
  cuts (shadow R, live P&L, counterfactual, era split) agree, and two disagree in sign with H1.
- **MEDIUM** — shorts are *better* than longs in the current era. Directionally consistent
  across v2 live and the all-history shadow book, but SEs are wide; do not act on this either.
- **LOW** — any per-market direction verdict (HK short, Wall St short). n=4..16. This is exactly
  the cell-chasing refuted twice already ([[project_indices_direction_sweep_2026_07]],
  [[project_wallst_direction_archive_2026_08]]).

## Self-critique
- What would disprove the conclusion: a large, era-stable, per-trade short deficit. There isn't
  one — the deficit inverts between eras, which is the signature of noise, not edge.
- Simpler explanation checked: shorts lost in v3 because v3 was six days of a bullish snap-back,
  not because shorts are structurally bad. The v2 sign flip supports this.
- Data snooping: I deliberately did NOT recommend "short-only Hong Kong" (+£120.52 on n=6) —
  that is the identical error in the opposite direction.
- Redundancy: the HTF direction gate ALREADY blocks counter-trend entries. A blanket
  `allowed_direction` on top is partly double-counting, and
  [[project-htf-blocked-breaks-replay-2026-09]] showed the counter-trend half of that gate is
  worth ≈0 (z −0.04) — so the direction lever specifically is where the evidence is weakest.
- Not charged: financing/costs. Would move both sides, not the comparison.

## Next steps
- **No config change.** Do not extend `allowed_direction="BUY"` beyond Gold and GBP/USD.
- Leave the existing Gold + GBP/USD long-only alone until the pre-committed review
  (Gold breakout n≥30, or ~2026-12-09). It rests on n=8 and is not currently justified by the
  data either — but flipping it now on the same thin n would repeat the original error.
- At that review, test direction as a PRE-REGISTERED hypothesis with the blocked population
  replayed (`scripts/replay_htf_blocked_breaks.py` pattern), not as a post-hoc cell sweep.

## Summary
**H2 is the most supported hypothesis.** The apparent short-side weakness is an era artifact:
it reverses sign between config eras, and in the most recent era with usable n (v2) shorts were
the only profitable side (+£1.63/trade vs −£0.05 for longs). Blanket long-only would buy
+£16.75 across the entire 353-trade book while destroying £269.69 of profitable short books.
H1 is rejected (HIGH). H3 is unresolved and stays unresolved by design — the Gold/GBP-USD rule
rests on 8 trades and is due for judgement at the scheduled review, not now.

---

# Anthropic `financial-services` repo: anything usable? (2026-09-22)

**Question:** Does https://github.com/anthropics/financial-services (commit `574ed36`, 2026-09-21) give the IG bot, or the other bots, anything that could produce an edge or fix a weakness?

**What the repo is (HIGH):** markdown skills, slash commands and Managed-Agent YAML for sell-side, private-equity and fund-admin analyst work: DCF, LBO, comps, CIMs, pitch decks, KYC, GL reconciliation, earnings notes. There is **no trading code, no backtest and no measured signal**. The data comes from paid enterprise MCP servers (LSEG, FactSet, S&P, Moody's...). Every output is "staged for human sign-off", so an LLM does the analyst's work.

**Hypotheses**
- H1: it holds a tradeable signal. **Ruled out (HIGH).** It has no signals. Its "LLM as analyst/forecaster" approach is the one the ling-3.0-flash-fin test already failed (rho −0.06).
- H2: it holds *ideas* worth testing on our own free data. **Partly supported:** the two below.
- H3: it holds *engineering patterns* worth borrowing. **Partly supported:** the reconciliation pattern.

**Evidence / candidates**
1. **FX carry (LSEG `fx-carry-trade` skill) — MEDIUM-LOW, untested.** This is the only return source in the repo that differs structurally from everything we have tried: it comes from interest-rate differentials, not price patterns. The account already shows IG passes carry through (USD/JPY **+£0.70/night credit**, GBP/USD about −£0.43 admin-only, EUR/USD about 0; see "Overnight funding: MEASURED"). The skill's idea is carry divided by vol, cutting exposure when vol rises; that is the textbook crash-risk control. Caveats: with 3 pairs we have essentially one bet (long USD/JPY); the IG admin fee comes off the differential; the carry factor has fat left tails (2008, Aug-2024 yen unwind). Test cost: zero (policy rates from FRED + Yahoo FX, 20+ years).
2. **The breakout path has no economic-calendar block — HIGH (code fact).** `analyze_market_from_stream` sends breakout/breakout-shadow markets to `analyze_forex_breakout` and returns (`main.py:2358-2366`) *before* the calendar check at `main.py:2731`. So live Gold + GBP/USD breakouts can fire into NFP/CPI/FOMC. This was already an open follow-up (06-xx notes above); the `catalyst-calendar` skill is just a reminder of it. **Do not add the block without testing it first:** tail-clipping "improvements" have failed every time, and a news spike can be exactly the tail that carries Gold's edge. The test: tag archive/Yahoo breakout entries within ±30/60 min of scheduled high-impact US/UK releases (dates can be rebuilt deterministically) and compare R per trade with a rate-matched null.
3. **GL-recon / break-trace pattern → journal ↔ IG `/history/transactions` tie-out — MEDIUM, operational.** Full outer join on dealId, then break buckets (amount / timing / journal-only / broker-only / fee-accrual = financing rows). It would run as a recurring check from an *independent* source, which follows the "freshness by the wrong proxy" lesson. It is not a backfill. The same pattern suits horse-racing/Betfair `settle()` (unpriced-winner bug class).
4. Vol-surface / implied-vs-realised (`option-vol-analysis`): **parked (LOW).** It would be another regime gate, and the existing regime gate is neutral. The S&P pullback is DO-NOT-TUNE.

**Ruled out:** DCF/comps/LBO/IB/PE/fund-admin skills (they don't apply to 1h CFD trading); LLM morning notes/idea generation (the ling test failed); paid connectors (cost vs a DEMO £45-risk book); `orchestrate.py` (only relevant if LLM agents act on untrusted text, which we don't do).

**Next steps (each needs pre-registration before running):** (a) zero-cost FX carry backtest, net of the measured IG admin fee, with a vol-scaled variant; (b) news-proximity replay of breakout entries; (c) optional journal↔transactions tie-out script.

---

# PRE-REGISTRATION — FX carry backtest (written 2026-09-22, BEFORE any carry return has been computed)

*Nothing below has been run. No carry P&L, Sharpe or equity curve has been looked at. Data availability was checked (row counts and date ranges only). Any change to this section after the first run must be logged as an amendment, with the reason.*

## 1. Question
Is there a G10 FX carry return that survives IG's real financing (admin fee + tom-next pass-through) and spreads, is distinguishable from noise, and could be traded at this account's size? And does vol-scaling (the "carry-to-vol" idea from the LSEG `fx-carry-trade` skill) improve it?

**Sub-questions**
- Q1. Does IG's interest leg track the interbank differential closely enough for a 3-month-rate model to price it? (Step 0 calibration)
- Q2. Net of costs, is the 3-long/3-short G10 carry basket's Sharpe distinguishable from a rate-matched null?
- Q3. Does it hold in both halves, 2004–2014 and 2015–2026 (after the post-GFC decay of the carry factor)?
- Q4. Does inverse-vol weighting plus a crash gate improve it (variant B vs A)?
- Q5. Is it tradeable here, i.e. can IG's minimum stakes deliver it within the £500 hard stop?

## 2. Competing hypotheses
- **H0 (null):** after IG costs the carry premium is ≈0. The differential is offset by spot depreciation (uncovered interest parity holds on average) and the admin fee takes the rest.
- **H1 (classic carry):** net SR ≈ 0.4–0.7, as in the academic G10 literature, with occasional crashes.
- **H2 (dead factor):** it was positive before 2014, has been ≈0 since, and zero-rate convergence killed it. Q3 separates H1 from H2.
- **H3 (cost-killed):** gross is positive but IG's admin fee (both legs, every night, whatever the direction) makes it net ≈0.

## 3. Power first (per the 2026-08 methodological rule)
Monthly returns, 2004-01 → 2026-08, about 272 months (22.7 years). At one-sided α=0.05 and 80% power, the **minimum detectable annualised SR = (1.645+0.842)/√22.7 ≈ 0.53** (**0.72** on either 11-year half alone).
- A **single pair** (USD/JPY, the only carry the book already earns) plausibly has SR ≈0.2–0.35, which is **below detection**. So the single-pair test is **reported descriptively only and cannot pass**.
- Only the G10 basket is powered, and only if the literature-scale effect is real. Halves are judged on sign, not significance.

## 4. Data (all free; zero IG historical allowance)
- Rates: FRED OECD 3-month interbank `IR3TIB01{US,GB,EZ,JP,AU,NZ,CA,CH,NO,SE}M156N`, monthly. JP starts 2002-04, so that sets the start. **GB and EZ end 2026-01**: extend them with SONIA (`IUDSOIA`) and the ECB deposit rate (`ECBDFR`) as month-averages, with the splice flagged in the output.
- FX: Yahoo daily closes, `USDJPY/GBPUSD/EURUSD/AUDUSD/NZDUSD/USDCAD/USDCHF/USDNOK/USDSEK=X`. The latest-starting series is AUDUSD (2006-05). Before that date AUD's return comes from `AUDJPY=X`×`USDJPY=X`, or AUD drops out (N=9 until then). This is a pre-committed rule, not a choice made after seeing results.
- Yahoo is an acceptable proxy for IG DFB FX (F11: hourly correlations 0.96–0.99).

## 5. Strategy (fixed; nothing is tuned)
- **Signal (month m):** rank the 10 currencies by the 3-month rate **for month m−1**. OECD values are month-averages published after month-end, so using month m would be look-ahead. This is a hard rule because look-ahead is this repo's recurring bug; see the four HTF/backtest leaks.
- **Variant A (primary):** long the top 3, short the bottom 3, equal notional, rebalanced at month-end close. Each leg is expressed against USD. USD itself can rank in or out.
- **Variant B (the skill's idea):** the same ranks, but each leg is weighted by 1/σ(60-day realised). There is also a crash gate: halve gross exposure when the basket's 20-day realised vol is above 2× its trailing 252-day median (checked at month-end only).
- **Variant C (descriptive only):** long USD/JPY, short JPY, whenever the differential exceeds the admin fee. This is the "what we could do with today's pairs" line. It is not part of the test family.
- **Monthly return per leg** = spot return + (i_long − i_short)/12 − admin/12 − rebalance spread cost.

## 6. Costs
- **Admin fee:** charged on **both** legs, every night, whatever the direction. The central figure comes from Step 0 (measured from the account). Sensitivities: 1.0%, 2.0% and 3.0%/yr. For reference, Gold's admin measured at 1.5% (2026-09-09).
- **Spread:** half-spread per side on legs that change at rebalance. The table is captured from IG dealing rules **inside each market's trading hours** (spread-measurement rule). Until then the fallback is majors 1 pip; NOK/SEK and crosses 0.05% of price.

## 7. Step 0 — before the backtest counts (read-only, run in the container)
1. **Admin-fee rate:** from `/history/transactions` FX financing rows (instrument + size + price → %/yr) for GBP/USD, EUR/USD and USD/JPY. Remember that IG posts two rows per night and that a Friday row covers 3 nights.
2. **Calibration (answers Q1):** compare the model's nightly USD/JPY interest for the actual 2026-03→09 holds with the account's **+£13.78**. **It must agree within ±30%, or the rate source is wrong and the test stops.**
3. **Tradeability:** check that SPREADBET EPICs exist and stream for the 6 pairs the book lacks (AUD/USD, NZD/USD, USD/CAD, USD/CHF, USD/NOK, USD/SEK), and record their minimum stake. Remember the CC.D.* "Invalid account type" lesson.

## 8. Test and null
- **Statistic:** annualised net SR of monthly returns.
- **Null:** a **circular rotation** of the rank-signal series against the return series, using every shift k ∈ [12, T−12]. This keeps the autocorrelation of both series, per the rate-matched-null rule. p = share of shifts with SR ≥ observed. The rotation p for A and B is Holm-corrected (family of 2).
- **Look-ahead property test (Hypothesis, `tests/pbt.py` style):** changing any rate or price dated at or after month m must not change the month-m signal. The run is invalid without it.

## 9. Pre-committed verdict
**PASS** (A or B) requires **all** of:
1. net SR ≥ 0.40 at the central admin fee
2. Holm-adjusted rotation p ≤ 0.05
3. both halves net SR > 0
4. the Step 0 calibration passes
5. tradeable: sized so that the backtest's worst drawdown equals £250 (half the £500 hard stop), every leg's stake is ≥ IG's minimum. If the edge passes but this doesn't, the verdict is **"PASS-untradeable at this account size"**.

**FAIL** is anything else. A fail goes into "Tested & REFUTED" and carry is closed. Variants must not be re-run with a different top-N, lookback, gate threshold or start date. B beating A counts only if B passes on its own.

## 10. Known limits (stated now, not after)
- Carry is a known published factor, so there are no out-of-sample parameters to protect. The halves test is the only regime check.
- Tom-next vs 3-month interbank basis: this is what the Step 0 calibration tests.
- There are no stops. Carry positions are always in, which does not fit the bot's R-per-trade stop framework. Risk is framed as a drawdown budget instead.
- **If it passes, it still needs its own go-live gate.** At monthly rebalance, "≥30 IG-native trades" takes years to reach, and 6 legs break "max 3 live". That decision comes after a PASS and does not block the test.

## 11. Deliverable
`scripts/backtest_fx_carry.py` (read-only, `.venv-bt`), `scripts/measure_fx_financing.py` (Step 0, container), and a results section appended below this one. Expected effort: about half a day. It costs no IG historical allowance.

## Amendments + Step 0 results — logged 2026-09-22 BEFORE the first backtest run

**Step 0 (read-only, container, `/history/transactions` 210d + `/markets/{epic}`):**
- **Admin fee = 1.5%/yr of notional (size × price in points) per leg per night — HIGH.** Measured per matched hold: GBP/USD #194 0.43/night on £10,550 = 1.49%; EUR/USD #192 0.52 on £12,553 = 1.51%; USD/JPY #179 0.53 on £12,915 = 1.50%. That is the same as Gold's admin.
- **Calibration PASSES: model £8.73 vs account £9.80 (−11%, inside ±30%).** The match is on the 4 interest rows that tie to journal holds: USD/JPY #103 (6-day Golden-Week roll) +6.38, #179 +1.02; EUR/USD #192 +0.53, #198 (Wednesday 3-day roll) +1.87. On JPY the model is about 20% LOW, so it is conservative for long USD/JPY. The pre-reg's "+£13.78" target was the 09-09 table's figure, which this 210-day read does not reproduce: it shows USD/JPY interest +£7.40 in total. So the target was changed to the matched holds, since a per-hold match is stricter than a total.
- **All 6 new pairs exist and are TRADEABLE** (`CS.D.{AUDUSD,NZDUSD,USDCAD,USDCHF,USDNOK,USDSEK}.TODAY.IP`). Spreads were captured in-session and are hard-coded in the script. Demo `minDealSize`: majors 0.04, NZD and CHF 1.0, NOK and SEK 0.1. The minimum leg notional is about **£5.7–9.8k for NZD/CHF/NOK/SEK**, so the tradeability check is the likely binding one. GBP/USD reports its minimum as PERCENTAGE 0.03, so 0.04 was assumed for it. Streaming was not checked; a monthly rebalance needs only a REST snapshot.

**Amendments (decided before any return was seen):**
- **A1:** variant B's σ is each currency's vol **against the equal-weighted average of the other nine** (60 days, min 20). This is needed because USD has no vol against itself, and USD can be ranked in or out.
- **A2:** B's crash gate is inactive until 272 days of daily history exist (early 2005). Before that the weights are inverse-vol only.
- **A3:** the carry accrual for month m uses month-m rates, i.e. the income actually earned. The *signal* still uses m−1. The property test enforces the signal side.
- **A4:** the tradeability drawdown is measured on the **daily** path (stricter than month-end). The month-end figure is reported too.
- **A5:** descriptive-only sensitivities, not part of the verdict: admin fee at 0/1/1.5/2/3%; implementation via crosses (half the admin); signal lag 2.
- **Look-ahead properties:** `tests/test_fx_carry_properties.py`, 4 tests. **3/3 planted leaks caught** (rank lag 0; vol window +3 days; gate window +5 days).

## RESULTS — FX carry backtest (run 2026-09-22, `scripts/backtest_fx_carry.py`) → **FAIL, carry CLOSED**

T = 272 months (2004-01 → 2026-08). Data notes: GB/EZ spliced to SONIA/ECB DFR for 8 months; JPY 2026-08 forward-filled; AUD before 2006-05 synthesised from AUDJPY/USDJPY. The 6 monthly moves above 12% are genuine (Oct-2008 AUD −15.6%, NZD −13.0%, NOK −12.7%; Dec-2008 CHF +14.9%; NZD Jan/May-2009). Nothing was removed.

| | SR gross | **SR net** | ann gross | admin | spread | ann net | vol | worst month | net SR 2004–14 / 2015–26 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **A** equal 3v3 | 0.285 | **−0.084** | +2.08% | −2.68% | −0.01% | −0.61% | 7.3% | −11.1% (2008-10) | −0.04 / −0.16 |
| **B** inv-vol + gate | 0.274 | **−0.131** | +1.81% | −2.64% | −0.04% | −0.86% | 6.6% | −6.6% | −0.02 / −0.29 |
| C USD/JPY (descriptive) | 0.257 | 0.140 | +1.53% | −0.70% | 0.00% | +0.83% | 6.0% | −7.6% | −0.10 / +0.33 |

- **Rotation null (249 shifts):** A p = 0.38, B p = 0.39; **Holm 0.76 / 0.76**. The null median is −0.16 and its 95th percentile about +0.09: a random-timed version of the same basket also loses money after costs.
- **Tradeability:** the daily-path max drawdown is 0.46 per unit notional, so hitting the £250 budget needs a unit notional of about £550 (legs about £180). **Some leg is below IG's minimum in 272/272 months**; CHF is below it every month it is held, NZD 242/272. At this account size the basket cannot be put on at all.
- **Verdict (pre-committed rules): A FAIL, B FAIL.** They fail 4 of 5 checks (SR, p, halves, tradeable); only the Step 0 calibration passes.

**Decomposition (A):** carry income **+3.10%/yr** (2004–14 +3.76, 2015–26 +2.48); spot **−1.02%/yr** (−1.39 / −0.68); admin **−2.68%/yr**.

**Sensitivities (descriptive, A5):** zero admin → SR 0.28 (still under the 0.40 bar and the 0.53 detection floor; t ≈ 1.36); admin at 1.0% → 0.04; via crosses (half admin) → 0.10; signal lag 2 → −0.17. None of them rescues it.

**Hypotheses:**
- **H3 (cost-killed) is the most supported — HIGH.** IG's 1.5% admin on *both* legs every night is about 2.7%/yr on this basket, **larger than the entire gross premium** (2.1%). The mechanism is arithmetic, not noise.
- **H1 is weak before costs too — MEDIUM.** Gross SR 0.28 over 22.7 years is not significant; the carry income is real, but a third of it goes back to spot moves.
- **H2 (decay) is partly supported — MEDIUM.** Gross carry income fell from 3.8% to 2.5%/yr after 2014, but both halves are already negative net.
- **The "carry-to-vol" idea (B) does not help — HIGH.** Its gate fired 11 times (including 2008-10/11) and cut the worst month from −11.1% to −6.6%, but it also cut gross return by more than it cut risk.

**Self-critique:**
- *What would overturn this?* An account where the admin fee does not apply, i.e. a real forward or swap book rather than a spread bet. That is out of reach here.
- *Simpler explanation?* Yes, and it is the answer: the broker's fee is larger than the premium.
- *Snooping:* nothing was tuned. The rules, null and bars were all fixed beforehand, and 5 amendments were logged pre-run.
- *Survivorship:* the currency set is fixed G10, with no selection.

**Variant C (USD/JPY)** is the only positive line: net SR 0.14, +0.33 since 2015. It is under-powered by construction (t ≈ 0.67), so it is **not evidence** and not a reason to hold USD/JPY. It does mean the incidental USD/JPY financing credits the account has been receiving are real, not a quirk.

**Closed.** Do not re-run carry with a different top-N, lookback, gate or start date (pre-committed). It would be worth revisiting only if the account moves to a product without a per-leg admin fee.

---

# PRE-REGISTRATION — Breakout news-proximity replay (written 2026-09-22, no outcomes looked at)

## 0. What was found while writing this — the calendar block has NEVER blocked anything (HIGH)
`src/calendar.py` expects ForexFactory's feed to have separate `date` + `time` fields; `_parse_event_time` returns `None` when `time` is empty. **The feed has no `time` field.** It now sends a single ISO `date` with the offset (`2026-09-23T21:30:00-04:00`), so every event is dropped.
- **Log evidence:** all 121 weekly refreshes retained since 2026-07-27 read `Economic calendar: 0 high-impact events this week`; there are **0** `Calendar block` lines.
- **Journal evidence:** **0 of 3,564** `rejected_signals` since 2026-03-05 carry a calendar reason.
- The parser is unchanged since `be7c5a7` (2026-01-23), so it has probably been a no-op from day one (MEDIUM: pre-March logs are gone).
- Separately, even if it parsed: `CURRENCY_EPIC_MAP` maps **GBP → []** and leaves GBP/USD out of USD too (GBP/USD is live), and the old ET→UTC step is a fixed +5h (wrong in summer; moot with ISO offsets).

**Consequences:**
1. **No path — momentum, breakout, pullback or daily-trend — has ever been protected from news.** Every live and backtest number already includes news-time entries. There is no "protected" baseline to lose.
2. The question is therefore not "does breakout need the block the momentum path has". It is **"is a news block worth having at all, on breakout?"**
3. The fix is live-path code (it gates entries), so it gets its own full-treatment pre-flight. It is NOT bundled into this research.

## 1. Question and sub-questions
Do 1h breakout entries taken close to scheduled high-impact releases do materially worse (or better) than breakout entries taken at the **same weekday and hour in weeks with no release**? Is the difference big enough to be worth a block?
- Q1. How many breakout entries fall in a live-rule block window (±30 min of the decision time)? This is outcome-blind; it decides whether the test is powered.
- Q2. Mean R of the would-be-blocked entries vs the same slot in non-event weeks (the null).
- Q3. Do the would-be-blocked entries include the right-tail winners the edge depends on (Gold: 84% of two years' profit from 3 trades)?
- Q4. Is the answer the same for USD events and for GBP/EUR events?

## 2. Competing hypotheses
- **H0:** news-window entries are like any other entry at that hour, so a block changes nothing but n.
- **H1 (harm):** spike-and-reverse plus gap-through-stop make news-window breakouts net losers. The block helps.
- **H2 (help):** the release *is* the catalyst for the genuine trend moves, so the block clips the tail. This is the repo's recurring pattern: ADX ceiling, leg filter, profit-protect and swing-proximity all failed by removing winners.
- **H3 (time-of-day):** any difference is really the 13:30–15:00 UK hours (US open / data hour), not the release. **The null is built to kill this one:** it compares with the same weekday and hour in other weeks.

## 3. Power (computed BEFORE any outcome)
- **Decision-relevant effect:** a block moves book expectancy by ≥ **0.02R/trade**, the size of the measured entry-fill gap, the smallest cost this repo has acted on. With fraction *f* of entries blocked, the per-blocked-trade difference must be Δ ≥ 0.02/*f*. For example, *f* = 3% needs Δ ≥ 0.67R.
- **MDE (one-sided α 0.05, 80% power):** ≈ 2.49 × σ_R / √n_blocked, with σ_R ≈ 2.0 for these tail-heavy trades. n=20 → 1.11R; n=40 → 0.79R; n=80 → 0.56R.
- **Prior count:** Yahoo's 730-day 1h window gives about 400 breakout entries on FX/Gold/Crude. With about 1–3% inside a ±30-minute window, that is **n_blocked ≈ 4–12, which cannot resolve anything.** So the primary data is **Dukascopy 1h, 2005–2026 (≈21 years)**: about 4,000 entries and n_blocked ≈ 40–120.
- **Gate (pre-committed, outcome-blind):** Step 1 counts n_blocked and *f* using timestamps only. **If MDE > 0.02/f, the outcome replay is NOT run.** In that case the answer is "unresolvable offline", and the fallback is §8's log-only mode.

## 4. Data
- **Prices:** Dukascopy free 1h BID candles (`npx dukascopy-node -t h1`) for XAUUSD, GBPUSD, EURUSD and WTI (`lightcmdusd`, from about 2011). Gold/FX are fine as proxies for IG DFB (F11). **Indices and DXY are excluded:** F8 shows Yahoo session coverage of 43–75%, and Dukascopy index CFDs are not IG's contracts.
  - Cross-check: over the overlapping window, hourly returns vs Yahoo and the IG archive must correlate ≥ 0.95, or that market drops out.
- **Events, primary "core" set** (scheduled, top-tier, exact times; DST handled with `zoneinfo`):
  - **US:** NFP and CPI 08:30 ET; FOMC statement 14:00 ET (14:15 before 2013-01); also the press-conference start where one was held.
  - **UK:** CPI 07:00 UK; BoE rate decision 12:00 UK (07:00 on "Super Thursday" 2015–2019; each listed time is used).
  - **EZ:** ECB decision 13:45 CET (14:15 CET from 2022-07) plus the press-conference start.
- **Event sources:**
  - US release dates: FRED API `release/dates` (NFP id 50, CPI id 10). **This needs a free FRED API key (the one blocking item).**
  - FOMC: federalreserve.gov calendars and historical pages.
  - BoE: MPC dates pages.
  - ECB: monetary-policy meeting calendar.
  - UK CPI: ONS release calendar. If it can't be scraped back to 2005, UK CPI is primary only from where verifiable dates start, and that boundary is logged.
- **Excluded, and why:** FF "High" *speeches* (e.g. "Fed Chair Speaks") have no reproducible history. The live block would include them, so this replay understates what a working block would remove (stated gap). The extended set (Retail Sales, GDP advance, Core PCE, ISM Mfg, UK labour/GDP) is **descriptive only**.
- **Mapping (the corrected one, not the live map):** USD events → Gold, EUR/USD, GBP/USD, WTI. GBP events → GBP/USD. EUR events → EUR/USD.

## 5. Trade population and the counterfactual
- **Engine:** `scripts/backtest_forex_breakout.breakout_sim` at the live config (n=55, 2×ATR stop, naked Donchian trail, DAY HTF gate, close fill = the live mechanism, `BREAKOUT_TICK_ENTRY` off).
  - Before use, assert it reproduces the Yahoo 730-day Gold numbers already in these notes.
  - Both directions are pooled; the long-only live set (Gold, GBP/USD BUY) is reported alongside, descriptive.
- **One trade set, partitioned** (the `replay_htf_blocked_breaks.py` design): run the engine as is, then tag each entry `BLOCKED` if its decision time (bar close) is within ±30 minutes of a mapped event. This is the live buffer and the rule the fixed parser would apply.
  - That is the "does blocking these help" number. It is not "P&L with the block on", since a block would free the engine to take a later break. That run is reported as secondary, with the same caveat as the HTF study.
- **Costs:** the measured spreads per market plus the Step-0 financing (Gold 5.8%/yr all-in, FX 1.5% admin ± interest) per realised night.
  - **News slippage sensitivity:** stop-outs of BLOCKED trades get an extra 0.25R and 0.50R. 1h OHLC cannot see slippage through a stop at a release, and that bias favours H2.

## 6. Test and null
- **Statistic:** Δ = mean net R(BLOCKED) − mean net R(all other entries).
- **Null: whole-week rotation of the event calendar.** Shift every event by k × 7 days for k ∈ ±1…±26. Drop any shifted window that lands on a real event of the same currency. Re-tag and recompute Δ_k. This keeps weekday, hour and the US-data-hour vol regime, so it answers H3 directly.
- **Two-sided** p = share of |Δ_k| ≥ |Δ_obs|, because H1 and H2 point in opposite directions.
- **Family:** the primary tests are core-USD and core-GBP/EUR (2 tests), Holm-corrected.

## 7. Pre-committed verdicts
- **BLOCK HELPS** requires all of:
  1. Δ < 0 with Holm p ≤ 0.05
  2. book effect *f* × |Δ| ≥ 0.02R/trade
  3. same sign in both halves (2005–2015, 2016–2026)
  4. the verdict survives excluding the single most negative blocked trade
- **BLOCK HURTS** is the same with Δ > 0. It **also** fires if the BLOCKED set holds ≥ 2 of the book's top-10 trades by R (tail rule, Q3).
- **NO EFFECT** is everything else, or the §3 gate failing.
- **What each verdict leads to:**
  - HELPS → fix the parser and enforce on breakout (full-treatment pre-flight).
  - HURTS → fix the parser for logging only; never enforce on breakout.
  - NO EFFECT → log-only, and judge prospectively at the next review.

## 8. Whatever the verdict: log-only first
Enforcement on the live Gold/GBP/USD path would come only after the replay **and** a prospective log-only period. The fixed calendar tags every live/shadow breakout entry `would_block=1`, so real IG fills at releases (the slippage the backtest can't see) accumulate in the journal.
This matches the "observational first, then enforce" rule and the go-live window: enforcing a new gate mid-window is a rule change and must be logged as such.

## 9. Deliverables and effort
- `scripts/build_event_calendar.py`: official sources → `data/news_events/events.csv` (UTC, currency, tier, source).
- `scripts/replay_breakout_news.py`: Step 1 count, then the replay.
- A property test: the BLOCKED tag of an entry must not depend on any price after its decision time, and the rotation must never tag a real event slot as a control.
- Effort: about 1 day, most of it the event table. It needs no IG allowance.

## Amendments B1–B5 + event table built (2026-09-22, before any price or trade data was loaded)

`scripts/build_event_calendar.py` → `data/news_events/events.csv`: **1,647 scheduled events, 2004-01 → 2026-09.**

| Event | n | Source | Time |
|---|--:|---|---|
| NFP | 277 | FRED release 50 | 08:30 ET |
| US CPI | 272 | FRED release 10 | 08:30 ET |
| FOMC statement | 181 | federalreserve.gov | see B2 |
| FOMC press conference | 93 | federalreserve.gov | see B2 |
| BoE rate decision | 232 | BoE `mpcvoting.xlsx` | 12:00 UK |
| ECB decision / press conference | 227 / 227 | ecb.europa.eu | see below |
| UK CPI | 138 (from 2015-04-14) | ONS bulletin archive | see B3 |

ECB times: decision 13:45 CET and press conference 14:30 CET up to 2022-06; 14:15 / 14:45 CET from 2022-07-21.

Spot-checked in UTC, all correct: NFP 2024-01-05 13:30Z and 2024-07-05 12:30Z; CPI 2020-03-11 12:30Z (three days after the US clock change); ECB 2020-03-12 12:45Z and 2023-09-14 12:15Z; BoE 2024-08-01 11:00Z; FOMC 2025-03-19 18:00Z. FOMC per year is 8 everywhere, except 2020 (7: the scheduled March meeting was replaced by the unscheduled 03-15) and 2026 (6 to date).

- **B1 — BoE is 12:00 UK throughout.** §4's "07:00 on Super Thursday 2015–2019" was wrong and is dropped (MEDIUM-HIGH). The only non-noon BoE announcements were unscheduled, and those are excluded: 2008-10-08 (the coordinated cut), 2020-03-11 and 2020-03-19.
- **B2 — FOMC times, corrected from §4's "14:15 before 2013".** The statement came at 14:15 ET until 2012, **except** the 2011-04 → 2012-12 press-conference meetings (8 of them), which released at **12:30 ET**. From 2013 the statement is at 14:00 ET. The press conference was 14:15 ET in 2011–12 and 14:30 ET from 2013. Each meeting's press-conference flag is parsed from the Fed's own page. Conference calls and unscheduled meetings are excluded.
- **B3 — UK CPI release time is not on the ONS pages.** ONS moved CPI from 09:30 to 07:00 at some point. The switch date is resolved from **GBP/USD 1-minute price reaction at 07:00 vs 09:30 UK on the 138 release dates**. This uses no breakout trade and no outcome, only when the market moved, and it is done before any breakout run.
- **B4 — US CPI:** February has an extra seasonal-factor release a few days earlier, so the last date in each month is kept (272 releases = 272 months).
- **B5:** UK CPI is primary only from 2015-04 (ONS's archive boundary, as §4 allowed). Before that, core-GBP = BoE only.

## Step 1 (outcome-blind) PASSED + amendments C1–C5 — logged 2026-09-22 BEFORE any R was looked at

`scripts/replay_breakout_news.py --count`: 4,026 live-gated breakout entries, 2004-06 → 2026-09 (Gold 1,052 · EUR/USD 1,191 · GBP/USD 1,038 · Crude 745).

| family | n_total | n_blocked (±30 min) | f | MDE (σ=2.0 prior) | Δ needed for 0.02R/trade | gate |
|---|--:|--:|--:|--:|--:|:--:|
| core-USD | 4,026 | 166 (EUR 61 · Gold 54 · GBP 44 · Crude 7) | 4.1% | 0.39R | 0.49R | **PASS** |
| core-GBP/EUR | 2,229 | 36 (EUR 28 · GBP 8) | 1.6% | 0.83R | 1.24R | **PASS** |

Dukascopy vs Yahoo hourly-return correlation (≈720 days): Gold 0.970 · GBP/USD 0.972 · EUR/USD 0.966 · WTI 0.967, all ≥ 0.95. The IG archive holds only index markets locally, so the IG cross-check is not run. The fast HTF path equals `backtest_index_breakout_ignative.htf_trend_series` exactly on the last 500 days of every market (asserted).

- **C1 — engine.** §5 named `backtest_forex_breakout.breakout_sim`, but that engine fills **intrabar at the channel level** and records no timestamps. The live mechanism is the **hour-close fill**, so the engine is `replay_htf_blocked_breaks.run_ungated`'s loop **with the live gate applied** (in-hours + DAY HTF agrees; NEUTRAL/warm-up blocks). The "reproduce the Yahoo-730d Gold numbers" check is dropped: those came from the level-fill engine and are not comparable. It is replaced by the HTF equivalence assertion plus the Yahoo correlation.
- **C2 — prices.** Dukascopy BID, scaled to IG points (FX ×10⁴, Gold ×1, WTI ×100). Zero-volume flats are dropped, and so is the duplicate 01:00 hour at the autumn clock change. **WTI has no data for 2013-02 → 2013-04** (Dukascopy returns empty files).
- **C3 — financing per calendar night (London dates).** Gold 5.8%/yr all-in; FX 1.5% admin ∓ the OECD 3-month differential by direction; WTI admin only (its basis credit is unmeasured).
- **C4 — period.** The analysis uses entries **from 2005-01-01** (§3's window). Step 1 counted from the data start (2004-06). The outcome run recomputes the gate on 2005+, and it must still pass.
- **C5 — reading §7 where it was ambiguous.** The tail rule (≥ 2 of the book's top-10 trades by R inside the family's BLOCKED set) is a **veto**: if it fires, the verdict is HURTS even when the HELPS criteria are met. "The book" = all four markets, 2005+. "Survives excluding the single most extreme trade" = with that trade removed, Δ keeps its sign, the rotation p (recomputed) is still ≤ 0.05, and f×|Δ| is still ≥ 0.02.
- **Look-ahead properties** (`tests/test_news_replay_properties.py`, 4 tests; full suite OK). **4/4 genuine leaks caught:** HTF from tomorrow's daily bar; channel including bar i+1; fill at bar i+1's close; control windows allowed within 2×window of a real event. A first draft with random cut points caught only 1/4, because a leak at the cut is rarely hit. The tests now cut **at entry bars** and in the **22:00–23:00 HTF window**, and compare entry price and stop too. A "same-day daily bar" variant is not a leak at hour-close decisions: the bar is complete when the 23:00 bar closes. It would fail the reference-equality assertion instead.

## RESULTS — Breakout news-proximity replay (run 2026-09-22) → **NO EFFECT on both families; do not enforce a news block on breakout**

Entries from 2005-01-01: 3,949 trades on four markets. Book mean **+0.074R**, σ_R **2.10**, so the σ=2.0 prior was right. The gate still passes on 2005+ (USD MDE 0.39 vs 0.48 needed; GBP/EUR 0.83 vs 1.21).

| family | n blocked / total | mean R blocked | mean R rest | **Δ** | rotation p (52 shifts) | Holm | f×\|Δ\| | halves Δ | w/o extreme trade | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|
| core-USD | 165 / 3,949 | **+0.336** | +0.062 | **+0.274** | 0.35 | 0.69 | 0.012 | +0.14 / +0.36 | +0.21 (dropped +11.6R), p 0.46 | **NO EFFECT** |
| core-GBP/EUR | 36 / 2,175 | −0.110 | +0.018 | −0.128 | 0.85 | 0.85 | 0.002 | +0.19 / −0.33 | −0.10, p 0.87 | **NO EFFECT** |

- **Rotation null, core-USD:** the same weekday and hour in non-release weeks gives a median Δ of **−0.16R** (95%: −0.57 … +0.40). The US-data hour is a below-average slot for breakouts in ordinary weeks, and **release weeks are above average**. So the point estimate runs *against* a block, but it sits inside the null band.
- **Tail veto:** 0 of the book's top-10 trades fall inside either BLOCKED set. The biggest blocked trade is +11.6R (Gold/USD family).
- **Blocked-trade detail, USD:** win rate 42%, 37% ended at the stop, **+55.5R in total**. By market: Crude +0.94 (n=7), GBP/USD +0.40, EUR/USD +0.32, Gold +0.22. GBP/EUR: win rate 28%, 58% stopped, −4.0R in total. GBP/USD on GBP events is **−0.70R, but n=8**.

**Descriptive (not part of the verdict):**
- *News slippage* (an extra 0.25R / 0.50R on every BLOCKED stop-out): USD Δ **+0.18 / +0.09**, still positive. GBP/EUR −0.27 / −0.42.
- *Wider windows* (±60 / ±90 min): USD +0.27 / +0.23; GBP/EUR −0.08 / −0.01.
- *The live set* (Gold + GBP/USD, BUY only): USD Δ **+0.40 (n=61)**; GBP/EUR −1.04 (n=4, meaningless).
- *UK CPI at both candidate times, 2020-04 → 2021-06:* GBP/EUR Δ −0.14. The unresolved switch date does not matter.
- ***Block ON (the engine re-run, different sequencing):*** **290.3R → 270.8R** (−19.5R over 21 years, −6.7%), mean +0.0735 → +0.0695R.

**Hypotheses:**
- **H0 (no effect) — supported; HIGH for "a block does not help".** The effect test is powered at the decision-relevant size and nothing clears it.
- **H1 (news breakouts are losers) — refuted for USD, HIGH.** The point estimate has the opposite sign in both halves, and survives dropping the best trade and 0.5R of extra slippage.
- **H2 (the release is the catalyst) — weak support, LOW.** The sign is consistent, but p 0.35 is noise-level, and it gets no credit beyond "don't block".
- **H3 (time of day) — controlled.** Ordinary weeks at that hour are *worse* than average, so the time-of-day effect runs the other way from the news effect.
- **GBP/EUR — unresolvable in practice.** n=36; the halves disagree.

**Self-critique:**
- Hourly bars cannot see slippage *through* a stop at the release. The 0.5R sensitivity covers a large amount of it and the USD sign still holds.
- Fed/BoE speeches are excluded, as disclosed.
- Dukascopy BID is not IG mid, but spreads are charged separately and the correlation with Yahoo is ≥ 0.97.
- The breakout book here is the full 4-market, both-direction population. The live set is only Gold + GBP/USD long, and it points the same way (+0.40).

**Decision (per §7, NO EFFECT):**
1. **Do not enforce a news block on the breakout path.**
2. Fix `src/calendar.py` anyway (the ISO-date parse, the GBP mapping, the current Crude/DXY epics), because it currently reports "0 events" as if that were true. Run it in **log-only** mode for breakout (`would_block` tagged in the journal) so real IG fills at releases accumulate, then judge prospectively at the next review. This is a live-path change and needs its own pre-flight.
3. Momentum is shadow-only, so whether it gets enforcement is moot for now.

**Correction (2026-09-22):** §0 of the news pre-registration said `CURRENCY_EPIC_MAP` "still lists the retired `CC.D.CL.USS.IP` / `CC.D.DX.USS.IP`". That was wrong. Those ARE the current undated-DFB Crude and DXY epics (`a5f0604`). The only mapping gap is GBP/USD.

---

# Gold + GBP/USD breakout back to BOTH directions (2026-09-25)

**Decision (user, 2026-09-25):** revert the 2026-09-15 long-only stance (`20271a9`) on the two
live 1h-breakout arms. `allowed_direction` cleared on Gold and GBP/USD; the gate in
`_execute_breakout_entry` stays (tests now exercise it on a restricted config copy).
Momentum long-only markets (S&P, FTSE, AI Index) and Gold daily-trend (long-only by
construction) are unchanged.

**Why:**
- Long-only rested on n=8 losing shorts clustered into two moves, split chosen post-hoc.
- The 09-22 study above found no direction edge: live BUY-vs-SELL t=+0.48, the short-side
  deficit inverts sign by config era, shadow SELL ≥ shadow BUY.
- 09-15 → 09-25 the bot took **zero** live entries. Gold/GBP/USD HTF turned BEARISH, so
  every qualifying break was a SELL: 131 Gold + 35 GBP/USD direction-restricted refusals.
  The shadowed blocked shorts: GBP #265 +3.31R, Gold #272 −1R, #284 −1R (closed +1.31R);
  open at decision time GBP #287 ≈ +4.8R, Gold #294 ≈ +0.8R. (n tiny — this is not evidence
  FOR shorts, only that the restriction had none behind it and a real cost in trade count.)

**Not done:** the open shadow shorts are NOT converted to live positions (late entry on a
stale break). `correlation_group` still does not cover a Gold-short + GBP/USD-short stack
(one USD bet) — the same exposure as pre-09-15.

**Measurement:** new era from the deploy of this commit. At the next review (Gold breakout
n≥30 or ~2026-12-09) judge the short leg on LIVE shorts entered after 2026-09-25; the
09-15→09-25 shadow shorts are a separate, clearly-labelled bucket. Do not re-restrict on a
streak — pre-register a threshold first.

---

# Does a daily volatility squeeze predict better 1h breakouts? (PRE-REGISTRATION, 2026-09-30)

Written BEFORE any outcome was looked at. User question 2026-09-30: is there a consistent pattern in
the prior daily candles before a successful breakout? Mining our 37 live trades for "what winners had
in common" is ruled out (n≈12 winners, guaranteed false positives, cf. per-EPIC search 21/21 → 12/20).
Instead ONE a-priori hypothesis from the literature (Bollinger "squeeze"; also on the CLAUDE.local TODO).

## Question
Do 1h Donchian-55 breakouts that start from a quiet daily market (compressed volatility) earn more net R
per trade than breakouts that start from an already-volatile market?

## Hypotheses
- **H1 (squeeze):** breaks after daily compression run further → higher mean net R.
- **H2 (expansion):** breaks inside an already-expanding regime are the real trends → squeeze trades WORSE.
- **H0:** no difference; the break itself carries whatever edge there is.

## Data (fixed)
`data/news_events/replay_trades.pkl` — the 4,026 live-gated breakout entries already built for the news
replay (Gold, GBP/USD, EUR/USD from 2004; WTI from 2012; Dukascopy 1h BID; HTF gate on; IG spreads,
admin and Gold financing charged; `r` = net R). Entries from 2005-01-01 (as the news study). No
re-simulation, no parameter touched.

## Squeeze measure (fixed; no alternatives will be tried for the verdict)
Daily bars = UTC-day resample of the same Dukascopy hourly file (days with <12 hourly bars dropped).
BB width_d = 4·std20(close)/sma20(close) (ddof 0). Squeeze rank_d = fraction of the 250 daily widths
ending at day d that are ≤ width_d. For a trade, use rank of the LAST COMPLETED UTC day strictly before
the decision's UTC date (no look-ahead: nothing from the entry day). **SQUEEZE = rank ≤ 1/3.**
Trades with <250 prior daily widths are dropped (count reported before outcomes).

## Test (fixed)
Primary: Δ = mean r(SQUEEZE) − mean r(rest), pooled over the 4 markets.
Null: rotate each market's daily rank series by whole months k = ±3..±36 (66 shifts), re-tag, recompute
Δ; two-sided p = share of |Δ_k| ≥ |Δ_obs|. (Keeps volatility-regime autocorrelation; destroys alignment.)

## PASS (signal real) requires ALL of:
1. Δ ≥ +0.15R (economic floor; the book's mean is ~+0.07R).
2. rotation p < 0.05.
3. Same sign in both halves (2005–2015, 2016–2026).
4. Same sign in Gold AND GBP/USD (the live arms).
5. Still ≥ +0.10R after dropping the top-10 trades by r.
A negative Δ passing 2–5 with |Δ| ≥ 0.15 = H2 supported (same bar).
**Deploy-worthy as a FILTER** additionally needs 6: the non-squeeze trades sum to ≤ 0R (filtering must not
cost total R — the book is tail-driven). Otherwise the most a PASS earns is a log-only tag.
FAIL on any of 1–5 ⇒ NO EFFECT; no variant (other windows, ATR ratio, other cutoffs) is run to rescue it.

## Power (outcome-blind; pre-registered σ_R = 2.0 as the news study)
To be filled from tercile COUNTS only before the outcome step: MDE(80%, α .05) = 2.8·2.0·√(1/n_s+1/n_rest).
If MDE > 0.25R the test is declared underpowered before looking.

## Outcome (2026-09-30) — FAIL → NO EFFECT. Confidence HIGH that there is no usable squeeze filter.

`scripts/replay_breakout_squeeze.py --outcomes` (step 1 outcome-blind first: 3,818 tagged, 131 dropped
for <250d history, SQUEEZE n=1,429 / rest 2,389, MDE 0.187R ⇒ powered; entry-day-leak mutant caught
by the look-ahead assert).

| | n | mean net R | total R |
|---|---|---|---|
| SQUEEZE (rank ≤ 1/3) | 1,429 | +0.130 | +185.3 |
| rest | 2,389 | +0.049 | +116.5 |
| **Δ** | | **+0.081** | |

Criteria: (1) Δ ≥ 0.15 ✗ (+0.081) · (2) p < 0.05 ✗ (rotation p 0.18; null 95% band −0.089…+0.129,
which contains Δ) · (3) halves ✗ (2005–15 **−0.003**, 2016–26 +0.143) · (4) Gold & GBP same sign ✗
(Gold **−0.018**, GBP/USD +0.227) · (5) drop-top-10 ≥ 0.10 ✗ (+0.0997). **0 of 5.**

Deviation from the pre-registration text: the rotation used 68 shifts, not "66" — ±3..±36 months is
34 per side; the pre-reg miscounted. Same rule, verdict unaffected (p 0.18 either way).

Descriptive only (post-verdict, not evidence): terciles low/mid/high = +0.130 / +0.078 / +0.019R — a
tidy gradient, but it exists only in the second half and not at all in Gold (the market with the
edge). Per market Δ: Crude +0.165, GBP/USD +0.227, EUR/USD +0.010, Gold −0.018.

## Self-critique
- The GBP/USD cell (+0.227R, squeeze +80R vs rest −11R) is the tempting one. It is one of four
  markets chosen AFTER seeing the pooled result fail — a forking path. Not actionable. The 21-year
  history is now spent on this question; a fair GBP-only test needs data nobody has looked at, i.e.
  future breakouts. Not pre-registering that now: at ~50 breakouts/yr on GBP it would take years.
- Gold — where the book's money actually is (+0.20R/trade in both groups) — shows no effect at all.
  Filtering to squeeze-only would have kept 74R of Gold's 214R.
- Simpler explanation for the gradient: the 2016–26 half has more low-vol FX regimes where every
  breakout rule did better; the rotation null (which keeps regime autocorrelation) says the
  alignment is not special.

## Conclusion
- Most supported: **H0** — the daily volatility state before the break does not reliably change what a
  1h breakout earns. H1 (squeeze) and H2 (expansion) both unsupported.
- Joins the tail-clipping/filter family that keeps failing ([[project-tail-clipping-refuted]]): the
  only filter with proven value remains the HTF trend gate.
- Next: nothing to deploy. Do not run BB/ATR-ratio/other-cutoff variants on this history to rescue it.

---

# Market Timing Report (June 2026 edition) vs IG prices (2026-10-02) — NO EDGE

Pointer only; full write-up in `mtr/RESULTS.md` (branch `research/mtr`). IG DEMO daily bars
Mar–Aug 2026, 6 markets. Pre-chosen primary (pooled, ±1 trading day, k=3): MTR turn dates hit
swings 52.6% vs random 52.0%, p 0.54; no grid cell < 0.05; ±0-day hits 0/20 on Crude/Gold/DXY/EUR.
Seasonal calls 12/20 (coin P≥12 = 0.25; stated odds imply ~15). Price levels reversed price no more
than random levels (matched test). One edition only — LOW power for modest effects; pool 6–12
editions with the same pre-registered test before revisiting. Not used in the bot.

---

# Gold 1h breakout vs the £45 cap: take, skip or tighten? (2026-10-02) — KEEP SKIPPING

Trigger: 10-02 17:05–17:45 Gold SELL break refused 9× (`min size 1.0 × stop 54.6 = £54.58 > £45`).
User: "I don't want to miss likely breakouts". Re-simulated Gold 2005–2026 (Dukascopy, live HTF gate,
costs, true sequencing) with the cap expressed as a % of TODAY's price (45/4140 = 1.09%):

| policy | n | mean R | total R | £ at today's price (min size 1.0) | worst £ trade |
|---|---|---|---|---|---|
| TAKE (raise cap) | 1,029 | +0.213 | +219.6 | +£5,342 | −£127 |
| **SKIP (current)** | 999 | **+0.222** | +221.3 | **+£5,654** | −£69 |
| TIGHT (stop cut to 1.09%) | 1,037 | +0.207 | +214.8 | +£5,325 | −£69 |

The 61 trades the cap blocks (6%): win 36%, mean **+0.025R** (SE ≈ 0.26), total +1.5R but −£189 in £
because they carry ~2× the £ risk (median £55, p90 £81); their small R total rests on 3 trades.
Confidence MEDIUM: n=61 can't distinguish "zero" from "modest", but there is no sign they are the
likely winners, and in £ they cost money. Context: 2xATR > 45pt in 37% of 2026 hours, 9% since July.
Decision: keep the cap as is. Optional P3: throttle the repeated skip warning.

---

# Does Gold's 1h breakout carry over to silver and platinum? (PRE-REGISTRATION, 2026-10-02)

Written before any silver/platinum outcome was computed. User: "can we look at similar tests on
platinum or silver as maybe they have a pattern". Interpreted as: does the SAME live rule that has
an edge on Gold (+0.20R/trade over 21y) work on its sister metals? No parameter search, no new
patterns — the Gold recipe unchanged.

## Hypotheses
- **H1:** precious metals trend alike → the Gold recipe is net-positive on silver and/or platinum.
- **H0:** no edge after IG costs (Gold's edge is Gold-specific: safe-haven flows, central banks).
- **H2:** an edge exists but the market is not tradeable on IG at our size (cap / rollover).

## Recipe (fixed = live Gold)
Dukascopy 1h BID 2004-06 → 2026-09-22 (`xagusd`, `xptusd`), `scripts/replay_breakout_news.run_gated`
unchanged: Donchian-55 entry on the hour close, 2×ATR14 stop, Donchian-27 trail, no target, DAY HTF
gate (NEUTRAL blocks), Gold's trading window (23→21 UTC), one position at a time.
**Harness check first:** the same script must reproduce the stored Gold replay (n=1,052, +0.198R).

## IG costs (fixed before outcomes)
- Silver `CS.D.USCSI.TODAY.IP` (spot DFB, 1pt = 1¢, min £1/pt, min stop 4): spread **3.0 pt**
  (closed-market snapshot read 4.0; sensitivity 2.0 / 4.0), financing as Gold (5.8%/yr, assumed).
- Platinum: IG offers only dated futures `MT.D.PL.MonthN.IP` (min £0.04/pt, min stop 8): spread
  **3.0 pt** (= $3; sensitivity 2.0 / 5.0), no overnight financing (futures).

## PASS (per market) requires ALL of:
1. Mean net R > 0 with t ≥ 2.0, entries 2005-01-01 → 2026-09-22.
2. Mean net R > 0 in both halves (2005–15, 2016–26).
3. Total net R still > 0 after removing the 10 best trades.
4. Mean cost ≤ 0.10R per trade (the go-live cost gate).
5. Mean net R > 0 at the HIGH cost.

## Tradeability (reported separately; does not change the signal verdict)
- Silver: share of breaks whose 2×ATR stop × £1/pt exceeds the £45 cap at today's ~$60 price.
- Platinum: dated contract only — the bot forbids `.MonthN.IP` epics (Crude, 16 days dead on a
  rollover); live use would need a rollover handler first.

FAIL ⇒ NO EDGE; no parameter variants run on this history to rescue it.

**Deviation recorded before any outcome (2026-10-02 22:23):** Dukascopy platinum (`xptcmdusd`) starts
2021-11-01, not 2004. Platinum's criterion 2 therefore splits ITS OWN sample at the median entry date
instead of 2005–15 / 2016–26; criterion 1 runs on 2021-11 → 2026-09 only. Expect n ≈ 200–300 —
LOW power; a FAIL on platinum means "not shown", not "shown absent".

## Outcome (2026-10-02) — FAIL on both → NO EDGE. Confidence HIGH (silver), MEDIUM (platinum, n=240).

`scripts/replay_breakout_metals.py`; harness reproduces the stored Gold replay exactly (n=1,029,
+0.2134R). Results in `data/news_events/metals_outcomes.json`.

| | n | gross R/trade | cost R/trade | **net R/trade** | t | halves | total ex-top-10 | at high cost |
|---|---|---|---|---|---|---|---|---|
| Gold (reference) | 1,029 | +0.333 | 0.120 | **+0.213** | +2.86 | +0.34 / +0.10 | +69.7R | +0.213 |
| **Silver** | 1,088 | +0.055 | 0.153 | **−0.098** | −1.54 | −0.06 / −0.14 | −248.7R | −0.140 |
| **Platinum** (2021-12→) | 240 | −0.014 | 0.234 | **−0.248** | −1.86 | −0.33 / −0.16 | −138.0R | −0.404 |

Silver 0/5, platinum 0/5. Neither has a meaningful GROSS edge (silver +0.05R before costs, platinum
slightly negative), so this is not a cost problem a cheaper broker would fix. Silver still loses at
the low-cost case (−0.056R).
Tradeability: silver's 2×ATR stop at today's ~$66 would exceed the £45 cap on **90%** of breaks
(median £80 at the £1/pt minimum) — untradeable even if it had worked. Platinum is dated futures only.

Self-critique: (1) Gold itself misses criterion 4 here (cost 0.12R vs the 0.10R go-live gate — long
holds × 5.8%/yr financing); irrelevant to the verdict since silver/platinum fail all five, but it
means that gate, applied to Gold's own replay, is marginal. (2) Silver cost/financing are assumed
equal to Gold's — even at the low-spread case the gross edge is only +0.05R, so no plausible cost
model rescues it. (3) Platinum's 5 years is a strongly trending-then-ranging period; LOW power, but
the point estimate is negative in both halves.

Conclusion: the breakout edge is Gold-specific. No silver/platinum trading; no variants run.

---

# Silver: a thorough variant search, with a holdout (PRE-REGISTRATION, 2026-10-02)

User asked explicitly (2026-10-02) to "run some variants and be thorough over silver" after the
unchanged Gold recipe failed (02ce154). This overrides that test's "no rescue variants" rule — by the
user's decision — so the protection against fooling ourselves moves into the design instead:
**choose on 2005–2015, judge on 2016–2026 only.**

## Variants (fixed list, 114)
**A. Donchian breakout** (engine = `run_gated` logic generalised; must reproduce the 02ce154 silver
baseline exactly for 1h/N55/k2/HTF-on/both): timeframe {1h, 4h, 1D} × entry N {20, 55, 100}
(exit M = N/2) × stop k×ATR14 {2, 3} × DAY-HTF gate {on, off} × direction {both, long, short} = 108.
1h keeps the live trading-window gate; 4h/1D enter on any bar close.
**B. Daily pullback-in-trend** (the S&P-validated rule): long = close > SMA200 and close < prior
L-day low; exit close > prior L-day high or after 10 sessions; stop 3×ATR20; R unit 2×ATR20.
Short = mirror below SMA200. L {5, 10} × direction {long, short, both} = 6.

## Costs
Spread 3.0pt (sensitivity 2.0 / 4.0); financing 5.8%/yr on nights held (sensitivity 3% / 8% — it
matters for the daily variants).

## Selection (discovery 2005-01-01 → 2015-12-31)
The single variant with the highest discovery mean net R among those with ≥ 30 discovery trades.

## PASS (silver earns a SHADOW arm) requires ALL of, on the 2016-01-01 → 2026-09-22 HOLDOUT:
1. Selected variant: holdout mean net R > 0 with t ≥ 2.0.
2. Selected variant: holdout total R still > 0 after removing its 5 best holdout trades.
3. Selected variant: holdout mean net R > 0 at the high spread AND 8% financing.
4. Persistence: Spearman rank correlation of discovery vs holdout mean R across all 114 variants
   > 0 with p < 0.05 (if the ranking does not persist, the "best" variant is luck).
Tradeability is reported separately: median £ risk at IG's £1/pt minimum at today's price vs the
£45 intraday cap (1h/4h) or the £250 daily cap (1D / pullback).
Everything else (holdout of the top-10, per-family summaries, the full grid) is descriptive.

## Outcome (2026-10-02) — FAIL → no silver strategy. Confidence HIGH.

`scripts/silver_variants.py` (engine reproduces the 02ce154 baseline exactly; full grid in
`data/news_events/silver_variants_grid.csv`, summary `silver_variants.json`).

**Selected on 2005–15:** 4h bars, Donchian 55, 2×ATR stop, DAY-HTF gate, LONG only —
discovery +0.337R (n=101, t 1.54). **Holdout 2016–26: +0.272R (n=113, t 0.85).**
Criteria: (1) holdout t ≥ 2 ✗ (0.85) · (2) holdout ex-top-5 > 0 ✗ (**−29.2R**: the whole holdout
profit is 5 trades) · (3) positive at high cost ✓ (+0.219) · (4) rank persistence ✓ (ρ 0.58,
permutation p < 0.0001). **2 of 4 → FAIL.**

What persists is not a breakout edge but **silver's drift**: across all 114 variants, LONG holdout
+0.197R vs SHORT −0.286R; 1h worst (−0.087R), 4h/1D near zero. Post-verdict drift null (300 sets of
RANDOM long entries in HTF-bullish bars, identical stop/trail/costs, `scripts/silver_drift_null.py`):
discovery breakout +0.337 vs random +0.063 (random ≥ real 6%); **holdout breakout +0.272 vs random
+0.451 (random ≥ real 65%)**. Silver rose +110% (2005–15) and +378% (2016–26); in the holdout any
long entry did as well or better — the breakout timing adds nothing.
Pullback family (B): all 6 negative in holdout (mean −0.207R).
No variant reaches holdout t ≥ 2 (0 of 114); 33% are positive in holdout.

Tradeability even if it had passed: the selected variant's median £ risk at IG's £1/pt minimum at
today's ~$66 is **£150** — 3× the £45 intraday cap (it would need the £250 daily-style cap).

Conclusion: silver offers a directional bet on its own drift, not a timing edge. A "be long silver"
position is a view on the metal, which no backtest can validate going forward. No silver arm.

---

# Event-day mode switching: does a NON-LIVE breakout market earn a slot on scheduled-event days? (PRE-REGISTRATION, 2026-10-04)

Written before any event-day outcome was computed. User: "something happening in the news, earnings
calls … then moving from shadow to live or momentum or breakout for that particular EPIC, making the
bot a little more dynamic based on market conditions". Interpreted as one testable decision: **for a
market whose strategy is NOT live because it has no edge overall, would trading it ONLY on scheduled
high-impact event days be net-positive after IG costs?** The edge would have to exist on event days
alone. A switch decided in advance from a fixed calendar needs no news feed, MCP server or paid API.

## 0. Contamination disclosure (what has already been seen)
- The 09-22 ±30-min news replay (same engine, same trades) showed USD-release breaks Δ **+0.27R**
  (p 0.35). By market: EUR/USD **+0.32** (n=61), Crude **+0.94** (n=7). The event-DAY split has
  never been computed, but it overlaps those trades, so the prior leans toward H1.
  **Counter:** PASS must survive removing every trade tagged `blocked_core-*` in
  `replay_trades.pkl` (§6.5).
- Silver's whole-run result (−0.098R, 10-02) and the 114-variant search are known. The silver event-day
  split has not been computed. The silver recipe is the fixed Gold recipe; **no silver variant is
  used**.

## 1. Sub-questions
- Q1 (outcome-blind): how many entries per market fall on an event day? Is the test powered?
- Q2: mean net R of event-day entries, per market and pooled. Is it > 0 on its own?
- Q3: is the event-day minus other-day difference (Δ) beyond the whole-week rotation null?
- Q4 (descriptive, no decision): the same split for the LIVE Gold and GBP/USD breakout arms, and
  for the index momentum shadow signals.

## 2. Competing hypotheses
- **H0:** event days are just noisier days. ATR-scaled stops normalise the bigger moves, so R per trade
  is unchanged and the shadow markets stay edgeless.
- **H1 (catalyst):** releases start the real trends. Event-day breaks follow through, and the
  edge is concentrated there.
- **H2 (whipsaw):** spike-and-reverse plus wider spreads make event-day breaks worse. A switch would
  hurt.
- **H3 (calendar artefact):** any effect is a weekday effect (NFP Fridays, FOMC Wednesdays). **Killed by
  the null:** whole-week rotation keeps the weekday and hour.

## 3. Definitions (fixed)
- **Event day** for market *m* = the UTC calendar date of the entry's `decision_utc` contains ≥1
  mapped **core** event from `data/news_events/events.csv`. The 1,647 events are: NFP, US CPI, FOMC
  statement/press conference, BoE, ECB decision/press conference, and UK CPI from 2015-04. This
  matches a live rule of "switch on at 00:00 UTC on a calendar day, off at 24:00".
- **Mapping (as 09-22):** USD → Gold, EUR/USD, GBP/USD, Crude, Silver. GBP → GBP/USD. EUR → EUR/USD.
- **Out of scope, and why:**
  - **Earnings:** there is no verified free, timestamped history for 2005–2026, and index momentum
    has no 21-year engine. If a verifiable source turns up, it is added only as an amendment logged
    before outcomes.
  - **Unscheduled headlines:** no timestamped archive. Live, IG's price reacts before any feed does.
  - **Tier-2 events and speeches:** no reproducible history.

## 4. Population
- **Primary (the switch candidates): non-live 1h breakout markets with a 21-year engine.**
  - **EUR/USD and Crude:** the cached trades in `data/news_events/replay_trades.pkl`, from
    `replay_breakout_news.run_gated` with the live gate, C3 financing and measured spreads. First
    assert that the cache reproduces Step-1 counts: EUR 1,191, Crude 745.
  - **Silver:** `replay_breakout_metals.run(SILVER)` at the 3.0-pt base spread, with HIGH = 4.0.
  - Entries from 2005-01-01 to the end of each market's data.
- **Excluded:**
  - **DXY:** no Dukascopy series, and the IG archive is too short.
  - **Index breakout:** IG-native n=132 gives about 20 event-day trades, which is unpowered.
  - **Index momentum:** no 21-year 5m engine, and the signal is empty at every horizon.
  - **Platinum:** only dated contracts, which the bot forbids.
- **Descriptive only:**
  - Gold and GBP/USD event-day Δ. No rule change attaches; the 09-22 verdict stands.
  - The live journal's momentum shadow signals: signed forward move in ATR at 6 and 12 candles, event
    day vs not, US core events mapped to indices. That is about 6 months of data, so it is
    unpowered.

## 5. Power gate (outcome-blind, computed from timestamps only)
- **Expected share of event days (prior):** about 13% for USD markets, about 17% for EUR/USD.
  That gives roughly 100–200 event-day trades per market and about 400–500 pooled.
- **One-sample MDE**, one-sided α 0.05, 80% power, σ_R = 2.1: 2.49 × 2.1 / √n. n=100 → 0.52R;
  n=200 → 0.37R; n=450 → 0.25R.
- **Decision-relevant effect:** an event-day mean of **≥ +0.20R net**, which is Gold's whole-book edge.
  Anything smaller is not worth a live slot (max 3 live) at these costs.
- **Gate:**
  - If the pooled MDE is > 0.30R, the outcome run is NOT done. The verdict is "unresolvable
    offline".
  - Any market with fewer than 60 event-day entries is reported but cannot PASS.

## 6. PASS: market *m* is "switch-worthy" only if ALL of these hold
1. **Pooled family (EUR/USD, Crude, Silver):**
   - event-day mean net R > 0 with t ≥ 2.0;
   - pooled Δ beyond the rotation null, two-sided p ≤ 0.05.
   - **Rotation:** shift every event by k × 7 days, for k ∈ ±1…±26. Drop shifted days that land on a
     real event day of the same currency. Re-tag the trades and recompute both statistics.
2. ***m*'s own** event-day mean net R > 0 with t ≥ 2.0, Holm-corrected across the 3 markets
   (one-sided).
3. *m*'s event-day mean is > 0 in both halves (2005–15 and 2016–26).
4. *m*'s event-day total R is still > 0 after removing its 3 best event-day trades.
5. Still > 0 after removing all trades tagged `blocked_core-*` in the 09-22 replay (the §0
   contamination). For silver the ±30-min tag is recomputed with the same function.
6. Still > 0 with an extra **0.25R** charged on every event-day stop-out. Hourly bars cannot see
   slippage through a stop at a release.
7. Mean cost ≤ 0.10R per event-day trade (the go-live cost gate) and > 0 at the HIGH spread.

Anything else = **NO EDGE**. On FAIL, no window variants are run to rescue it: no ±1 day, no
event+24h, no tier-2 events, no other markets.

## 7. What each verdict leads to
- **NO EDGE:** the bot stays as it is. Also record that an event-driven switch was tested and
  failed, so the idea is not reopened without new data such as earnings history.
- **PASS:** still not live. The next step is a **log-only** event-day shadow flag on *m*, judged
  prospectively against the go-live criteria: ≥30 IG-native trades, cost ≤ 0.10R, and it counts toward
  max 3 live. Any live-path change gets the full-treatment pre-flight. The live rule would read a
  fixed weekly calendar, not a news API.

## 8. Deliverables
- `scripts/replay_event_day.py`, run in this order:
  1. `--count`: the §5 gate, no R loaded.
  2. The outcome run.
  3. Results written to `data/news_events/event_day_outcomes.json`.
- **Property tests:**
  - an entry's event-day tag depends only on `decision_utc` and `events.csv`, never on a price;
  - a rotated control day never coincides with a real event day of the same currency;
  - a `decision_utc` of 23:59:59 vs 00:00:00 lands on the right UTC date.
- Effort: about half a day. No IG API allowance and no paid data are needed.

## Amendments A1–A6 (2026-10-04, before the count and before any event-day outcome)
- **A1 — HIGH spread.** §6.7 named a HIGH spread, but one was defined only for silver (4.0). EUR/USD
  and Crude HIGH = **1.5× the measured base**: EUR 0.9 pt, Crude 4.5 pt. These markets are re-run
  through `run_gated` at that spread.
- **A2 — p-values.** scipy is not in the venv, so one-sided p uses the normal approximation to t.
  That is valid at the n ≥ 60 floor.
- **A3 — reading §6.**
  - Criterion 4 uses the event-day **total** R (as written).
  - Criteria 5 and 6 use the event-day **mean** R.
  - "Near release" (criterion 5) = tagged in either 09-22 family. Silver's tag is recomputed with
    `rbn.tag_blocked` (USD events, ±30 min).
- **A4 — rotation.**
  - Per market, shifted event days that are real event days for that market are dropped.
  - Control trades exclude real event-day trades, and the "rest" for Δ_k excludes both sets.
  - 52 shifts; p = share of |Δ_k| ≥ |Δ_obs|.
- **A5 — cache check.** The cache must match the Step-1 counts exactly (EUR 1,191, Crude 745, Gold
  1,052, GBP 1,038) before the 2005 filter is applied. Otherwise the run aborts.
- **A6 — code.** `scripts/replay_event_day.py`; properties in `tests/test_event_day_properties.py`
  (4 tests, 2/2 planted mutants caught: rotation not dropping real days; London date in place of the
  UTC date).

## RESULTS (run 2026-10-04) → **NO EDGE on all three; no event-day mode switching**

The gate passed: 492 pooled event-day entries, MDE 0.235R ≤ 0.30, and all three markets have n ≥ 60.
Output is in `data/news_events/event_day_outcomes.json`.

| market | n event-day | mean R | t | rest mean | Δ | halves | ex top-3 total | ex ±30 min | +0.25R slip | HIGH cost | verdict |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|
| **Pooled** | 492 | +0.006 | 0.08 | −0.039 | +0.045 (rotation p 0.64; null 95% −0.20…+0.16) | | | | | | — |
| EUR/USD | 233 | +0.102 | 0.83 (Holm p 0.61) | −0.050 | +0.153 | +0.13 / +0.07 | −4.1R | +0.010 | −0.021 | +0.094 | NO EDGE |
| Crude | 98 | −0.001 | −0.01 | +0.056 | −0.057 | +0.23 / −0.09 | −18.2R | −0.074 | −0.129 | −0.023 | NO EDGE |
| Silver | 161 | −0.128 | −0.94 | −0.093 | −0.035 | +0.01 / −0.24 | −45.4R | −0.039 | −0.246 | −0.170 | NO EDGE |

**Descriptive (live arms, no decision attaches):**
- Gold event-day +0.189 vs other days +0.218 (Δ −0.03, n=155).
- GBP/USD +0.021 vs +0.066 (Δ −0.05, n=205).
- Event days are slightly *worse* for both live arms.

**Reading:**
- **H0 supported, HIGH.** The pooled event-day mean is +0.006R. Δ sits in the middle of the rotation
  null: ordinary days at the same weekday shifted by whole weeks give the same answer.
- EUR/USD has the only positive point estimate, and it is **entirely the ±30-min trades already seen
  on 09-22**. Without them the mean is +0.010R. It also dies when the 3 best trades are removed or
  0.25R of stop slippage is added. That is the contamination §0 anticipated, and the §6.5 guard
  caught it.
- **H1 (catalyst) refuted at day scale.**
- **H2 (whipsaw):** not supported as an effect. Silver and Crude are negative on every day.
- **H3 (calendar artefact):** controlled by the rotation, and nothing was there to explain.
- **Gap (LOW, by design):** earnings and unscheduled headlines remain untested. There is no
  timestamped free history, and for headlines IG's price moves before any feed would.

**Decision (per §7):** the bot stays as it is. A scheduled-event mode switch was tested and failed.
Reopen only with genuinely new data, such as a verified earnings history with an index engine. Per §6,
no window variants (±1 day, event+24h, tier-2) are run.

---

# Audit: live breakout book per EPIC, SELL vs BUY (2026-10-08)

**Question:** the user says breakouts lose mainly when they SELL. Per EPIC: is the short leg broken, or is
this a streak? What should change?

**Hypotheses:**
- **H1:** shorts are structurally worse on some markets.
- **H2:** a bearish-HTF streak plus a stacked USD bet, with no structural effect.
- **H3:** the problem is the market, not the direction (no edge either way).

**Live journal (VPS export, 47 breakout trades 06-22 → 10-08):**
- Lifetime: −£169.46, −8.1R.
- **Since 09-25 (both directions restored): 13 trades, ALL SELL**, 2 wins, −£130.82, −5.0R.
- **The daily trend filter (HTF) has been BEARISH on every live market, so no BUY could fire.**
- 11 of the 13 were the same long-USD bet (Gold, GBP and EUR shorts). `correlation_group` does not
  cover USD.

| live, lifetime | BUY n / R / £ | SELL n / R / £ |
|---|---|---|
| Gold | 7 / +3.48 / +£158.83 | 9 / −5.75 / −£201.24 (1 win) |
| GBP/USD | 5 / −0.87 / −£19.80 | 9 / −6.71 / −£150.95 (0 wins) |
| EUR/USD | — | 6 / +2.95 / +£70.06 (one +4.46R) |
| Crude | 2 / +2.96 / +£65.06 | 2 / −2.00 / −£39.18 |

**21-year Dukascopy replay (live gate, net of costs; `replay_trades.pkl`, 2005 → 2026-09):**

| | BUY mean R (t) | SELL mean R (t) | SELL 2005–15 / 2016–26 | BUY−SELL t |
|---|---|---|---|---|
| Gold | **+0.326 (3.24)** n=614 | +0.047 (0.43) n=415 | +0.47 / **−0.31** | 1.88 |
| GBP/USD | +0.003 (0.04) | +0.115 (1.16) | +0.08 / +0.15 | −0.89 |
| EUR/USD | +0.020 (0.25) | −0.058 (−0.82) | −0.08 / −0.04 | 0.73 |
| Crude | +0.055 (0.48) | +0.039 (0.33) | +0.19 / −0.02 | 0.10 |

**Findings:**
- **Gold:** the whole 21-year edge is the BUY leg. SELL is ≈0 overall and −0.31R per trade over
  2016–26 (2024+ −0.08, n=35).
  - Long-only Gold now rests on 1,029 backtest trades, not on the n=8 streak that produced the
    09-15 restriction. **MEDIUM-HIGH.**
  - Caveat: Gold's long edge may be partly drift. The silver lesson was that random longs beat the
    rule. Gold's BUY leg has not yet been checked against random matched longs (**gap**).
- **GBP/USD:** the backtest says SELL is its *better* side. Live SELL is 0/9.
  - 0.69⁹ = 3.5%, but that is one cell picked from about 8 after the fact.
  - Neither direction has an edge (21-year whole market ≈ +0.06R). **H3, MEDIUM.**
- **EUR/USD and Crude:** no edge in either direction over 21 years. Live results are one or two
  trades' luck. **H3, MEDIUM-HIGH.**
- **Direction is the lever only on Gold.** This matches the 09-22 "long-only everywhere"
  refutation.
- **Other strategies are healthy and correctly flat:**
  - Gold daily-trend: close 4,110 vs 55-day high 4,697.
  - S&P/NASDAQ pullback: above their 5-day lows.

**Recommendations (user decides; each is a live config change):**
1. **Gold breakout → BUY-only** (`allowed_direction="BUY"`), on the 21-year split. Accept idle spells
   while the HTF is bearish: idle beats a ≈0 or −0.3R leg that adds USD exposure.
2. **GBP/USD, EUR/USD and Crude breakout → `breakout-shadow`.** No 21-year edge in either direction.
   They keep logging, and that is cheap to reverse.
3. If any FX stays live, add a USD correlation cap (one long-USD breakout at a time).
4. Keep DXY in shadow and leave both daily strategies alone.
5. Next research: Gold BUY vs random matched longs (is it drift?), pre-registered.

**Decision (user, 2026-10-08):** all four live breakout arms are BUY-only (`45522ec`). The basis
differs by market:
- **Gold:** on the evidence above.
- **GBP/USD, EUR/USD, Crude:** a user test on DEMO. These were recommended for shadow because the
  21-year replay shows no edge either way.

Judge on live BUYs. Blocked SELLs are logged as `Breakout-shadow[direction-restricted]` and resolved
in R, so the short leg stays measured.

---

# Shadow book check per EPIC (2026-10-08)

**Source:** `benched_outcomes`, resolved rows only.
- Breakout-shadow = forward-collected + `-bf` backfill, R net of spread.
- Momentum = `shadow` + `quality`.

| Book | n | mean R | t | sum R |
|---|--:|--:|--:|--:|
| Breakout-shadow | 186 | −0.04 | −0.33 | −7.4 |
| Momentum shadow | 129 | −0.10 | −1.45 | −12.8 |

**Breakout-shadow by EPIC:**
- **Positive:** DXY +1.47 (n=5), NASDAQ +0.37 (n=17), Japan +0.31 (n=19), S&P +0.12 (n=17).
- **About zero:** HK and Wall St +0.02.
- **Negative:** Russell −0.21 (n=16), FTSE −0.47 (n=26, t −2.29), AI Index −0.65 (n=11, t −2.65).
- **Live markets' rows:** EUR/USD −0.51 (n=19), Gold −0.65 (n=5, the direction-restricted SELLs of
  09-15→09-25), GBP/USD +0.44 (n=8), Crude +0.51 (n=5). These are pre-promotion or blocked-side
  rows.
- **By direction:** BUY +0.06 (n=87) vs SELL −0.12 (n=99).

**Momentum shadow by EPIC:**
- NASDAQ −0.58 (n=10, t −2.56), S&P −0.29, HK −0.20, AI −0.26, Japan −0.09.
- Russell −0.01 (n=35), Wall St +0.09 (n=22).

**Reading:**
- No EPIC is near promotion. None has ≥30 IG-native trades, and no positive cell has t > 1.1.
- With about 25 cells, one or two |t| > 2 are expected by chance. The negative ones (FTSE and AI
  breakout, NASDAQ momentum) agree with existing verdicts: index breakout CLOSED (IG-native PF 0.35);
  momentum signal empty.
- DXY's +7.4R is one or two trades. It also fails the cost gate (0.179R) and has a min stop of
  3.6×ATR.

**Next:** keep observing (it is free; API budget is about 2.3k/10k weekly). Re-check per EPIC at n ≥ 30
against pre-registered go-live gates. No action now.

---

# Can DXY breakout pass the cost gate on some timeframe? 21y synthetic-DXY replay (PRE-REGISTRATION, 2026-10-08)

Written before any synthetic DXY series or trade was computed. User: "Can't we fix the cost gate for
DXY?" The gate itself cannot change (`GO_LIVE_CRITERIA.md` §7.4: a gate may not be weakened to admit
a specific market). The only legitimate route is a version of DXY breakout whose **real** cost is
≤ 0.10R **and** which has an edge. Cost in R = (spread + financing) / stop. A slower frame widens the
stop and lengthens the hold, so the test must measure both effects together.

## 0. Already known (disclosed)
- **DXY shadow breakout:** +7.4R on n=5 (mostly one or two trades). That is what prompted this; it is
  not used as evidence.
- **2026-08-13 ≈730d backtest:** 1h DXY breakout PF went HOUR 1.01 → HOUR_4 HTF 1.15 → DAY HTF 1.35
  (n 223 → 126) under the old engine, and pre-09-01 PFs are suspect
  ([[project-backtest-engine-gaps-2026-09]]).
- **Recorded IG spread:** 4.8–5.4 pt. The min stop is 20 pt and 2×ATR(1h) ≈ 21 pt, so the 1h recipe
  pays about 0.25R in spread alone.
- **DFB financing** is about 0.08R/night at a 20-pt stop (sign unverified).
- No outcome of the frames below has been seen on any long history.

## 1. Hypotheses
- **H0:** DXY breakout has no edge at any frame after IG costs.
- **H1:** an edge exists at 1h but costs eat it. The slower frames don't fix it, because financing
  replaces spread.
- **H2:** a slower frame (4h or daily) is net-positive AND passes ≤ 0.10R.
- **H3 (data):** synthetic DXY ≠ IG DXY closely enough to matter. This is checked first (§3) and the
  test aborts if it fails.

## 2. Data
- **Six Dukascopy pairs, m5 BID, 2005-01 → 2026-09:** EURUSD, USDJPY, GBPUSD, USDCAD, USDSEK, USDCHF.
  Four are new downloads (`npx dukascopy-node -t m5`).
- **ICE formula, at every m5 close where all six pairs print:**
  `DXY = 50.14348112 × EURUSD^-0.576 × USDJPY^0.136 × GBPUSD^-0.119 × USDCAD^0.091 × USDSEK^0.042 × USDCHF^0.036`.
  Scaled ×100 to IG points.
- **1h / 4h / daily OHLC** are aggregated from the m5 synthetic, so highs and lows are path-true to 5
  min.
- Daily bars use London dates, matching `src/daily_bars.py`.

## 3. Fidelity gate (outcome-blind: prices only, run BEFORE any trade is computed)
1. Daily returns vs Yahoo `DX-Y.NYB`, 2005–2026: correlation ≥ 0.98 and median |level gap| ≤ 0.5%.
2. 1h returns vs the IG archive `candle_archive/CC.D.DX.USS.IP.jsonl` (07-24 → now): correlation
   ≥ 0.95.

If either fails, the test STOPS and records "synthetic not faithful". No proxy is substituted.

## 4. Frames (three tests, Holm-corrected; parameters fixed, no search)
| frame | engine | entry / exit | stop | gate |
|---|---|---|---|---|
| **1h** (live recipe) | `rbn.run_gated` | Donchian 55 break at bar close, Donchian 27 trail | max(2×ATR14, 20 pt) | DAY HTF agrees |
| **4h** | `rbn.run_gated` on 4h bars | same N / M / k | max(2×ATR14, 20 pt) | DAY HTF agrees |
| **Daily** | `src/daily_trend.replay` recipe, made symmetric | Donchian 55 entry, 20 exit | 2×ATR20 | none (as Gold daily-trend) |

- Both directions on every frame.
- Trading window 23→21 UTC (the DXY config).
- One position at a time per frame.
- **Daily harness check:** the long side must reproduce `daily_trend.replay`'s trade list exactly on
  the same bars before the short side is trusted.

## 5. Costs (fixed before outcomes)
- **Spread:** base **5.0 pt** (recorded 4.8–5.4). LOW 3.0, HIGH **7.1** (the old derived figure).
  - A single amendment is allowed BEFORE outcomes if an in-hours spread measurement, taken in the
    container, differs by more than 1 pt.
- **Financing per calendar night** on notional = entry price:
  - Long pays US 3m (FRED `IR3TIB01USM156N`, cached) + 2.5%.
  - Short pays 2.5% − US 3m (a credit when the rate is above 2.5%). This is the IG index-DFB model,
    confirmed for indices at 7.20%/yr ([[project-index-dfb-financing-measured-2026-09]]).
  - **HIGH-cost case:** both directions pay US 3m + 2.5%, which covers the unverified sign.
- **Cost per trade** = (spread + financing) / stop, in R. Reported per frame as mean and median.

## 6. Power (outcome-blind)
- Count entries per frame first.
- MDE = 2.49 × σ / √n with σ = 2.1 (prior). For example n=150 → 0.43R, n=600 → 0.21R.
- **Any frame with n < 80 is reported but cannot PASS.**

## 7. PASS per frame requires ALL of:
1. Mean net R > 0, Holm-corrected one-sided p ≤ 0.05 across the three frames.
2. Mean net R > 0 in both halves (2005–15, 2016–26).
3. Total net R > 0 after removing the 10 best trades.
4. **Mean all-in cost ≤ 0.10R** (the go-live gate, unchanged).
5. Mean net R > 0 at HIGH cost.
6. **Beats random timing:** mean net R is above the 95th percentile of 500 runs with random entry
   bars. Each run keeps the same direction mix, entry count per year, stop rule, exit rule and costs.
   This is the silver lesson: drift is not timing.

FAIL on every frame ⇒ **DXY breakout is closed**. No other N, k, M or frame is tried on this history.

## 8. Reported regardless (do not change the verdict)
- **Tradeability at IG minimum size (£1/pt, to be verified in the container):**
  - share of 1h/4h trades whose stop × £1 exceeds the £45 intraday cap;
  - share of daily trades over the £250 daily-trend cap.
- **Trades per year per frame.** G3 needs ≥ 30 IG-native trades. A daily frame at about 10 a year
  would need about 3 years of shadow, or a Tier-2 admission on backtest evidence (as Gold daily-trend
  had, which §7 allows only as written).
- **Overlap with EUR/USD exposure** (DXY is 57.6% EUR): correlation of daily P&L with the EUR/USD
  breakout replay.

## 9. What each verdict leads to
- **FAIL:** DXY stays in breakout-shadow, closed as a candidate. Memory and notes are updated.
- **PASS on a frame:** it is still not live. That frame gets a shadow implementation (a live-path
  change, so a full pre-flight), and then the go-live gates as written. Options:
  - 4h needs a 4h frame in the breakout path.
  - Daily needs shorts in `src/daily_trend.py` and a DXY daily-trend config.
  - The dated-future route (no financing) is NOT pursued unless the only failing criterion is
    financing cost. If so, it is noted as an option needing a rollover handler first.

## 10. Deliverables
- `scripts/build_synthetic_dxy.py`: download + build + the §3 fidelity gate. Writes
  `data/news_events/dukascopy/dxy_synth_{m5,h1,h4,d1}.csv`.
- `scripts/replay_dxy_frames.py`: run in this order:
  1. `--count` (§6);
  2. `--outcomes`;
  3. random-timing null.
- Property tests:
  - the synthetic bar at t uses no component price after t;
  - the daily symmetric engine's long side equals `daily_trend.replay`;
  - the random-timing null never places an entry inside an open trade.
- No IG API allowance needed, except one `get_market_info` for the min size and spread (in the
  container).

## Amendments D1–D6 (2026-10-08, before any DXY price or trade was loaded)
- **D1 — data source.** Dukascopy's free feed is throttled. This Mac got HTTP 429, then the VPS got
  202s, and their instructions now point to a Requester-Pays S3 bucket. The user chose to run the
  **daily frame now on real DXY daily bars** and fetch free HistData m1 for the 1h/4h frames later,
  under their own amendment.
  - Daily data: Yahoo `DX-Y.NYB` daily OHLC 2004-01 → 2026-09-22, scaled ×100 to IG points. It is
    the real ICE index, so it is better than a synthetic one.
  - Bar dates are the ICE/NY session, not London. Accepted, because the strategy acts on daily
    closes.
- **D2 — fidelity gate (daily, replaces §3.1).** Daily returns vs the IG archive
  (`candle_archive/CC.D.DX.USS.IP.jsonl` 15m → daily closes at the ICE close hour, 07-24 → now) must
  correlate ≥ 0.95, with median |level gap| ≤ 1.0%. The DFB embeds basis, hence 1.0% rather than 0.5%.
  If it fails, the test stops.
- **D3 — Holm with frames not yet run.** The family stays at 3 frames. While 1h and 4h are unrun,
  the daily frame is judged at the strictest Holm step: **one-sided p ≤ 0.0167**. Its verdict does
  not get easier later.
- **D4 — symmetric daily engine.**
  - Flat: long when close > 55-bar high; short when close < 55-bar low.
  - In position: only the exit rule applies (long exits on close < 20-bar low, short on close > 20-bar
    high); no reversal.
  - Stop at fill ∓ 2×ATR20 (Wilder), checked every bar including the fill bar, with gaps filled at
    the open. Signal on close, fill at the next open (as `daily_trend.replay`).
  - **Harness:** with shorts disabled, the trade list must equal `daily_trend.replay`'s exactly.
- **D5 — R.** R = (gross − spread − financing) / (2×ATR at entry), where nights = calendar days held.
- **D6 — random-timing null.** 500 runs. In each run, every bar on which the strategy is flat in
  year *y* enters with probability n_y / flat_bars_y. Direction is drawn with the observed BUY share,
  and the same stop, exit and costs apply. This matches the entry count per year and the direction
  mix in expectation. The PASS bar is the 95th percentile of the null mean R.

## RESULTS — daily frame (run 2026-10-08) → **FAIL on every criterion. DXY breakout is CLOSED.**

**Setup:**
- Fidelity gate (D2) PASSED: Yahoo vs IG DFB daily returns correlate at 0.988 over 25 days, median
  level gap 0.29%.
- Harness: the long side equals `daily_trend.replay` exactly (46 trades).
- Count: n=89 (45 BUY / 44 SELL), 4.1 a year, MDE 0.55R. That is low power, as disclosed.

| | value | criterion |
|---|---|---|
| mean net R | +0.087 (t 0.23, p 0.41) | ✗ needs p ≤ 0.0167 |
| halves | **+0.72 / −0.38** | ✗ sign flips |
| total ex top-10 | **−56.1R** (total +7.7R) | ✗ the whole result is ten trades |
| **mean all-in cost** | **0.282R** (median 0.145): spread only 0.046R, the rest is financing over a 44-night mean hold | ✗ gate is ≤ 0.10R |
| HIGH cost | −0.134R | ✗ |
| random timing | null median −0.06, q95 +0.24, null p 0.20 | ✗ |

By direction: BUY +0.29R (t 0.41), SELL −0.12R (t −0.56). Only 1.1% of stops exceed the £250 daily
cap (median stop 117 pt).

**Mechanism (HIGH):** the slower frame did cut the spread from about 0.25R to 0.05R, as predicted.
But financing replaced it, so H1 is supported.

**1h / 4h are not run: they cannot pass criterion 4 arithmetically.** Measured on IG's own DXY bars
(09-03 → 10-08):
- 1h: ATR14 8.9 → the stop is floor-bound at 20 pt → spread alone **0.25R** (0.15R even at 3 pt).
- 4h: ATR14 16.7 → stop 33 pt → spread alone **0.15R** at 5 pt. At an optimistic 3 pt it is 0.09R,
  leaving 0.01R for financing, which is 1.77 pt a night for longs (≈ 0.05R a night).

No edge result can rescue a cost-gate failure, so the HistData fetch is not worth doing. **H0/H1
supported, HIGH. DXY breakout is closed as a live candidate.** It stays in breakout-shadow as an
observer only. Per §7, no other N, k, M or frame is tried.

---

# Does ATR "rolling over" tell us when to tighten the breakout trail? (PRE-REGISTRATION, 2026-10-10)

Written BEFORE any outcome of the new arms was computed. User question 2026-10-10: on breakout EPICs
with the Donchian trail, "can we look at ATR when it changes or evens out? When a breakout runs well
we give back profit almost every time."

## 0. Already known (disclosed)
- The give-back is structural: the only exit is the 27h Donchian low, which is below the peak by
  construction. Not in dispute.
- 2026-08-13: Gold, Yahoo 730d — lock / partial / tighten triggered by PROFIT alone all lost
  (best −4.0R, worst −30R); 84% of the profit was three trades. 2026-06: forex lock=0.5 lost.
- NOT tested before: any rule conditioned on the VOLATILITY state, any chandelier (ATR-distance)
  trail, any exit rule on the 21y Dukascopy set, any exit rule under the BUY-only live config.
- My prior: FAIL is more likely than PASS (tail-clipping family). Stated so it cannot steer the design.

## 1. Sub-questions
a. How much is given back, measured (MFE vs exit R)? Descriptive.
b. Does an ATR roll-over during a profitable trade predict that holding on is worth ≤ 0?
c. Does acting on it beat the naked trail net of costs AND re-entries?
d. Does ATR add anything over tightening on profit alone (the already-refuted rule)?

## 2. Hypotheses
- **H1 (exhaustion):** ATR expands in the run and contracts when it is over; tightening then keeps
  profit without cutting the trades that keep running.
- **H2 (consolidation):** ATR also contracts in the pauses INSIDE the big trends; tightening there
  exits the tail trades early → loses.
- **H0:** ATR state carries no information about the remaining path; any gain/loss equals that of
  tightening at the same profit level without looking at ATR.

## 3. Data & engine (fixed)
Dukascopy 1h BID 2004-06→2026-09 (WTI from 2012), `scripts/replay_breakout_news.py` engine and costs
unchanged (N55, 2×ATR14 stop, M27 trail, DAY HTF gate, trading hours, measured spread + financing,
one position at a time, every re-entry pays full cost). Entries from 2005-01-01.
**Primary population: BUY-only on all four markets (the live config since `45522ec`).** Both
directions reported as robustness only. Fidelity gate before anything else: the baseline arm with
both directions must reproduce `replay_trades.pkl` trade-for-trade.

## 4. Definitions (fixed; all evaluated on CLOSED bars, in force from the next bar)
- "Runs well": MFE since entry ≥ **1R** (primary; 1R = the initial stop = 2×ATR). Secondary: 2R.
- **A — roll-over (PRIMARY signal):** ATR14 ≤ 0.80 × the highest ATR14 seen since entry.
- **B — flattening:** ATR14 lower than it was 5 bars earlier.
- Trigger = first closed bar where "runs well" AND the signal are both true; latched for the trade.
- **Tighten** = trail channel M 27 → 8 bars from the trigger on (the m8 of the 08-13 test).
- **Chandelier (C):** once "runs well", stop = max(Donchian-27 level, highest high since entry −
  3×ATR14), ratchet-only. Needs no trigger: it tightens by itself as ATR contracts.
- **Exit:** leave at the next bar's open after the trigger.

## 5. Arms
0 baseline · P1/P2 profit-only tighten at 1R/2R (CONTROL — no ATR) · **A1 roll-over+tighten at 1R
(PRIMARY)** · A2 same at 2R · B1/B2 flattening+tighten · C1/C2 chandelier · X1 roll-over+exit at 1R.
Nine non-baseline arms; only A1 decides the verdict. No other threshold, multiplier or M is run.

## 6. Statistic
Net R per calendar quarter of entry, per arm. Δ = Σ(arm) − Σ(baseline), pooled over four markets.
CI: bootstrap of the quarterly differences (10,000 resamples, seed 0), 95%.

## 7. PASS (A1) requires ALL of:
1. Δ vs baseline > 0 and the 95% CI excludes 0.
2. Δ vs the profit-only control P1 > 0 and its CI excludes 0 (ATR must add information).
3. Δ vs baseline > 0 in both halves (2005–15, 2016–26).
4. Δ vs baseline > 0 on Gold alone (the only arm with a measured edge).
5. Δ vs baseline still > 0 after deleting the 3 quarters with the largest Δ.
FAIL on any ⇒ no ATR exit rule; no variant is run to rescue it.
PASS ⇒ log-only shadow tag on live trades first; an order-path change needs its own pre-flight.

## 8. Outcome-blind gate
Before outcomes: count trades reaching 1R/2R and triggers fired per arm (counts only). A1 must fire
on ≥ 100 BUY trades pooled, else declared underpowered.

## 9. Reported regardless
Sub-question (a) give-back table; (b) continuation value from the A1 trigger bar on BASELINE trades
(baseline exit − trigger close, in R), split by triggered-vs-not at matched MFE; per-market and
both-direction tables; win rate and largest winner per arm.

## RESULTS (run 2026-10-10) → **FAIL, 0 of 5. No ATR-conditioned exit.** Confidence HIGH.

`scripts/replay_breakout_atr_exit.py` (`--count` first, then `--outcomes`; output in
`data/news_events/atr_exit_outcomes.json`). Fidelity gate: baseline reproduced all 4,026 trades of
`replay_trades.pkl` exactly. Outcome-blind count: 2,120 BUY-only trades, 1,094 reach 1R, A1 fires on
1,012 of them (gate ≥100: pass). Note what that count already says: the roll-over fires on 93% of
runners, so it chooses WHEN to tighten, hardly WHETHER.

### (a) The give-back is real (baseline, BUY-only, the 1,105 trades that reached +1R)
Median peak +2.49R, median exit +0.59R gross: the median runner keeps 24% of its best level, and
35% of them close at or below zero. Gold keeps most (32%), Crude least (16%). HIGH.

### (b) Continuation value from the trigger bar (baseline trades held to the normal trail)
| measured from | n | mean R | SE | median R | share > 0 |
|---|---|---|---|---|---|
| first bar at +1R (no ATR) | 1,094 | +0.219 | 0.078 | −0.429 | 40% |
| A1 roll-over bar | 1,012 | +0.141 | 0.072 | −0.434 | 37% |
| B1 flattening bar | 1,018 | +0.154 | 0.076 | −0.444 | 36% |

From the moment ATR rolls over, holding on LOSES 63% of the time (median −0.43R) and is still worth
+0.14R on average. That is the whole story: the typical case is a give-back, the mean is the tail.

### (c)/(d) Acting on it — BUY-only, net R over 21 years (baseline +235.6R, n 2,120, WR 33%, max +24.0R)
| arm | n | net R | Δ vs baseline | 95% CI | WR | Gold Δ |
|---|---|---|---|---|---|---|
| P1 profit-only tighten (control) | 2,899 | +121.8 | −113.7 | −246…+15 | 42% | −79.9 |
| **A1 roll-over + tighten (PRIMARY)** | 2,856 | +136.5 | **−99.1** | −217…+18 | 41% | −66.7 |
| A2 (2R) | 2,547 | +150.5 | −85.1 | −189…+18 | 34% | −55.2 |
| B1 / B2 flattening | 2,867 / 2,559 | +122.1 / +127.2 | −113.5 / −108.4 | B2 excl. 0 | 42 / 35% | −76.2 / −66.7 |
| C1 / C2 chandelier 3×ATR | 2,726 / 2,487 | +165.9 / +196.9 | −69.7 / −38.7 | incl. 0 | 42 / 36% | −60.2 / −38.2 |
| X1 roll-over + exit | 3,393 | +67.1 | −168.5 | −288…−53 | 43% | −91.3 |

Criteria for A1: (1) Δ>0, CI excl. 0 ✗ (−99.1) · (2) beats control ✗ (+14.7R, CI −17…+49: ATR adds
nothing measurable over tightening blind) · (3) both halves ✗ (−91.6 / −7.5) · (4) Gold ✗ (−66.7) ·
(5) ex-top-3 quarters ✗ (−134.2). Every one of the nine arms is negative; both-directions run agrees
(A1 −161.6R, CI −303…−20).

### Self-critique
- CIs for most arms include 0, so "tightening loses" is not individually significant per arm; what is
  HIGH-confidence is that nothing is positive (9/9 negative, both populations, Gold negative in all).
- EUR/USD is positive in every BUY-only arm (+4…+22R). Post-hoc cell, flips negative with both
  directions, and EUR/USD has no baseline edge. Not actionable.
- Chandelier C2 is the least bad (−38.7R, max win cut 24.0 → 13.9R). Still negative on Gold.
- Costs are not the reason: arms trade 17–60% more often, but mean R per trade halves too.
- Not tested: a rule that only REPORTS (e.g. a Telegram note) — no P&L effect by construction.

### Conclusion
- Most supported: **H2 (consolidation)** with H0 on the ATR information — ATR contracts in the pauses
  inside the big trends as well as at the end of runs, so it cannot tell them apart.
- Ruled out: H1 (exhaustion) in every form tried: tighten, chandelier, outright exit; 1R and 2R.
- Open: nothing on this history. Per §7 no other threshold/multiplier/M is run.
- Next action: none in the bot. Naked Donchian-27 trail stays.

### Follow-up 2026-10-10: SELL-only population (descriptive, NOT pre-registered; user asked)
Same arms, engine taking SELL breaks only. Baseline +54.7R over 1,829 trades (+0.03R/trade; GBP/USD
+56.2, Gold +19.4, Crude +13.3, EUR/USD −34.2). All nine arms negative: A1 −62.6R (CI −144…+17, both
halves negative: −26.6 / −36.0), P1 −64.7, B1 −55.2, C1 −74.7, X1 −54.4; the 2R versions −13…−29R.
Give-back is worse than on longs: 934 runners, median peak +2.38R, median exit +0.38R (keep 18%),
39% close ≤ 0. Continuation from the A1 bar: mean +0.057R (SE 0.080), median −0.57R, 32% positive —
i.e. on shorts, holding past the roll-over is worth ≈0, yet tightening still loses because the
freed slot re-enters a ≈0-edge trade and pays cost again. Post-hoc cells not to chase: Crude 2R arms
+10…+17R, Gold X1 +18.3R. MEDIUM (not pre-registered; CIs include 0).

---

# 2026-10-30 — "Strategy completely wrong?" Where the live losses come from

**Question.** The user reports "big loser after big loser". Is the strategy broken, or is it something more specific?

**Hypotheses.** H1: the whole approach has no edge. H2: losses come from specific arms already shown to have ≈0 edge. H3: an execution or sizing bug.

**Evidence (VPS journal, read-only, 2026-10-30).**
- Lifetime: 373 closed trades, −£636.33. Most of it comes from retired eras (the March "default" set, momentum, indices). Bucket by era before reading it.
- Since 09-09: breakout SELL 19 trades −10.4R / −£296; breakout BUY 6 trades +0.84R; pullback 3 trades +0.27R; indices 3 trades −0.88R.
- October was −£244.51 with 3 wins in 17. Most of it was SELLs between 10-01 and 10-08, before BUY-only (`45522ec`).
- Since BUY-only (10-08), 7 closed trades for −£99.8: Crude BUY ×4 −£39.9, GBP BUY −£22.1, NASDAQ pullback −£43.0, S&P pullback +£5.1. One GBP BUY is open.
- Live breakout by arm, all time: Gold BUY +3.48R (n 7) is the only clearly positive arm. Gold SELL −5.75R and GBP SELL −6.71R are both now off.
- Gold has not fired since 08-19. HTF is BEARISH and BUY-only correctly stands aside. Daily-trend state is HOLD.
- Losses are ~1R each (£17–£44), as designed. No oversized losers, so H3 is not supported.
- Shadow since 09-09: no arm is both positive and promotable. DXY BUY +7.17R n=6 is closed on cost; GBP SELL +5.75R n=3 is noise.
- Against GO_LIVE_CRITERIA.md: GBP/USD fails G1 (cost 0.146R). GBP, EUR and Crude all fail G3 (n<30). The live set is over the 3-market cap.

**Confidence.** H2 is HIGH: the loss is concentrated in arms with ≈0 or negative measured edge. H1 is MEDIUM-HIGH for everything except Gold BUY and the S&P/NASDAQ pullback. H3 is LOW.

**Next.** Proposed demoting GBP, EUR and Crude breakout to shadow (a tightening, so §7 is not triggered). Awaiting the user's decision. LEARNING_ENHANCEMENT.md was reviewed; see the chat reply for its conflicts.

---

# 2026-11-13 — Break-even stop on the S&P pullback arm

**Question.** The user holds S&P pullback #376 at about +1.4R with a fixed stop 3×ATR below entry and asks whether moving the stop to break-even after X profit has merit. Sub-questions: (Q1) how often does a trade that reached +X R end at a loss; (Q2) does a break-even stop raise net R; (Q3) does it lower risk (drawdown, worst year) even if it does not raise R.

**Hypotheses.** H1: BE helps, because give-backs from +X R are common and large. H2: BE hurts, because this is a mean-reversion entry whose winners routinely revisit the entry before working, so BE converts winners to scratches. H3: no measurable difference in mean R, but a smaller drawdown (a risk trade-off, not an edge).

**Pre-registration (written before the run).** Data `data/backtest_cache/GSPC_1d_full.csv`, 1985→2026-09, costs as `scripts/spy_pullback_walkforward.py` (0.6pt spread, (bench+2.5%)/365 per night), R = 2×ATR20 at entry. Baseline = live 5/5/10/200, 3×ATR stop. Arms: trigger X ∈ {0.5, 1.0, 1.5, 2.0}R, two trigger modes — C: session close ≥ entry + X·R (what the 21:05 job could do); H: session high ≥ entry + X·R (an intraday manager). In both the stop moves to entry from the NEXT bar; fill min(open, entry). Full engine re-run per arm (a scratched trade frees the slot). 8 arms. PASS = total net R above baseline in BOTH halves (1985–2003, 2004–26) AND a bootstrap 95% CI on the mean per-year R difference that excludes 0. No variants after the fact. Risk metrics (max DD, worst year, trade SD) are reported for H3 but do not make a PASS.

**Evidence (`scripts/pullback_breakeven_test.py`, engine parity with `src.pullback.replay` exact, 363 trades).**
- Q1 give-back, baseline: of 157 trades that reached +0.5R at a close, 15.3% ended ≤0 (mean final +0.72R). Of 31 that reached +1.0R, 6.5% (2 trades) ended ≤0 (mean final +1.23R). Only 3 of 363 ever closed at +1.5R; none at +2.0R.
- Q2 net R, baseline 73.8R total, +0.203R/trade, PF as before. Close-triggered: 0.5R 73.9R (H1 +5.3 / H2 −5.2), 1.0R 71.0R, 1.5R 72.9R, 2.0R identical (never arms). High-triggered: 0.5R 63.2R (H2 −15.8), 1.0R 69.9R, 1.5R 72.9R, 2.0R identical. **8/8 FAIL**; no arm beats baseline in both halves, every yearly-difference CI includes 0.
- Q3 risk: max DD −9.2R baseline vs −8.0R (C 0.5R, H 1.0R) and −8.6R (H 0.5R); worst year unchanged at −6.6R except H 0.5R −5.9R. Hit rate falls 69% → 63% / 54% on the 0.5R arms.

**Confidence.** H1 REFUTED — HIGH that BE adds no R on this rule at daily resolution. H2 supported for low triggers (MEDIUM: H 0.5R costs 10.6R but its CI includes 0). H3: at most a ~1R smaller drawdown on two arms, MEDIUM-LOW, not consistent across arms.

**Self-critique / gaps.** Daily bars: the stop moves from the bar AFTER the trigger, so a same-day intraday reversal through entry is not modelled (that would add scratches, not remove them). S&P only; NASDAQ not run. Yahoo cash bars, not IG session bars.

**Conclusion.** No break-even stop on the pullback arm. The losses in this rule come from trades that never get far into profit, which BE cannot touch; trades that do reach +1R almost always finish positive anyway. Not to be re-run with other trigger levels.

## 2026-11-18 — "Why doesn't the bot short and win in the sell-off?" (discussion, no change)

**Question:** S&P pullback #376 gave back ~+1R of open profit; would shorts have made money in the 10-28 → 11-17 decline?
**Hypotheses:** (a) shorts are switched off and would have won; (b) the bot's short signals fired in shadow and lost; (c) mixed by asset class.
**Evidence (journal `benched_outcomes`, resolved only):**
- Since 10-08, index SELL: breakout-shadow −4.27R (n=30, 10 wins), momentum shadow −5.18R (n=33). Since 11-02: −5.07R (n=10) and −0.86R (n=17).
- Gold SELL breakout-shadow since 10-08: +8.08R over 5 (−0.47, −1.0, +3.79, +1.19, +4.57), one open from 3821.7. FX SELL +0.85R (n=11), almost all one EUR trade (+6.46R).
- Index BUY breakout-shadow −14.47R (n=17) — the gates kept the bot out of these.
- Move size: S&P 7783 (10-28 high) → 7366 (11-17 close) = −5.4%; NASDAQ −9.5%; Gold 4147 → 3849 = −7%.
- #376: entry 7337.86 (11-05), £0.54/pt, stop 277.7. Best close 7621 (11-12) ≈ +£153; 11-17 close 7366 ≈ +£15. Exit (close > prior 5-session high) never triggered because the 11-05 entry bar's 7710 high sat in the window.
**Confidence:** (c) HIGH for "index shorts lost in this decline"; LOW that Gold shorts are an edge (n=5, 21y audit −0.31R 2016-26, t n/a at this n).
**Next:** carry Gold SELL shadow tally into the 12-09 review; no change before then (user decision 10-25 / 11-02).
**Decision 2026-11-18 (user, same day):** "Turn on Gold shorts for the breakout" — `allowed_direction` removed from Gold; live 1h breakout trades both directions (SELL needs HTF=BEARISH), exit unchanged (2xATR stop + 27-bar Donchian trail, no TP). DEMO test against the 21y evidence; judge the short leg at the 12-09 review on shorts taken from today.

## 2026-11-20 — Faster Donchian trail for Gold breakout SHORTS (PRE-REGISTERED before any outcome was seen)

**Question (user, 11-20):** #378 short is +4R with the M27 trail still at break-even. Gold falls faster than it rises — does a faster trail suit the short leg? All earlier exit tests (08-xx profit-protect, 10-10 ATR arms) were BUY-only.
**Sub-questions:** (1) does M13 beat M27 on Gold SELLs over 21y; (2) is the short leg worth trading under ANY trail; (3) is any gain one parameter / one era / a few quarters.
**Hypotheses:** H1 a faster trail keeps more of fast declines; H0 it clips the tail like every other tightening tested; H2 the short leg has no edge whatever the trail.
**Design:** `scripts/replay_gold_short_trail.py`. Engine = `replay_breakout_atr_exit.run` logic with M as a parameter (M=27 must reproduce that script's baseline SELL trades exactly). Gold only, SELL only, live config (N55, 2xATR stop, DAY HTF=BEARISH, trading hours), Dukascopy 1h 2005-01-01 → 2026-08-31, net of spread + financing. Arms: **M27 (base), M20, M13 (PRIMARY), M8**. No other M, no stop variants, no profit-conditioned tightening.
**Statistic:** quarterly net-R difference vs base, 10k bootstrap over quarters (same as 10-10).
**Power gate (outcome-blind `--count`):** base Gold SELL n ≥ 100.
**Criteria — PASS needs 5/5:**
1. Δ(M13 − M27) > 0 and 95% CI excludes 0
2. M13 own mean R > 0 with t ≥ 2.0 (the short leg is worth trading at all)
3. Δ > 0 in both halves (2005-15, 2016-26)
4. Δ > 0 after dropping the 3 best quarters
5. M8 and M20 both Δ > 0 (not a single-parameter spike)
**Decision rule:** PASS → propose M13-for-shorts at the 12-09 review (no deploy before). FAIL → keep M27; no further M variants on this history. Criterion 2 is reported for all four arms regardless.
**Exploratory (labelled as such, no decision attached):** why the 8 closed live Gold SELL losers (09-09 → 11-18) lost — per trade from the IG 5m archive: entry vs break level, time to stop, MFE before the stop, and where price stood 24h/72h/5d later in R. Competing explanations: (a) late/chased entry, (b) right direction, stop inside the noise, (c) false break that reversed.

### RESULT 2026-11-20 — FAIL 0/5 (`scripts/replay_gold_short_trail.py --outcomes`, `data/news_events/gold_short_trail_outcomes.json`)
Fidelity: M27 reproduces the 10-10 engine's 415 Gold SELL trades exactly. Data 2005-01-01 → 2026-08-31.

| Arm | n | net R | mean R | t | win % | 2005-15 | 2016-26 | Δ vs M27 (95% CI) | runner kept share |
|---|---|---|---|---|---|---|---|---|---|
| M27 (live) | 415 | +19.44 | +0.047 | 0.43 | 29.9 | +88.83 | −69.38 | — | 0.18 |
| M20 | 481 | +22.69 | +0.047 | 0.50 | 32.4 | +85.34 | −62.65 | +3.25 (−33…+40) | 0.26 |
| **M13 (primary)** | 557 | +12.18 | +0.022 | 0.29 | 33.4 | +75.45 | −62.13 | **−7.26 (−55…+39)** | 0.32 |
| M8 | 632 | +19.24 | +0.030 | 0.47 | 34.2 | +60.39 | −40.02 | −0.20 (−53…+53) | 0.40 |

Criteria: 1 ✗ (Δ −7.26, CI spans 0) · 2 ✗ (t 0.29) · 3 ✗ (halves −14.51 / +7.25) · 4 ✗ (−24.66 without top-3 quarters) · 5 ✗ (M8 −0.20).
**Reading (HIGH):** a faster trail keeps more of each runner (kept share 0.18 → 0.40) and wins more often, but total R does not move — more, smaller trades. H0/H2 supported: no trail makes the short leg significant (t 0.29–0.50 in all four arms), and every arm is negative over 2016-26. BUY M27 under the same engine: +200.19R, t 3.24, positive in both halves. **Decision per the rule: keep M27; no further M variants.**

### Exploratory — why the 8 live Gold SELL losers lost (IG 5m archive; n=8, descriptive only, LOW-MEDIUM)
All eight closed at the initial 2xATR stop (33–44 pts ≈ 0.8–1.0% of price). Entry rule identical to the winners (#354 +£55.93, #378 open ≈ +4R, shadow +8.08R/5).
- **4 of 8 never worked at all:** #345, #360, #361, #377 had MFE ≤ 0.07R and were stopped in 0.8–4.5h — immediate snap-back from the break.
- **Direction was right, the path was not:** in 7 of 8, price traded ≥1R BELOW the entry within 5 days of the stop-out (median ~2R). Only #365 (10-07) was simply wrong.
- **Entries came after an extended fall:** price had already dropped 0.95–3.8R (1–4 stop-widths) in the 24h before entry — a 55-bar-low break is by construction a sale into a stretched move, and the rebound exceeded 2xATR.
- Entry vs break level: −0.46R…+0.41R, no pattern (not a "chased entry" story).
- **Base rate (21y, same engine):** 52% of SELLs end at the initial stop; 48% of those stopped SELLs then see price go 1R beyond entry within 120 bars (BUY: 59%). So "stopped, then right" is the normal texture of this strategy on both sides, not a short-side defect; 7/8 live is above base rate on a tiny n.
- Explanation (b) "right direction, stop inside the noise" fits 7/8; (a) late entry: no; (c) plain false break: 1/8.
**Not tested (and not to be inferred from n=8):** a wider stop for shorts. All-signals tally since 09-09 (live + direction-restricted shadow + open #378): ≈ +5R over 15, all of it from 3 trades.
**Open question for 12-09:** keep or re-close the short leg — judged on shorts taken from 11-18, per the 11-18 decision.

## 2026-11-20 — Wider initial stop for Gold breakout SHORTS (PRE-REGISTERED before any outcome was seen)

**Question (user, 11-20):** 7 of 8 live Gold SELL losers were stopped by a rebound and then proved right. Does a wider initial stop fix the short leg?
**Hypotheses:** H1 a wider stop survives the post-break rebound and converts stopped-then-right trades into winners; H0 the extra room costs as much as it saves once risk is normalised (each loss is bigger / size is smaller); H2 the short leg has no edge at any stop width.
**Design:** `scripts/replay_gold_short_trail.py --stop-count / --stop-outcomes`. Same engine, Gold SELL only, N55, M27 trail (unchanged — the 11-20 trail test closed that), DAY HTF=BEARISH, 2005-01-01 → 2026-08-31, net of spread + financing. Arms, stop = k×ATR14: **k=2.0 (base, live), 2.5, 3.0 (PRIMARY), 4.0**. No other k, no trail changes, no entry changes.
**Primary metric:** R in each arm's OWN stop units (constant £ risk per trade — the honest comparison; a wider stop means a smaller position). Quarterly net-R difference vs base, 10k bootstrap over quarters.
**Secondary, reported regardless:** fixed-size result (net points ÷ the base 2×ATR stop) — what a £1/pt minimum-size position would actually bank; and the share of entries whose stop would exceed the £45 risk cap at IG's £1/pt minimum (those are SKIPPED live, so a wider stop cannot be deployed without raising the cap).
**Criteria — PASS needs 5/5:**
1. Δ(k3.0 − k2.0) > 0 and 95% CI excludes 0
2. k3.0 own mean R > 0 with t ≥ 2.0
3. Δ > 0 in both halves (2005-15, 2016-26)
4. Δ > 0 after dropping the 3 best quarters
5. k2.5 and k4.0 both Δ > 0
**Decision rule:** PASS → propose at the 12-09 review together with the cap question. FAIL → keep 2×ATR; no further stop variants for Gold shorts on this history.

### RESULT 2026-11-20 — FAIL 0/5 (`scripts/replay_gold_short_trail.py --stop-outcomes`, `data/news_events/gold_short_stop_outcomes.json`)
| Stop | n | net R (own-stop units) | t | win % | ended at initial stop | 2005-15 | 2016-26 | Δ vs 2×ATR (95% CI) | fixed £1/pt net (base-R) | over £45 cap since 2025 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.0×ATR (live) | 415 | +19.44 | 0.43 | 29.9 | 52.0% | +88.83 | −69.38 | — | +19.44 | 21.7% |
| 2.5×ATR | 393 | +10.01 | 0.27 | 32.1 | 42.5% | +68.92 | −58.91 | −9.44 (−33…+14) | +12.51 | 47.8% |
| **3.0×ATR (primary)** | 378 | +8.03 | 0.26 | 33.6 | 32.0% | +57.53 | −49.50 | **−11.41 (−47…+22)** | +12.05 | 72.7% |
| 4.0×ATR | 369 | +2.74 | 0.11 | 34.7 | 16.5% | +40.68 | −37.95 | −16.71 (−67…+28) | +5.48 | 77.3% |

Criteria: 1 ✗ · 2 ✗ (t 0.26) · 3 ✗ (halves −31.30 / +19.89) · 4 ✗ (−22.70) · 5 ✗ (both neighbours negative).
**Reading (HIGH):** a wider stop does what it says — far fewer trades end at the initial stop (52% → 16.5%) and the "stopped, then right" share falls (48% → 28%) — but net R falls monotonically with stop width, in risk-normalised AND fixed-size terms. The saved trades do not pay for the bigger losses on the ones that still fail. Every arm is negative over 2016-26. Also undeployable as-is: at IG's £1/pt minimum, 73% of 3×ATR entries since 2025 would exceed the £45 cap and be skipped. H0/H2 supported. **Decision per the rule: keep 2×ATR; no further stop variants for Gold shorts.**
**Combined with the trail test (same day):** neither exit lever (trail length 8–27, stop 2–4×ATR) gives the Gold short leg a t above 0.50. The short leg's problem is the entry population, not trade management.

## 2026-11-20 — Sell the REBOUND after a bearish break, Gold shorts (PRE-REGISTERED before any outcome was seen)

**Question (user, 11-20):** in 7 of 8 live Gold SELL losers price bounced more than a stop-width and then fell through the entry. Is the short edge in the rebound entry rather than the break entry? Trail (M8–27) and stop (2–4×ATR) are closed (both 0/5 today).
**Hypotheses:** H1 entering on the bounce gives a better price and sidesteps the snap-back, producing a real short edge; H0 the bounce entry misses the runaway declines that carry the tail and catches the breaks that are failing; H2 no short edge whatever the entry (prior: Gold 5m momentum pullback entry was negative both ways, 2026-07).
**ONE rule, fixed here (`scripts/replay_gold_short_rebound.py`):**
- Signal bar i = the live break condition exactly (low[i] ≤ prior 55-bar low, DAY HTF = BEARISH, inside trading hours, ATR14 valid).
- At its close, rest a SELL LIMIT at L = close[i] + x·ATR14[i], valid for the next W = 24 bars. A later qualifying break bar while flat REPLACES the order (new L, new window).
- Fill at max(open, L) on the first bar whose high ≥ L. Stop = fill + 2×ATR14[i] (checked from the fill bar; a fill bar whose high reaches the stop is a full −1R). From the next bar the live M27 Donchian trail applies. One position at a time. Net of spread + financing. R = net points ÷ (2×ATR14[i]).
- Gold only, SELL only, Dukascopy 1h, 2005-01-01 → 2026-08-31.
**Arms:** x = 0.5, **1.0 (PRIMARY)**, 1.5. Comparator: the live break entry (415 trades, +19.44R, t 0.43). No other x, W, stop, trail or filter.
**Power gate (outcome-blind `--count`):** primary n ≥ 100.
**Criteria — PASS needs 5/5:**
1. Primary mean R > 0 with t ≥ 2.0
2. Δ net R vs the break entry > 0, 95% CI (quarterly bootstrap) excludes 0
3. Primary net R > 0 in BOTH halves (2005-15, 2016-26) — the short leg's standing failure is 2016-26
4. Primary net R > 0 without its 3 best quarters
5. x0.5 and x1.5 both have net R > 0 and Δ > 0
**Reported regardless (exploratory):** fill rate per signal episode, and the break-entry R of the baseline trades whose rebound order never filled (the cost of missing the runaways).
**Decision rule:** PASS → propose at the 12-09 review (needs a resting-order entry path, i.e. full pre-flight). FAIL → the Gold short leg has no edge we can find on this history; no further entry variants; 12-09 decides keep-as-tail-bet vs re-close.

### RESULT 2026-11-20 — FAIL 0/5 (`scripts/replay_gold_short_rebound.py --outcomes`, `data/news_events/gold_short_rebound_outcomes.json`)
| Entry | n | net R | mean R | t | win % | 2005-15 | 2016-26 | Δ vs break entry (95% CI) | fill rate |
|---|---|---|---|---|---|---|---|---|---|
| Break (live) | 415 | +19.44 | +0.047 | 0.43 | 29.9 | +88.83 | −69.38 | — | — |
| Rebound 0.5×ATR | 396 | +6.06 | +0.015 | 0.15 | 29.5 | +77.68 | −71.62 | −13.39 (−43…+16) | 53.8% |
| **Rebound 1.0×ATR (primary)** | 386 | **−20.80** | −0.054 | −0.53 | 26.4 | +45.55 | −66.34 | **−40.24 (−86…+7)** | 33.6% |
| Rebound 1.5×ATR | 363 | −36.66 | −0.101 | −1.01 | 23.1 | +8.94 | −44.30 | −56.10 (−122…+5) | 25.1% |

Criteria: 1 ✗ (t −0.53) · 2 ✗ · 3 ✗ · 4 ✗ (−63.74 without top-3 quarters) · 5 ✗.
**Reading (HIGH for the verdict):** monotone — the deeper the bounce you wait for, the worse the short. H0 confirmed and it is adverse selection: the bounce fills pick out the breaks that are failing, and the declines that pay never offer the bounce. Exploratory split of the 415 break-entry trades by whether the primary rebound order from that signal bar filled (MEDIUM — matching is by signal date and orders re-arm): filled 126 trades = −70.0R at the break entry; never filled 289 trades = +89.4R (+0.31R/trade). The live losers' "bounced, then fell" pattern is real in hindsight but is not a tradeable entry.
**Decision per the rule:** no rebound entry; no further entry variants for Gold shorts on this history.

### Gold short leg — state of the evidence after three pre-registered tests on 2026-11-20
Trail M8–27: 0/5. Stop 2–4×ATR: 0/5. Rebound entry 0.5–1.5×ATR: 0/5. No arm in any test reaches t 0.5; every arm is negative over 2016-26. Untested and deliberately left so: other channel lengths, other timeframes, extra indicators — these are a parameter search, not hypotheses. **12-09 review question:** keep the Gold short leg as a tail bet on the DEMO account, or re-close it (the 10-08 position).

## 2026-11-20 — Long-term REGIME filter for Gold breakout SHORTS (PRE-REGISTERED before any filtered outcome was seen)

**Question (user, 11-20):** "I would expect slightly different long v short with regards to parameters/indicators which decide on whether to trade". Should Gold shorts trade only when Gold is in a long-term downtrend?
**What I have already seen (contamination, stated up front):** the unfiltered SELL leg by calendar year — positive 2005-06, 2008, 2010-15 (2013 +30.5R), negative every year 2016-2025, +10.3R in 2026 to August — and Gold's year-end closes. I have NOT seen any SMA-conditioned split. The hypothesis is post-hoc on the yearly table, so criteria 4 and 6 are there to stop "it just re-finds 2013" passing.
**Hypotheses:** H1 the short edge exists only in a long-term bear regime and a slow trend filter isolates it; H0 the filter just keeps 2013-15 and removes trades at random elsewhere (2018/2021/2022 spent long stretches below the long average and shorts still lost); H2 the filter lags, so it is late into the bear and still short through the recovery — worse than unfiltered.
**ONE rule, fixed here (`scripts/replay_gold_short_regime.py`):**
- Daily bars = 1h Dukascopy bars resampled by calendar date; dates with fewer than 12 hourly bars (Sunday stubs, holidays) dropped. SMA_L = mean of the last L daily closes.
- Regime flag for every 1h bar on date D = (close < SMA_L) on the last daily bar dated strictly before D. Undefined SMA (warm-up) = not in regime.
- A SELL break is taken only if the live rule fires (low ≤ prior 55-bar low, DAY HTF BEARISH, in hours) AND the regime flag is true. Everything else is the live engine: close entry, 2×ATR stop, M27 trail, one position at a time, net of spread + financing.
- Gold only, SELL only, 2005-01-01 → 2026-08-31.
**Arms:** L = 100, **200 (PRIMARY)**, 300. Comparator: unfiltered live rule (415 trades, +19.44R, t 0.43). No slope condition, no other L, no other indicator.
**Power gate (outcome-blind `--count`):** primary n ≥ 100 AND ≥ 30 primary trades dated 2016-01-01 or later.
**Criteria — PASS needs 6/6:**
1. Primary mean R > 0 with t ≥ 2.0
2. Δ net R vs unfiltered > 0, 95% CI (quarterly bootstrap) excludes 0
3. Primary net R > 0 in BOTH halves (2005-15, 2016-26)
4. Primary net R > 0 with its best calendar year removed AND with its 3 best quarters removed
5. L100 and L300 both have net R > 0 and Δ > 0
6. Rotation null: the regime flag series is rotated circularly by a random offset of at least one year (2,000 draws, seed 0) and applied to the 415 unfiltered trades by entry bar; the true flag's kept-minus-dropped mean R must beat 95% of rotations (one-sided p < 0.05). Same statistic for true and rotated flags.
**Reported regardless:** share of bars in regime, n and net R by year, dropped-trade net R.
**Decision rule:** PASS → propose at the 12-09 review as the condition for keeping the short leg (config/order-path change, full pre-flight). FAIL → the Gold short leg is closed as a research question; 12-09 decides tail-bet vs re-close on the live trades alone. No second filter either way.

### RESULT 2026-11-20 — FAIL 0/6 (`scripts/replay_gold_short_regime.py --outcomes`, `data/news_events/gold_short_regime_outcomes.json`)
Outcome-blind count first: L100 n=294, L200 n=221 (109 dated 2016+), L300 n=188; power gate PASS.
| Filter | n | net R | mean R | t | win % | 2005-15 | 2016-26 | Δ vs unfiltered (95% CI) |
|---|---|---|---|---|---|---|---|---|
| None (live) | 415 | +19.44 | +0.047 | 0.43 | 29.9 | +88.83 | −69.38 | — |
| close < SMA100 | 294 | +0.19 | +0.001 | 0.01 | 28.6 | +53.88 | −53.69 | −19.25 (−76…+31) |
| **close < SMA200 (primary)** | 221 | **+6.84** | +0.031 | 0.20 | 25.8 | +47.84 | −40.99 | **−12.60 (−73…+42)** |
| close < SMA300 | 188 | +10.27 | +0.055 | 0.31 | 27.7 | +47.70 | −37.42 | −9.17 (−70…+46) |

Criteria: 1 ✗ (t 0.20) · 2 ✗ · 3 ✗ · 4 ✗ (−21.69 without 2013; −36.55 without top-3 quarters) · 5 ✗ · 6 ✗ (rotation p 0.43; kept-minus-dropped +0.068R vs null 95th pct +0.457R).
Primary by year: 2008 +11.35 (n10), 2013 +28.54 (n26), 2014 +2.85, 2015 +8.79; then 2016 −7.72 (n15), 2018 −11.54 (n25), 2021 −6.90 (n24), 2022 −12.14 (n23) — the filter is IN regime for exactly the post-2016 years that lose.
**Reading (HIGH for the verdict):** H0. Below-the-long-average does not separate 2013 from 2018/2021/2022: the filter keeps both. It also throws away +41R of 2005-15 shorts taken above the average (2005-06, 2010-11). The kept trades are no better than a randomly shifted regime flag would keep (p 0.43). The whole short record is one bear market (2013, plus 2008) and no slow trend indicator identifies that kind of year in advance on this history.
**Self-critique:** one family of filter (price vs SMA) tested; a slope or a macro variable (real yields, DXY) is untested — but with a single paying episode in 21 years there is nothing to validate any such filter against, so a "pass" would be uninterpretable. That is the gap, and it is a data limit, not a missing parameter.
**Decision per the rule:** Gold short leg is CLOSED as a research question (four pre-registered tests, 0 criteria met in total). 12-09 decides tail-bet vs re-close on the live trades alone. No second filter.

---

# 2026-11-26 — Fixed take-profit on breakout (50 pts / 0.5× 40-day ATR)

**Question.** User: breakouts start well and give the profit back; would a fixed target (e.g. 50 points, or 50% of the 40-day ATR) do better? Gold first, other breakout markets too.

**Hypotheses.** H1: a target banks the typical run and beats the trail. H2: the profit is in the few trades that run far past any target, so a target loses. H3: a far target (≥5R) is neutral.

**Not covered before.** 08-13 and 10-10 tested lock / partial / tighten / chandelier. A plain full-exit target on the 21y set had not been run. NOT pre-registered; grid fixed before the run: 1R, 1.5R, 2R, 3R, 5R, 0.5× and 1.0× prior-day daily ATR40, 50 pts (Gold only).

**Method.** `scripts/replay_breakout_fixed_tp.py` — the 10-10 engine (21y Dukascopy 1h, N55, 2×ATR14 stop, M27 trail, DAY HTF gate, measured spread + financing, re-entries pay cost) plus a limit exit; stop checked before the target inside a bar. Baseline sums to the 10-10 figure (+235.5R BUY-only pooled).

**Evidence (net R, 2005→2026-09).**
- Gold BUY: baseline +200.2R (n 614, WR 36%, max +21.2R). TP 1R +79.6 · 1.5R +113.3 · 2R +114.8 · 3R +125.1 · 5R +212.6 · 0.5×D-ATR40 (≈1R) +30.8 · 1.0×D-ATR40 (≈2R) +115.2 · 50 pts +191.7 (median 6R over 21y; ≈1.7R at 2025-26 prices). Same order in both halves and since 2023. WR rises to 54–55% at ≈1R.
- Gold 2025-01→2026-09, BUY: baseline +59.0R; 50 pts +41.5R; 0.5×D-ATR40 +30.2R; 5R +60.6R.
- Gold BUY concentration: the 30 best trades (5%) sum to +248.7R; the other 584 sum to −48.5R. 14% of trades reach 5R.
- Gold SELL: baseline +19.4R; every target between −10 and +14R (no edge to shape).
- GBP/EUR/Crude BUY: baseline ≈0 (+1.6 / +11.2 / +22.5R); targets −64…+8R, signs flip between halves.
- GBP SELL baseline +56.2R, all targets lower. Crude SELL TP 2R +30.7 vs +13.3 — one cell of ~60, halves disagree with neighbours; not actionable.

**Confidence.** H2 HIGH for Gold BUY (every target below 5R costs 75–170R of 200R, both halves). H3 MEDIUM: 5R is +12R on Gold BUY, within noise, and not consistent on other markets. H1 ruled out.

**Self-critique.** Not pre-registered; 1h bars cannot order stop/target inside a bar (stop-first assumed, slightly against the target). Re-entry after a target is immediate when the next bar breaks again; a cooldown variant was not run.

**Next.** No change to the bot. Naked Donchian-27 trail stays. Open: none on this history.

---

# 2026-11-27 — Break-even stop on breakout (PRE-REGISTRATION, written before any outcome)

**Question.** User: a trade that reaches a profit and then reverses into a loss is the thing to remove. Does moving the stop to entry once the trade is at +X R improve the breakout? Longs and shorts may get different rules.

**Already known (disclosed).** Gold BUY baseline: of 344 trades reaching +1R, 35% end at a loss (sum −97R); of 222 reaching +2R, 13% (−25R). Fixed targets lost (11-26). Lock at half/full trigger lost (08-13). Break-even on S&P pullback failed (11-13). Gold SELL has no edge since 2016 (11-20). Fixed targets on shorts were already seen on 11-26 (Gold SELL every target −10…+14R vs +19R), so a short target cannot be pre-registered; it is reported as description only. My prior: small effect, more likely negative.

**Hypotheses.** H1: the stop at entry removes the round-trip losers and keeps the runners → gain. H2: the big runners dip back through entry before running, so the stop cuts them and the re-entry is worse → loss. H0: ≈0.

**Engine (fixed).** `replay_breakout_atr_exit` engine and data unchanged (21y Dukascopy 1h, N55, 2×ATR14 stop, M27 trail, DAY HTF gate, hours, measured spread + financing, one position, re-entries pay cost), entries from 2005-01-01.

**Rule (fixed).** MFE measured on CLOSED bars. From the bar after MFE ≥ X × initial stop distance, the stop is the better of its current level and the entry price. Fill at the stop, or the bar open if it gaps through. Arms: **BE1 (X=1, PRIMARY)**, BE2 (X=2). No other X, no offset, no buffer.

**Populations.** PRIMARY: Gold BUY. Also reported: Gold SELL, and GBP/EUR/Crude each direction.

**Statistic.** Net R per calendar quarter of entry; Δ = arm − baseline; bootstrap of quarterly differences (10,000, seed 0), 95% CI.

**PASS (BE1, Gold BUY) requires ALL:** (1) Δ > 0 and CI excludes 0; (2) Δ > 0 in both halves (2005–15, 2016–26); (3) Δ > 0 after deleting the 3 quarters with the largest Δ. A secondary risk reading is reported regardless: max drawdown in R and worst calendar year, arm vs baseline. FAIL ⇒ no break-even stop; no variant is run to rescue it. PASS ⇒ log-only shadow first; an order-path change needs its own pre-flight.

**Shorts.** Same criteria applied to Gold SELL BE1 as a separate, secondary test. A long-run/short-target split is only on the table if Gold SELL shows a positive arm in BOTH halves; the 11-26 target table already says it does not.

## RESULTS (run 2026-11-27) → **FAIL on Gold BUY (0 of 3) and on Gold SELL (2 of 3). No break-even stop.** Confidence MEDIUM-HIGH.

`scripts/replay_breakout_breakeven.py`. Baseline reproduces the 10-10 engine per market and direction.

| population | arm | n | net R | Δ vs base | 95% CI | halves | ex-top-3 q | BE exits | max DD |
|---|---|---|---|---|---|---|---|---|---|
| **Gold BUY** | base | 614 | +200.2 | | | | | | 40.3R |
| | **BE1 (PRIMARY)** | 676 | +179.3 | **−20.9** | −56…+13 | −7.2 / −13.7 | −31.1 | 184 | 30.9R |
| | BE2 | 624 | +196.8 | −3.4 | −23…+13 | −5.3 / +1.9 | −8.4 | 42 | 36.3R |
| Gold SELL | base | 415 | +19.4 | | | | | | 84.3R |
| | BE1 | 461 | +29.5 | +10.0 | −14…+33 | +3.3 / +6.7 | +2.0 | 145 | 78.8R |
| | BE2 | 419 | +26.4 | +6.9 | −6…+19 | +2.3 / +4.6 | +0.5 | 38 | 79.4R |

Other markets: BE1 Δ −16.0…+11.3R, BE2 Δ −1.8…+5.2R; every CI includes 0; no population passes.

- Gold BUY BE1: criteria (1) ✗ (2) ✗ (3) ✗. The stop at entry fired 184 times; baseline losers after +1R summed to −97R, yet net R fell 21R, so the trades it scratched included runners worth more than the losses it removed. Win rate falls 36% → 28% (a scratch at entry is a small loss after spread). Max drawdown improves 40.3 → 30.9R; worst year slightly worse (−17.1 vs −15.8R).
- Gold BUY BE2: ≈0 (−3.4R). Harmless, useless.
- Gold SELL BE1: positive in both halves and ex-top-3, CI includes 0. Even with it, Gold SELL 2016–26 is ≈ −63R (baseline −69.4R). It trims a losing arm; it does not make one.
- Long-run / short-target split: not supported. Short targets (11-26) and short break-even both leave Gold SELL negative since 2016 (targets −37…−80R, BE1 ≈ −63R).

**Self-critique.** Hourly bars: the stop moves one bar after +X R is touched, as the bot would. CIs are wide; "BE1 hurts Gold BUY" is not individually significant, "BE1 does not help" is. Not tested: a stop at entry plus a buffer below it (excluded by the pre-registration).

**Conclusion.** H2/H0. Runners do dip back through entry. Naked trail stays on longs; nothing found that makes shorts pay. Next action: none in the bot.

---

# 2026-11-27 — Forward scoring of breakout exits (set-up + decision rule)

**Why.** User: 21 years of history does not dictate next week. Agreed remedy: score the alternatives on the bot's own entries from here on.

**Tool.** `scripts/score_breakout_exits.py`, run inside the container, read-only (`docker exec -i ig-trading-bot python3 - < scripts/score_breakout_exits.py`). Every breakout entry in `trades` (live) and `benched_outcomes` (`breakout-shadow`, `-bf`) is replayed on the IG candle archive (5m bars where archived, hourly Donchian trail) under 7 exits: trail (now), target 1R (≈0.5× 40-day ATR), target 2R, target 50 pts (Gold), break-even at 1R / 2R, tighten M→8 at 1R. Entry price and initial stop are the journal's. Paired per entry, gross R (spread is identical per arm; financing ignored). No bot change.

**Limits (stated now).** (1) Entries are those of the current trail; an arm that exits early would in reality re-enter sooner and pay cost again — not modelled, which flatters the early-exit arms. (2) Shadow rows are mostly markets with no measured edge. (3) Fidelity at set-up: replayed trail vs recorded result — live n=56 −3.1R vs −6.5R (corr 0.92, median |diff| 0.00R); shadow n=285 −21.5R vs −7.1R (corr 0.96; the shadow resolver fills at the stop on hourly bars and caps at 240 bars).

**Background seen at set-up (2026-06 → 11-26, NOT for decisions; the rule below was written after seeing it, which is why it is excluded).** Pooled 341 entries: trail −24.5R; target 2R +15.6R (Δ +40.2, CI +1…+78); target 1R Δ +27.8 (CI includes 0); break-even 1R Δ +17.2; tighten Δ +23.1. The gain is in non-Gold markets, mostly shadow SELL (target 2R Δ +37.4, n 184). Live trades only (n 56): every alternative ≤ +0.2R vs trail. Gold BUY (n 8): trail +6.8R, every alternative lower or equal. Gold SELL (n 22): all within ±6R. Reading: over these five months the no-edge markets chopped and a target lost less there; on the arm with an edge the trail led. Five months cannot contain the tail (the 08-13 archive result flipped sign on the long window). LOW confidence either way.

**Decision rule (fixed now, forward sample = entries from 2026-11-27).**
- Read at each review; no verdict before **≥100 forward entries pooled and ≥20 on Gold**.
- An exit earns a LIVE DEMO TRIAL on a market group only if, on the forward sample: Δ vs trail > 0 with the 95% bootstrap range excluding 0 for that group, AND Δ ≥ 0 on Gold BUY, AND the arm's own total R is > 0 after charging the measured cost per trade (≈0.10–0.15R).
- Groups: Gold BUY, Gold SELL, other markets BUY, other markets SELL (long and short may differ, per the user).
- Otherwise the trail stays. Any order-path change needs its own pre-flight.

### Follow-up 2026-11-27: "from May this year" (user request; descriptive, tiny samples)
Two sources. (a) IG's own candles and the bot's entries: the archive starts 2026-06-08/12 and breakout entries start 06-22, so "from May" on IG data IS the background table above (341 entries). (b) Dukascopy replay with costs and re-entries, entries 2026-05-01 → data end (Gold 09-01, others 09-22), net R:

| group | trail | target 1R | target 2R | 0.5×D-ATR40 | break-even 1R | break-even 2R |
|---|---|---|---|---|---|---|
| Gold BUY | +4.8 (n 3) | +1.8 (n 12) | +4.2 (n 6) | +2.2 | +4.8 | +4.8 |
| Gold SELL | −3.4 (n 15) | +5.1 (n 30) | −2.7 (n 22) | +2.6 | −1.6 | −3.6 |
| Others BUY | −11.8 (n 32) | −15.8 (n 64) | −15.3 (n 47) | −11.6 | −12.3 | −10.8 |
| Others SELL | −0.4 (n 32) | +3.8 (n 60) | −3.2 (n 45) | −0.7 | +3.1 | −0.3 |

Gold 50 pts: BUY +2.4R, SELL +2.1R. Reading: with costs and re-entries charged, the shadow-table advantage of targets mostly disappears. The one consistent cell across both sources is Gold SELL with a tight target (≈1R / 50 pts): +5…+9R better than the trail since May, on 15–30 trades. Four months, single-digit R: LOW confidence, and it is the cell the forward rule is already set up to judge.

---

# 2026-11-27 — Gold breakout shorts: 50-point take-profit LIVE on demo (user decision)

Change: `BreakoutConfig.sell_limit_points=50.0` on Gold only; both entry routes read it through `breakout.limit_distance_for`. Longs, other markets, sizing, stop and trail unchanged. Tests: `tests/test_breakout_sell_target.py` (11), incl. that the trail amendment re-sends the limit.

Basis, stated honestly: the 21y replay does not support it (Gold SELL has no edge under any exit since 2016). The trial rests on 2026-05→11 (≈1R target +5…+9R vs trail on 15–30 Gold shorts) and on shadow #554 (peak +98 pts, closed −43 pts). Trades after this commit are a new era for Gold shorts in the journal. Judged by the forward-scoring rule above.

**TODO next session (user, 2026-11-27):** look at the equivalent for the other breakout markets. Start from `scripts/score_breakout_exits.py` output per market; a points target does not transfer (FX/Crude/indices have different scales), so express it in R or ATR; other-market LONGS lose under every exit since May, so the candidates are other-market SHORTS (target 1R / break-even 1R were ahead since May, small samples).

---

# 2026-12-01 — Intraday 9 EMA / 20 SMA "zone" pullback on S&P and NASDAQ (video idea, user request)

**Question.** A video trader buys pullbacks into the area between a rising 9 EMA and 20 SMA (1–2 min charts 09:30–10:00 ET, 2–5 min 10:00–12:00 ET; 200 SMA on 1h/D/W as levels). Does a zone entry have any forward edge on the two US indices the bot trades?

**Sub-questions.** (1) Does price move further in the trend direction after a zone touch than after any other bar in the same window? (2) Does a simple trade built on it make money after IG spread? (3) Is cost/R inside the ≤0.10R gate? (4) Is the answer the same in both halves and both markets?

**Competing hypotheses.** H1 the zone entry carries edge beyond being in an uptrend. H2 any forward drift is just the trend state/market drift (zone adds nothing). H3 no drift at all at this horizon (as with the 5m momentum signal, n=1,078), and spread makes it negative.

**PRE-REGISTRATION (written before any data is pulled).**
- Data: Yahoo, last 60 days, continuous futures ES=F and NQ=F (IG's 24h index price follows these). Primary frame 5m. Times in America/New_York.
- Indicators on closed bars: EMA9, SMA20, ATR14.
- Long setup at bar t: EMA9 > SMA20; SMA20[t] > SMA20[t-3]; EMA9[t] > EMA9[t-1]; low[t] ≤ EMA9[t] (touched the zone); close[t] ≥ SMA20[t] (held the 20); low[t-1] > EMA9[t-1] (first touch of this pullback). Short = mirror image.
- Entry: open of bar t+1, only if that bar starts inside the window. PRIMARY window 10:00–12:00 ET (15:00–17:00 UK).
- Trade: stop = min(low[t], SMA20[t]) − 0.5×ATR14; target 2R; stop assumed first if both hit in one bar; flat at 15:55 ET; one position per market at a time. Cost = one full measured trading-hours spread per round trip (S&P 0.61 pt, NASDAQ 2.28 pt); no slippage charged (flatters the idea).
- Edge metric independent of the exit: forward move over 60 min from entry, in ATR14 units, signed by direction; control = every bar in the same window (long-signed), and a second control = bars in the same trend state that are not signals.
- PRIMARY arm: LONGS, 5m, 10:00–12:00, S&P + NASDAQ pooled. Significance by resampling whole days (the two markets move together, so days are the unit).
- **Pass needs ALL of:** (a) pooled net mean R > 0 with the 95% day-bootstrap range excluding 0; (b) 60-min forward move of zone entries above the all-bars control, day-bootstrap range of the difference excluding 0; (c) net R positive in both 30-day halves and in both markets; (d) median cost ≤ 0.10R.
- A pass earns forward shadow logging only, never a live change (60 days cannot contain a regime). A fail closes it; no variants.
- Secondary, descriptive only, cannot rescue a fail: shorts; 2m bars in 10:00–12:00; 2m bars in 09:30–10:00.
- Known limits: 60 days = one regime; futures ≠ IG fills; ATR at 10:00 includes quiet pre-open bars.

**RESULT (run 2026-12-01, `scripts/sma_zone_intraday_test.py`, bars cached in `data/yahoo_intraday/`). FAIL — closed.**
Yahoo gave 50 sessions of 5m (09-22 → 12-01) and only 27 sessions of 2m (10-22 → 12-01).

Primary arm (LONG, 5m, 10:00–12:00 ET, pooled): n=56 trades on 34 days, win 38%, gross +0.106R, net +0.072R (+4.0R total), day-bootstrap range −0.33 … +0.51.
- (a) net R range excludes 0: **FAIL**.
- (b) 60-min forward move: zone entries −0.149 ATR (n=84) vs all bars +0.010 (n=2,400) vs same trend not in zone −0.091 (n=711); difference −0.159, range −0.75 … +0.41: **FAIL** (wrong sign, not significant).
- (c) both halves positive (+0.046R / +0.097R) but NASDAQ −0.025R (S&P +0.183R, n=26): **FAIL**.
- (d) median cost 0.031R (stop ≈14 S&P pts / ≈97 NASDAQ pts): **PASS**. My prior estimate of ≥0.1R was wrong: the stop behind the 20 SMA is ~1.5× the 5m ATR, not ~1× a 1m ATR.

Secondary (descriptive): 5m shorts −0.123R (n=65). 2m 10:00–12:00 longs +0.010R (n=69), shorts −0.115R (n=65). 2m 09:30–10:00 longs +0.153R (n=24, all of it S&P first half), shorts −0.467R (n=26). The ATR-unit forward figures in the 09:30 window are unusable (ATR there is built from quiet pre-open bars).

**Confidence.** That 60 days show no detectable edge: HIGH. That the idea has no edge at all: MEDIUM-LOW (50 sessions, one regime, ranges ±0.4R wide; an edge of +0.1R could hide in this). Supported hypothesis: H2/H3 — the zone touch adds nothing over being in the window; the small positive long P&L is S&P drift on 26 trades. Longs positive / shorts negative in every arm = the market rose over the sample.
**Open.** Stock-selection part of the video (not testable on indices); the 200 SMA level part (not tested). **Next.** None; no variants per the pre-registration.

---

# 2026-12-09 — v4 review (scheduled 3-month review under GO_LIVE_CRITERIA §6)

**Question.** Three months after the v3 review (09-09): does any live arm pass or breach the pre-committed gates, is any shadow arm promotable, and do the forward exit scores or the Gold-short trial support a change?

**Sub-questions.** (1) Live record per arm, bucketed by config era. (2) Gates G1–G4 per live pair. (3) Gold shorts since the 11-18 re-open and the 11-27 target. (4) Shadow book per market and direction. (5) Forward exit scoring against its fixed rule. (6) Risk budget.

**Hypotheses.** H1: the post-09-09 loss is the retired arms, and the current live set is roughly flat. H2: the current live set is itself losing. H3: a shadow arm has become promotable.

**Evidence (VPS journal, read-only; R = pnl / (size × stop)).**
- Since 09-09: 37 live trades, −7.05R, −£230.51. By slice: 09-09→10-08 23 trades −£129; 10-08→10-25 6 trades −£85; 10-25→11-02 4 trades +£33; 11-02→11-18 1 trade −£93 (S&P pullback); 11-18→now 3 trades +£43 (Gold shorts).
- Arms now off produced most of it: GBP/USD SELL 7 trades −6.40R −£144; Gold SELL before BUY-only 8 trades −5.47R −£191; Crude SELL −£39.
- Gold breakout live, all time: n=19, −1.66R, +£0.42. BUY n=7 +3.48R (none since 09-09; HTF has not been BULLISH). SELL n=12 −5.13R; since the 11-18 re-open n=3 +0.62R (+£42.83); since the 11-27 50-pt target n=1 −1.00R. #379 opened with limit=50 on IG and stopped out before any trail amendment, so "limit survives the first amendment" is still unverified.
- Gold daily-trend: 0 trades since launch (close 3,759 vs 55-day high 4,376). Pullback: n=4, −0.35R, −£50.32 (S&P 3, NASDAQ 1); both now flat below the SMA200.
- Gates: no live pair reaches G3 (n≥30). Gold breakout fails G4 on total R (−1.66R) at n=19; Gold SELL also carries the 21y backtest veto (−0.31R, 2016–26). No pair is confirmed, none newly breached beyond what was known.
- Shadow since 09-09 (breakout-shadow, DAY HTF on indices): pooled BUY n=46 +6.66R (t 0.49), SELL n=126 +4.90R (t 0.26). No pair has n≥30. Largest positives: DXY BUY +12.73R n=10 (closed on cost 10-08), Gold SELL +10.38R n=10, GBP/USD SELL +7.21R n=8 (fails G1). Momentum shadow: BUY n=47 −15.20R (t −2.64), SELL n=111 −10.46R; NASDAQ SELL −12.66R n=24 (t −5.31).
- Gold SELL, live and shadow disagree over the same period (live since 09-09 n=11 −4.85R; shadow n=10 +10.38R): the sign depends on which weeks each was switched on. Noise, not a finding.
- Forward exit scoring (entries from 11-27): 13 entries (Gold 1). Rule needs ≥100 pooled and ≥20 Gold. No verdict. Background table unchanged in character: target 2R ahead on other-market shorts (+40.9R, n=193, range +10.9…+70.6), nothing better than the trail on Gold BUY or on live trades.
- Risk budget: cumulative since 08-19 −£225.66 (lowest −£304.49); since 09-09 −£230.51. The £500 stop has not been reached. Peak-to-trough since 08-19 was −£461.96.

**Confidence.** H1 HIGH for the attribution (the loss sits in arms already switched off). That the current live set has an edge: LOW either way; 8 trades since 10-25, 3 since 11-18. H3 rejected: no shadow pair has 30 trades, and the two largest positives fail on cost.

**Self-critique.** Slicing 37 trades into six eras produces single-digit cells; none supports a decision. The Gold-short trial is being read at n=3. The shadow R uses the shadow resolver's fills, which the 11-27 fidelity note showed differ from a 5m replay.

**Conclusion.** No gate is met and no gate is newly breached. Nothing qualifies for promotion. By the criteria as written, Gold SELL does not qualify (G4 veto) and runs as a user-chosen demo trial. Recommendation: change nothing; keep collecting. Next review at Gold breakout n≥30 or 2027-03-09, whichever is first; the forward exit rule is read again then.

**Decided (user, 2026-12-09).** Gold shorts stay on as the demo trial; no change to anything.

**Open.** TODO from 11-27 (R-based target for other-market shorts) stays parked: forward n=9.

---

# 2026-12-14 — VWAP and previous-day High/Low/Close as intraday levels on S&P and NASDAQ (user request)

**Question.** Do the session VWAP and the previous day's high, low and close (PDH/PDL/PDC) act as levels on the two US indices: does price reverse at them, or run once through them, by more than it does at an arbitrary price the same distance away?

**Sub-questions.** (1) After a first touch of each level, is the forward move (signed as a fade) different from zero? (2) Is it different from touches of placebo levels? (3) Does a simple fade or break trade make money after IG spread, inside the ≤0.10R cost gate? (4) Same sign in both halves and both markets? (5) VWAP needs volume, which IG does not publish: does a no-volume average track the real VWAP closely enough to be usable?

**Competing hypotheses.** H1 reversal: price turns at the level (fade-signed forward move > 0, above placebo). H2 continuation: a touch leads to a run through (fade-signed < 0, below placebo). H3 null: the levels are no different from any other price at the same distance; whatever forward move exists is drift or intraday mean-reversion that placebo levels show too.

**PRE-REGISTRATION (written before any price data is pulled; only archive row counts and date span were looked at).**
- Data A (primary for PDH/PDL/PDC): IG-native 5m candles from the VPS archive, `IX.D.SPTRD.DAILY.IP` and `IX.D.NASDAQ.CASH.IP`, 2026-06-12 → 2026-12-14 (~37k bars each). Timestamps are container time (Europe/London), converted to America/New_York. No volume.
- Data B (primary for VWAP): Yahoo ES=F and NQ=F 5m with volume, last 60 days (all that is free).
- Data C (secondary, long sample): Yahoo SPY and QQQ 1h, 730 days.
- Session = 09:30–16:00 ET. A session is used only if it and the previous session each have ≥70 of 78 bars. PDH/PDL/PDC = previous session's high, low, last close.
- Unit U = mean of the previous 14 sessions' high−low range (past sessions only). All moves are in U.
- PD-level touch: side = sign(09:30 open − level); the touch bar is the first bar of the session whose high–low range contains the level; touch bars from 09:30 to 14:55 only; one touch per level per session; entry = next bar's open.
- VWAP: anchored 09:30, Σ(typical price × volume)/Σ volume over closed bars; the level for bar t is the value through bar t−1. Touch: the previous 6 closes (30 min) all on one side of their own VWAP values, and bar t's range reaches the level; touch bars 10:00–14:55; several per session allowed; entry = next bar's open.
- Edge metric: forward move from entry over 60 minutes (12 bars), fade-signed (+ = price moved back to the side it came from), in U. 30-minute and to-the-close horizons are reported, descriptive only.
- Placebo for PD levels: 500 permutations in which each session's level offset (level − open)/U is swapped for another session's offset of the same level type and market; same touch rule. p = share of permutations whose mean is at least as far from the placebo mean as the real one (two-sided).
- Placebo for VWAP: the same touch rule on VWAP shifted by ±0.15U, ±0.30U, ±0.45U (six placebo lines); the real line is compared with the pooled placebo by resampling whole days.
- Trades (per level, both directions, so 8 arms): entry as above; FADE = against the approach, BREAK = with it; stop 0.25U from entry; target 0.50U (2R); stop assumed first if both fall in one bar; flat at 15:55; cost = one full spread per round trip (S&P 0.61 pt, NASDAQ 2.28 pt), no slippage. Significance by resampling whole days, both markets pooled (they move together).
- **An arm passes only with ALL of:** (a) pooled net mean R > 0 with the day-bootstrap range excluding 0 at the 8-arm Bonferroni level (99.375%); (b) the 60-min fade-signed move differs from placebo in the arm's direction, p < 0.00625; (c) net R positive in both halves of the sample and in both markets; (d) median cost ≤ 0.10R.
- A pass earns forward shadow logging only, never a live change. A fail closes that level; no variants (no other stops, targets, windows, touch rules or bands).
- Secondary, descriptive, cannot rescue a fail: PD levels on Data B (replication on futures); VWAP proxy (equal-weight average of typical price) on Data A, with its tracking error against real VWAP measured on Data B; Data C hourly — first hourly bar touching a PD level, move from that bar's close to the session close, fade-signed, against the same permutation placebo.
- Known limits before seeing anything: Data A is six months and one regime; Data B is ~55 sessions; 8 arms; the fixed 0.25U stop is arbitrary; first-touch at 5m resolution cannot see the reaction inside the touch bar; futures volume stands in for the cash index.

**RESULT (run 2026-12-14, `scripts/vwap_pd_levels_test.py`, data in `data/pd_vwap/`). FAIL on all 8 arms — closed.**
Samples after the completeness and 14-session warm-up rules: Data A 107 S&P / 109 NASDAQ sessions (2026-07-07 → 12-11); Data B only 31 sessions each (10-23 → 12-11); Data C 702 sessions each (2024-02 → 2026-12). Clock check passed (mean S&P 5m range 6.4 pts at 09:25 ET, 15.9 at 09:30).

Primary, PD levels on IG 5m (60-min fade-signed move in U; trades net of spread):
| Level | Touches | 60m real vs placebo | p | FADE net R | BREAK net R |
|---|---|---|---|---|---|
| PDH | 83 | −0.020 vs +0.020 | 0.30 | −0.073 (−0.50…+0.40) | −0.109 (−0.52…+0.34) |
| PDL | 78 | −0.079 vs −0.023 | 0.14 | −0.318 (−0.67…+0.09) | +0.072 (−0.36…+0.52) |
| PDC | 94 | +0.052 vs +0.001 | 0.13 | +0.113 (−0.29…+0.54) | −0.105 (−0.47…+0.29) |

Primary, VWAP on futures with volume: 181 touches on 28 days; 60m fade-signed −0.033 vs shifted-line placebo −0.001 (diff −0.032, range −0.094…+0.025, p 0.29). FADE −0.227R (−0.48…+0.07), BREAK +0.112R (−0.19…+0.54; S&P −0.137, NASDAQ +0.318).

Criteria: (a) FAIL in all 8 arms (every range includes 0). (b) FAIL in all (smallest p 0.13 against a 0.00625 bar). (c) passed only by PDL-break and PDC-fade. (d) PASS everywhere, cost 0.02–0.03R (0.25U stop ≈ 16 S&P pts / 109 NASDAQ pts).

Secondary (descriptive):
- PD levels on futures, 31 sessions (overlaps Data A in time, not independent): same signs for PDC fade (+0.263R, n=28) and PDL break (+0.462R, n=28), ranges ±0.8R.
- Hourly SPY/QQQ, 702 sessions, touch → session close against placebo: PDH +0.011 vs −0.004 (p 0.55); PDL −0.037 vs −0.029 (p 0.69); PDC −0.016 vs −0.016 (p 1.00). The largest sample shows nothing at any of the three levels, including the two with a positive 5m arm.
- VWAP proxy without volume: sits 0.03–0.05U from real VWAP on average (2–3 S&P pts), but only 95 of 181 real touches fall on the same bar. On the IG archive (706 touches, 101 days): 60m +0.004 vs placebo +0.015 (p 0.56); FADE −0.086R, BREAK +0.017R (−0.15…+0.20).

**Confidence.** No detectable reaction at PDH/PDL/PDC beyond a placebo price the same distance from the open: MEDIUM-HIGH (three data sets, the 702-session one is flat). No detectable reaction at VWAP: MEDIUM (true-volume sample is 28 days; the 101-day proxy agrees but is not the same line). Fading VWAP touches loses: MEDIUM (negative in both samples, both markets, both halves, but neither range excludes 0 at the Bonferroni level). That none of these has any edge at all: LOW-MEDIUM; ±0.4R ranges on the 5m arms could hide +0.1R.

**Self-critique.** The hourly check measures touch → close, not the 60 minutes after the touch, so it does not directly contradict the 5m PDC number. The 0.25U stop and 2R target were one arbitrary choice. Overlapping VWAP trades were allowed (several touches per session), which inflates n; the day-bootstrap accounts for it. PDL-fade at −0.318R and PDL-break at +0.072R say the same thing as the −0.079U forward move: in this six-month sample price that reached yesterday's low tended to keep going, which a falling stretch of market would also produce.

**Conclusion.** H3 (null) is the best supported. Ruled out at this sample size: a reversal at PDH, PDL or VWAP (signs are wrong or zero), and a continuation edge big enough to see. Not ruled out: a small PDC ("gap fill") fade, positive in both markets and halves but p 0.13 and absent on 702 hourly sessions. **Open.** VWAP with real volume has only 28 days; standard-deviation bands, overnight high/low and weekly levels were not tested and are not variants to try now. **Next.** None. No shadow logging earned. If IG candles keep accumulating, the same script can be re-run unchanged at the 2027-03 review (≈170 sessions) as a pure re-test, not a new search.

## 2026-12-14 (later) — Variant search on the same levels: stops, targets, bands, windows (user request)

The user asked to try other stops, bands and windows, overriding the "no variants" clause above. This is therefore an **exploratory search**, not a confirmation; the rule below was written before running it.
- Data: Data A only (IG 5m archive; the only 5m sample large enough to split). VWAP = the no-volume average, since IG has no volume; any VWAP survivor is then also checked on Data B with real volume.
- Grid (432 variants): level family {PDH, PDL, PDC, VWAP, VWAP ±1σ band, VWAP ±2σ band} × direction {fade, break} × stop {0.15U, 0.25U, 0.40U} × exit {target 1R, target 2R, hold to 15:55} × touch window {09:30–10:30, 10:30–13:30, 13:30–14:55, all day}. Bands: σ = running standard deviation of typical price about the session average; touch from the inside only (previous 6 closes inside the band); fade = back toward the average. Everything else (U, first-touch rule, entry at next open, spread cost) as in the pre-registration.
- Split by date: first 60% of sessions = search, last 40% = holdout. The base configuration's full-sample result has already been seen, so the holdout is not pristine for those 8 cells.
- Selection: the 5 variants with the highest search-set t (net R per trade), needing search n ≥ 25 and net R > 0.
- **A selected variant survives only if** on the holdout: net R > 0, the one-sided 95% day-bootstrap lower bound is > 0, and net R is positive in both markets.
- Global checks, reported whatever the outcome: share of variants positive in each set; rank correlation of search vs holdout net R across variants with n ≥ 25 in both (if performance does not carry over, the grid is noise); family × direction averages.
- A survivor earns forward shadow logging only. No second grid.

**RESULT (run 2026-12-14, `scripts/vwap_pd_levels_variants.py`; grid saved to `data/pd_vwap/variants_grid.csv`). 0 survivors — closed.**
Search set 2026-07-07 → 10-07, holdout 10-08 → 12-11 (109 session dates). 432 variants, 324 with n ≥ 25 in both sets.
- Carry-over: rank correlation of search vs holdout net R across variants **−0.04**. Positive in search 31%, in holdout 49%, in both 14% (15% expected if the two were unrelated). How a variant did in the first three months says nothing about the next two.
- Top 5 by search t, all VWAP: break, 10:30–13:30, stop 0.40U, target 2R: search +0.187R (n=294, t 3.50) → holdout −0.027R (n=154). Same cell with hold / 1R / 0.25U stop: holdout −0.005R, −0.060R, −0.139R. Fade, 13:30–14:55, 0.40U stop, hold: search +0.200R (n=97) → holdout +0.106R (n=77), lower bound −0.013, S&P −0.002: fails on two counts, narrowly.
- The mirror image: the best holdout cells (VWAP ±2σ break, +0.16…+0.53R, t ≈ 3) were negative in the search set (down to t −5.06 for one of them). A t of 3 in either half is what the best of 432 overlapping cells looks like.
- Family × direction averaged over the 9 stop/exit cells (search / holdout): PDC fade +0.053 / +0.207; PDL fade −0.409 / −0.181; PDH fade −0.070 / −0.129; VWAP fade −0.153 / +0.024; VWAP break +0.056 / −0.082; ±1σ fade 0.000 / −0.016; ±2σ fade −0.003 / −0.189; ±2σ break −0.154 / +0.157. Only three keep a sign: PDC fade (positive), PDL fade and PDH fade (negative).

**Confidence.** That no stop/target/band/window setting here has an edge that carries forward: MEDIUM-HIGH for VWAP and bands (hundreds of trades per cell, sign flips between halves); MEDIUM for PD levels (30–60 trades per cell). **Self-critique.** The holdout is 43 sessions and a falling-then-recovering stretch; a real +0.1R edge could fail it. PDC fade is the one family positive in both halves across exits, but it was not among the selected five, was already visible before the split, and the 702-session hourly check shows nothing. VWAP here is the no-volume average.
**Conclusion.** The variants are noise around zero. Closed; no second grid. PDC fade remains the only thing worth a look when the unchanged script is re-run on the larger archive at the 2027-03 review.
