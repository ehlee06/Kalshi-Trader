# Handoff / audit guide: Kalshi KXTRUMPMENTION NO-side research

Purpose: find out whether a model can identify when NO is underpriced on Kalshi Trump word-mention markets, after fees. **Research only. No orders were placed and none are supported.**

## Bottom line (as of 2026-12-07)
No reliable fee-adjusted edge is demonstrated. Point estimates are slightly positive, but every 95% interval includes zero.

Fresh test block (events 50-75% by time; never scored by any model before the single final scoring):

| Horizon before close | Model trades / events | Return on capital | 95% CI (event bootstrap) | Naive "buy NO on every unsettled market" |
|---|---|---|---|---|
| 60 min  | 138 / 17 | +9.7%  | -4.7% to +22.5% | +4.1% |
| 180 min | 116 / 19 | +3.6%  | -9.8% to +16.8% | -1.8% |
| 360 min | 46 / 12  | +11.8% | -8.6% to +35.3% | +4.6% |

Last 25% of events (already looked at in earlier steps, so NOT independent): model +3.5% / +8.8% / +22.3% at 60/180/360 min; naive +9.8% / +6.1% / +1.1%.
Walk-forward validation inside the tuning block was only +1.5% / +1.4% / +10.1% (CIs include zero).

Earlier fixed-config run (no tuning, last 25% of events): model Brier was not distinguishable from the market midpoint at 60 and 180 min and significantly worse at 360 min.

## Data
- Source: Kalshi public historical market + candlestick endpoints (read-only), series KXTRUMPMENTION, via `src/market_xgb/collect_public.py`.
- `data/obs_{60,180,360}min.csv`: one snapshot per market, taken at the last 1-minute candle at least N minutes before the earlier of close or recorded occurrence. 90-98 events, ~2,400-2,750 rows each.
- `data/public_observations.csv`: the original 10-minute-horizon set (32 events). Markets are already ~0/1 by then, so "accuracy" there is trivially ~99.9%. Accuracy is the wrong metric; use Brier/log loss and fee-adjusted return.

## Method
1. Features (`features.py`): bid/ask, volume, open interest, short-term quote changes, same-event peer prices, per-term prior hit rate rolled forward one event at a time (point-in-time safe).
2. Model: XGBoost classifier for P(YES), event-weighted so each event has equal total weight.
3. Trade rule (`tune_no.py`): buy 1 NO at (1 - yes_bid) + fee when blended P(NO) minus price minus fee >= min_edge, only when quotes are unsettled (yes_bid >= 0.05 and yes_ask <= 0.95).
4. Fee assumption: ceil(0.07 * p * (1-p) to the cent) per contract. UNVERIFIED for this series.
5. Tuning (`tune_no.py`): events sorted by time. First 50% = tuning block with 3 rolling-origin folds. 384 configs (XGB params x blend weight x min edge) per horizon; selection score = lower bound of the validation-return bootstrap (conservative). Next 25% = fresh test, scored once. Last 25% = seen before, reported separately.
6. Uncertainty: bootstrap over EVENTS (markets within an event are correlated), 2,000 resamples.

## Known weaknesses - please attack these
- Fills assumed at bid-implied NO price; candles have no depth/queue position. Real fills are likely worse, especially at wide spreads.
- Fee formula unverified; a 1-2 cent error is large relative to a 3-10% return.
- Small independent sample: 12-20 events in the fresh test per horizon.
- Three horizons x 384 configs were examined; the fresh test is untouched by tuning, but reporting three horizons is itself a multiple-comparison risk. Positive point estimates in all three are weak evidence, since the three share events.
- The naive baseline is also near zero, i.e. much of any NO "edge" may be a general YES-overpricing tilt, not model skill.
- Possible leakage to audit: `outcome_yes` label timing vs snapshot time; term priors; `event_start_time` used for ordering; markets that resolve early.
- Survivorship: only resolved markets with enough candles are included (some per-market requests failed after retries).

## Suggested checks for the reviewing model
1. Re-derive the NO P&L by hand for 10 random trades in `data/obs_180min_holdout_predictions.csv`.
2. Confirm no feature uses information after `decision_time`.
3. Re-run `tune_no.py` with a different seed / fold cut points; does the selected config and sign of the result persist?
4. Replace the fee formula with the current official schedule and re-evaluate.
5. Propose an honest forward test: freeze the rule now, log snapshots for future events, evaluate on those only.

## Reproduce
```
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
./run_multihorizon.sh            # collect + fixed-config eval
python -m market_xgb.tune_no artifacts/tune_no_180.json data/obs_180min.csv   # ~5 min per horizon
```
Do not use the last-25% block to tune anything further; collect new future events instead.
