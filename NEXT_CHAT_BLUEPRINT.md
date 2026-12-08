# Next-chat blueprint: Kalshi word-market XGBoost

## Goal

Continue the offline XGBoost research for Trump word-mention markets. Do one final, cheap fit with the saved SkyDiscover configuration, evaluate it once on the untouched chronological holdout, and report whether the data show a repeatable fee-adjusted edge. Do not place orders.

## Project location

`/Users/huh/Documents/Codex/2026-12-06/im-g/outputs/kalshi_xgboost_research`

Relevant files:

- `data/public_observations.csv` — 834 collected observations; 8 of the first 1,000 market requests were unavailable after rate-limit retries.
- `src/market_xgb/train_xgb.py` — XGBoost fit, chronological event split, metrics, and one-contract NO backtest.
- `src/market_xgb/features.py` — point-in-time-safe features and event/term priors.
- `skydiscover/evaluator.py` — bounded, JSON-only candidate evaluator. It never uses the latest holdout events.
- `skydiscover/best_config.json` — best effective config from the completed local SkyDiscover run.
- `artifacts/skydiscover_run/best/best_program_info.json` — best candidate’s fold metrics and config.
- `artifacts/metrics.json` — baseline model metrics; these are **not** the selected-config final evaluation.

## Data and split already in place

The dataset contains 834 rows across 32 speech events. Snapshots are anchored at least 10 minutes before the earlier of the market close or recorded speech occurrence, avoiding post-speech leakage. The event-ordered split has 25 training events (651 rows) and 7 final holdout events (183 rows). Event weights are scaled to give each event equal total influence while keeping average row weight at 1.

Do not change the event split, feature definitions, or threshold based on the 7-event holdout. SkyDiscover tuned only on three rolling folds from the earlier events; its saved candidate records `final_holdout_used: false`.

## Current findings

The original baseline on the final holdout had XGBoost Brier 0.001015 versus market-midpoint Brier 0.000201, with one hypothetical NO trade and estimated net P&L of $0.06 per contract. A single trade across seven held-out events is not evidence of a reliable edge, and the baseline was not the SkyDiscover-selected model.

SkyDiscover completed seven candidate proposals with local Ollama and selected iteration 7. On its three earlier chronological validation folds, the selected candidate had mean Brier 0.001200 versus market midpoint 0.001291 and estimated mean NO P&L of +$0.000255 per market. Those are development-fold results; the simulated return is effectively zero and can be dominated by fills, fees, and event correlation.

The final holdout has **not** yet been evaluated with the selected config. The next chat should do exactly that before drawing a conclusion.

## One final fit to run

Use the existing temporary runtime if it is still present:

```bash
cd /Users/huh/Documents/Codex/2026-12-06/im-g
DYLD_LIBRARY_PATH="/private/tmp/kalshi_xgb_env/libomp" \
PYTHONPATH="$PWD/outputs/kalshi_xgboost_research/src" \
/private/tmp/kalshi_xgb_env/bin/python -m market_xgb.train_xgb \
  --input outputs/kalshi_xgboost_research/data/public_observations.csv \
  --output-dir outputs/kalshi_xgboost_research/artifacts/skydiscover_model \
  --holdout-fraction 0.20 \
  --minimum-no-edge 0.03 \
  --config outputs/kalshi_xgboost_research/skydiscover/best_config.json
```

If that temporary runtime no longer exists, follow `README.md` to set up the normal Python 3.13 environment. The final fit is a local XGBoost run; do not call Ollama, run another SkyDiscover search, or fetch more data unless the user asks.

Review `artifacts/skydiscover_model/metrics.json`, `holdout_by_event.csv`, and `holdout_predictions.csv`. Compare both Brier and log loss with the market midpoint; state the number of independent events and trades. Treat estimated fees and fills as uncertain because historical candles have no displayed depth or queue position. Do not call the one-contract backtest a strategy unless the event-level results support it.

## If the result is still inconclusive

Stop before live trading. A meaningful next research phase would need more independent resolved speech events, refreshed executable bid/ask and size data, fee verification, and walk-forward evaluation that reports event-level uncertainty. Keep all snapshots strictly before occurrence and close times. Do not use the final holdout to tune another model; collect a new future holdout for any next search.

## Prompt to paste into a lower-cost new chat

> Continue the project at `/Users/huh/Documents/Codex/2026-12-06/im-g/outputs/kalshi_xgboost_research`. Read `NEXT_CHAT_BLUEPRINT.md` and run only the single final offline XGBoost fit specified there using `skydiscover/best_config.json`. Do not run SkyDiscover or call a local/hosted LLM. Compare the selected model with the market midpoint on the untouched 7-event holdout, explain the limits of the fee-adjusted NO backtest, and update the results in the project. Do not place trades.
