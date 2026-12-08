# Kalshi Trump word markets: local XGBoost research

For a low-effort continuation, see [`NEXT_CHAT_BLUEPRINT.md`](NEXT_CHAT_BLUEPRINT.md). It records the selected SkyDiscover config, the untouched holdout split, current metrics, and the single next fit to run.

This is an offline research project. It trains an open-source XGBoost classifier to estimate the probability that a Trump speech market resolves YES. It does not access a Kalshi account or place orders.

## Data and decision point

`collect_public.py` reads the free Kalshi historical markets and historical candlesticks endpoints. By default it collects 1,000 resolved `KXTRUMPMENTION` markets and one snapshot per market, using the last complete 1-minute candle at least 10 minutes before whichever comes first: market close or recorded occurrence time. This keeps the snapshot before the speech even when a contract closes later. The model uses YES bid/ask, the prior 5/30-minute quote movement, recent volume, open interest, related-market prices from the same event, and the target term's hit rate in earlier events.

Candlesticks have price and volume but not historical displayed size or depth. The backtest therefore estimates one-contract fees and returns from candle quotes. It cannot establish that a hypothetical order would have filled. Treat this as a first research pass, not a proven trading edge.

## Install and train

Use Python 3.13 or newer supported by your XGBoost wheels. From this directory:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"

python -m market_xgb.collect_public --max-markets 1000 --workers 4
python -m market_xgb.train_xgb \
  --input data/public_observations.csv \
  --output-dir artifacts \
  --holdout-fraction 0.20 \
  --minimum-no-edge 0.03
```

The split holds out the latest 20% of distinct events in time. The output includes `xgb_pipeline.joblib` (the preprocessor plus classifier), `xgb_yes_model.json` (the XGBoost booster), `term_history.json`, `holdout_predictions.csv`, `holdout_by_event.csv`, and `metrics.json`.

## Score snapshots

Prepare one row per target market in a live event using the raw columns produced by the collector. Include all same-event markets where possible so the model can compute peer-price features. For a basic local scoring run:

```bash
python -m market_xgb.score_snapshot \
  --input data/current_event_snapshots.csv \
  --pipeline artifacts/xgb_pipeline.joblib \
  --term-history artifacts/term_history.json \
  --minimum-edge 0.03 \
  --output artifacts/current_scores.csv
```

The output has `p_yes`, `p_no`, and fee-adjusted YES/NO expected value estimates. Review the contract rules, current executable quotes, displayed size, quote age, and current fee schedule before making any decision. Scoring is not order placement.

## Keep improving with SkyDiscover

SkyDiscover is an open-source algorithm-discovery framework, not a ChatGPT plugin. The included evaluator lets it explore bounded XGBoost settings, feature subsets, and the NO edge threshold. It evaluates three expanding, chronological folds inside the earlier 80% of events; the latest 20% holdout remains untouched until the final comparison. Candidate files are JSON and the evaluator parses them rather than executing candidate code.

This machine has the local Ollama model `gemma4:26b`, so SkyDiscover can use the local OpenAI-compatible endpoint without a hosted model API key. Install the optional dependency and run from this directory:

```bash
pip install -r requirements-skydiscover.txt
export KALSHI_XGB_DATA="$PWD/data/public_observations.csv"
export PYTHONPATH="$PWD/src"
skydiscover-run \
  skydiscover/initial_config.json skydiscover/evaluator.py \
  --config skydiscover/config.yaml \
  --search adaevolve \
  --model ollama/gemma4:26b \
  --api-base http://localhost:11434/v1 \
  --iterations 8 \
  --output artifacts/skydiscover_run
```

Inspect the best candidate in the run output, copy its JSON to `skydiscover/best_config.json`, then retrain against the unchanged final holdout:

```bash
python -m market_xgb.train_xgb \
  --input data/public_observations.csv \
  --output-dir artifacts/skydiscover_model \
  --config skydiscover/best_config.json
```

For a later search, resume from a saved SkyDiscover checkpoint with its `--checkpoint` option. Keep the evaluator's final holdout split fixed and do not use holdout results to choose new features or thresholds.

## What the metrics mean

- **Brier score / log loss:** probability quality; lower is better. Compare XGBoost with the YES midpoint from the same candle.
- **NO backtest:** a hypothetical one-contract NO purchase when predicted value clears the configured edge threshold, with estimated taker fee. It does not model historical depth, queue priority, partial fills, latency, impact, shared bankroll, or settlement disputes.
- **Events:** markets from the same speech are correlated, so the holdout's independent event count matters more than its row count.

There is no guarantee of profit. The holdout is small, the data are historical, and one candle cannot prove that the market quote was executable for a real order.

## References

- [Kalshi historical markets API](https://docs.kalshi.com/api-reference/historical/get-historical-markets)
- [Kalshi historical market candlesticks API](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks)
- [Kalshi fee schedule](https://kalshi.com/fee-schedule)
- [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html)
- [SkyDiscover project](https://github.com/skydiscover-ai/skydiscover)
