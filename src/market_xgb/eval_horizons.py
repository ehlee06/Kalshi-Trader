"""Evaluate the fixed SkyDiscover config at several snapshot horizons.

No tuning happens here. The config is fixed, the split is chronological by
event, the holdout is scored once, and uncertainty is an event-level bootstrap.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from market_xgb.features import FEATURE_COLUMNS, build_features, load_rows
from market_xgb.train_xgb import (
    chronological_split, event_weights, make_pipeline, summarize_no_strategy,
)


def evaluate(path: Path, config: dict, holdout_fraction: float, min_edge: float,
             boots: int, seed: int) -> dict:
    raw = load_rows(path, require_labels=True)
    feats, _ = build_features(raw, update_priors_from_labels=True)
    train, hold = chronological_split(feats, holdout_fraction)
    if train["outcome_yes"].nunique() < 2 or hold["outcome_yes"].nunique() < 2:
        return {"file": str(path), "error": "need both outcomes in train and holdout"}
    pipe = make_pipeline(config.get("xgb", config), config.get("features", FEATURE_COLUMNS))
    pipe.fit(train[FEATURE_COLUMNS], train["outcome_yes"].astype(int),
             xgb__sample_weight=event_weights(train))
    hold = hold.copy()
    hold["p_yes"] = np.clip(pipe.predict_proba(hold[FEATURE_COLUMNS])[:, 1], 1e-6, 1 - 1e-6)
    hold["mid"] = np.clip((hold["yes_bid"] + hold["yes_ask"]) / 2, 1e-6, 1 - 1e-6)
    y = hold["outcome_yes"].astype(int).to_numpy()
    hold["se_model"] = (hold["p_yes"] - y) ** 2
    hold["se_mid"] = (hold["mid"] - y) ** 2
    ev = hold.groupby("event_id").agg(n=("se_model", "size"), model=("se_model", "sum"),
                                      mid=("se_mid", "sum"))
    rng = np.random.default_rng(seed)
    diffs = []
    idx = np.arange(len(ev))
    for _ in range(boots):
        s = rng.choice(idx, len(idx), replace=True)
        n = ev["n"].to_numpy()[s].sum()
        diffs.append((ev["model"].to_numpy()[s].sum() - ev["mid"].to_numpy()[s].sum()) / n)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    informative = ((hold["yes_bid"] >= 0.05) & (hold["yes_ask"] <= 0.95)).mean()
    out = hold.drop(columns=["se_model", "se_mid"])
    out.to_csv(path.with_name(path.stem + "_holdout_predictions.csv"), index=False)
    return {
        "file": str(path), "rows": int(len(feats)), "events": int(feats["event_id"].nunique()),
        "train_events": int(train["event_id"].nunique()), "holdout_events": int(len(ev)),
        "holdout_rows": int(len(hold)),
        "share_of_holdout_with_unsettled_quotes": round(float(informative), 3),
        "model_brier": float(hold["se_model"].mean()), "mid_brier": float(hold["se_mid"].mean()),
        "model_logloss": float(log_loss(y, hold["p_yes"], labels=[0, 1])),
        "mid_logloss": float(log_loss(y, hold["mid"], labels=[0, 1])),
        "brier_diff_model_minus_mid": float(hold["se_model"].mean() - hold["se_mid"].mean()),
        "brier_diff_95ci_event_bootstrap": [float(lo), float(hi)],
        "events_model_beats_mid": int((ev["model"] < ev["mid"]).sum()),
        "no_only_backtest": summarize_no_strategy(hold.assign(market_yes_mid=hold["mid"]), min_edge),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--holdout-fraction", type=float, default=0.25)
    ap.add_argument("--minimum-no-edge", type=float, default=0.03)
    ap.add_argument("--bootstraps", type=int, default=2000)
    ap.add_argument("--output", default="artifacts/horizon_eval.json")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    res = [evaluate(Path(p), cfg, a.holdout_fraction, a.minimum_no_edge, a.bootstraps, 7)
           for p in a.inputs]
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
