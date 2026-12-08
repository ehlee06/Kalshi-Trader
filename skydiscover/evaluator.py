"""SkyDiscover evaluator: score JSON XGBoost configs on rolling event folds.

Only numeric model settings and an allow-listed feature subset are accepted;
candidate files are parsed as JSON and never executed as Python.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from market_xgb.features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    load_rows,
)
from market_xgb.train_xgb import (  # noqa: E402
    chronological_split,
    event_ids_in_time_order,
    fee_per_contract,
    make_pipeline,
)


def clamp(value, low, high, cast=float):
    return cast(min(high, max(low, cast(value))))


def sanitize(candidate: dict) -> dict:
    if not isinstance(candidate, dict):
        raise ValueError("Candidate must be a JSON object.")
    xgb = candidate.get("xgb", {})
    if not isinstance(xgb, dict):
        raise ValueError("xgb must be an object.")
    selected = candidate.get("features", FEATURE_COLUMNS)
    allowed = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    if not isinstance(selected, list) or any(item not in allowed for item in selected):
        raise ValueError("features must be an array of allowed feature names.")
    if len(set(selected) & set(NUMERIC_FEATURES)) < 5:
        raise ValueError("Keep at least five numeric features.")
    if not (set(selected) & set(CATEGORICAL_FEATURES)):
        selected = list(selected) + ["target_term"]
    return {
        "xgb": {
            "n_estimators": clamp(xgb.get("n_estimators", 300), 80, 600, int),
            "max_depth": clamp(xgb.get("max_depth", 2), 1, 5, int),
            "learning_rate": clamp(xgb.get("learning_rate", 0.035), 0.01, 0.12),
            "subsample": clamp(xgb.get("subsample", 0.85), 0.60, 1.0),
            "colsample_bytree": clamp(xgb.get("colsample_bytree", 0.9), 0.50, 1.0),
            "min_child_weight": clamp(xgb.get("min_child_weight", 8), 2, 25, int),
            "reg_lambda": clamp(xgb.get("reg_lambda", 8.0), 0.5, 30.0),
        },
        "features": list(dict.fromkeys(selected)),
        "minimum_no_edge": clamp(candidate.get("minimum_no_edge", 0.03), 0.0, 0.12),
    }


def run_fold(df, train_event_ids, validation_event_ids, config):
    train = df[df["event_id"].astype(str).isin(train_event_ids)]
    valid = df[df["event_id"].astype(str).isin(validation_event_ids)].copy()
    if len(train) < 100 or len(valid) < 20 or train["outcome_yes"].nunique() != 2:
        raise ValueError("Not enough rows or outcomes in this chronological fold.")
    model = make_pipeline(config["xgb"], config["features"])
    counts = train.groupby("event_id")["event_id"].transform("size").to_numpy()
    weights = (len(train) / train["event_id"].nunique()) / counts
    model.fit(train[FEATURE_COLUMNS], train["outcome_yes"].astype(int), xgb__sample_weight=weights)
    valid["p_yes"] = model.predict_proba(valid[FEATURE_COLUMNS])[:, 1]
    valid["p_no"] = 1 - valid["p_yes"]
    valid["market_mid"] = (valid["yes_bid"] + valid["yes_ask"]) / 2
    y = valid["outcome_yes"].astype(int).to_numpy()
    model_brier = float(brier_score_loss(y, valid["p_yes"].to_numpy()))
    market_brier = float(brier_score_loss(y, valid["market_mid"].clip(1e-6, 1 - 1e-6)))
    no_ask = 1 - valid["yes_bid"]
    fees = no_ask.map(fee_per_contract)
    edge = valid["p_no"] - no_ask - fees
    trade = edge >= config["minimum_no_edge"]
    realized = (1 - valid["outcome_yes"]) - no_ask - fees
    pnl_per_market = float(realized[trade].sum() / max(len(valid), 1))
    return {
        "markets": int(len(valid)),
        "events": int(valid["event_id"].nunique()),
        "xgb_brier": model_brier,
        "market_mid_brier": market_brier,
        "no_trades": int(trade.sum()),
        "no_pnl_per_market": pnl_per_market,
    }


def evaluate(program_path):
    try:
        candidate = json.loads(Path(program_path).read_text(encoding="utf-8"))
        config = sanitize(candidate)
        data_path = Path(os.environ.get("KALSHI_XGB_DATA", PROJECT / "data/public_observations.csv"))
        raw = load_rows(data_path, require_labels=True)
        featured, _ = build_features(raw, update_priors_from_labels=True)
        development, _ = chronological_split(featured, 0.20)
        events = event_ids_in_time_order(development)
        validation_width = max(3, len(events) // 5)
        first_start = max(8, len(events) - 3 * validation_width)
        starts = [first_start + i * validation_width for i in range(3)]
        folds = []
        for start in starts:
            if start >= len(events) or start + validation_width > len(events):
                continue
            folds.append(
                run_fold(
                    development,
                    set(events[:start]),
                    set(events[start : start + validation_width]),
                    config,
                )
            )
        if len(folds) < 2:
            raise ValueError("Need at least two rolling validation folds; collect more resolved events.")
        mean_brier = float(np.mean([fold["xgb_brier"] for fold in folds]))
        mean_market_brier = float(np.mean([fold["market_mid_brier"] for fold in folds]))
        mean_no_pnl_per_market = float(np.mean([fold["no_pnl_per_market"] for fold in folds]))
        # Calibration is the main objective. A small fee-adjusted return term
        # steers search toward the NO thesis without letting a few lucky wins
        # dominate. The latest 20% of events is never exposed to this evaluator.
        score = -mean_brier + 0.05 * mean_no_pnl_per_market
        return {
            "combined_score": score,
            "artifacts": {
                "feedback": "Improve chronological Brier score first; the small return term uses YES bid complements and estimated fees.",
                "mean_brier": mean_brier,
                "mean_market_mid_brier": mean_market_brier,
                "mean_no_pnl_per_market": mean_no_pnl_per_market,
                "folds": folds,
                "config": config,
                "final_holdout_used": False,
            },
        }
    except Exception as exc:
        return {"combined_score": -1.0, "artifacts": {"error": str(exc)}}
