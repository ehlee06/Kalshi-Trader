from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from market_xgb.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    load_rows,
    save_term_history,
)


def event_ids_in_time_order(df: pd.DataFrame) -> list[str]:
    event_times = df.groupby("event_id")["event_start_time"].min().sort_values()
    return event_times.index.astype(str).tolist()


def make_pipeline(params: dict | None = None, feature_columns: list[str] | None = None) -> Pipeline:
    params = params or {}
    selected = set(feature_columns or FEATURE_COLUMNS)
    numeric_features = [name for name in NUMERIC_FEATURES if name in selected]
    categorical_features = [name for name in CATEGORICAL_FEATURES if name in selected]
    if len(numeric_features) < 5:
        raise ValueError("A candidate must keep at least five numeric features.")
    preprocessor = ColumnTransformer(
        [
            ("numeric", "passthrough", numeric_features),
            *(
                [("term", OneHotEncoder(handle_unknown="ignore", min_frequency=2), categorical_features)]
                if categorical_features
                else []
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    classifier = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=int(params.get("n_estimators", 300)),
        max_depth=int(params.get("max_depth", 2)),
        learning_rate=float(params.get("learning_rate", 0.035)),
        subsample=float(params.get("subsample", 0.85)),
        colsample_bytree=float(params.get("colsample_bytree", 0.9)),
        min_child_weight=float(params.get("min_child_weight", 8)),
        reg_lambda=float(params.get("reg_lambda", 8.0)),
        tree_method="hist",
        n_jobs=4,
        random_state=23,
    )
    return Pipeline([("features", preprocessor), ("xgb", classifier)])


def chronological_split(df: pd.DataFrame, holdout_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = event_ids_in_time_order(df)
    if len(events) < 10:
        raise ValueError("Need at least 10 distinct events for a chronological holdout.")
    holdout_count = max(1, math.ceil(len(events) * holdout_fraction))
    holdout_ids = set(events[-holdout_count:])
    is_holdout = df["event_id"].astype(str).isin(holdout_ids)
    return df[~is_holdout].copy(), df[is_holdout].copy()


def event_weights(df: pd.DataFrame) -> np.ndarray:
    counts = df.groupby("event_id")["event_id"].transform("size").to_numpy()
    # Equal total influence per event, scaled so average row weight remains 1.
    return (len(df) / df["event_id"].nunique()) / counts


def fee_per_contract(price: float, multiplier: float = 0.07) -> float:
    raw_fee = multiplier * price * (1.0 - price)
    return math.ceil(raw_fee * 100.0 - 1e-10) / 100.0 if raw_fee > 0 else 0.0


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(brier_score_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))


def summarize_no_strategy(scored: pd.DataFrame, min_edge: float) -> dict:
    no_ask = (1.0 - scored["yes_bid"]).clip(0, 1)
    fees = no_ask.map(fee_per_contract)
    p_no = 1.0 - scored["p_yes"]
    expected_edge = p_no - no_ask - fees
    actual_pnl = (1 - scored["outcome_yes"]) - no_ask - fees
    trade = expected_edge >= min_edge
    cost = (no_ask + fees)[trade].sum()
    pnl = actual_pnl[trade].sum()
    return {
        "minimum_predicted_edge_dollars": min_edge,
        "trades": int(trade.sum()),
        "wins": int(((scored.loc[trade, "outcome_yes"] == 0)).sum()),
        "net_pnl_dollars_per_contract": round(float(pnl), 4),
        "capital_deployed_dollars": round(float(cost), 4),
        "return_on_deployed_capital": round(float(pnl / cost), 4) if cost > 0 else None,
        "mean_predicted_edge_dollars": round(float(expected_edge[trade].mean()), 4) if trade.any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit an XGBoost YES-probability model with event-time holdout.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--minimum-no-edge", type=float, default=0.03)
    parser.add_argument("--config", help="Optional SkyDiscover-selected model config JSON")
    args = parser.parse_args()
    if not 0.05 <= args.holdout_fraction <= 0.4:
        parser.error("--holdout-fraction must be between 0.05 and 0.4")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    raw = load_rows(args.input, require_labels=True)
    # Priors are rolled forward one whole event at a time. No row can see a
    # result from its own event or any later event.
    featured, history = build_features(raw, update_priors_from_labels=True)
    train, holdout = chronological_split(featured, args.holdout_fraction)
    if train["outcome_yes"].nunique() != 2 or holdout["outcome_yes"].nunique() != 2:
        raise ValueError("Both YES and NO outcomes must appear in training and the final holdout.")

    config = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    allowed_numeric = set(NUMERIC_FEATURES)
    selected_features = config.get("features", FEATURE_COLUMNS)
    if not isinstance(selected_features, list) or any(
        feature not in allowed_numeric | set(CATEGORICAL_FEATURES) for feature in selected_features
    ):
        raise ValueError("Config contains an unknown feature name.")
    pipeline = make_pipeline(config.get("xgb", config), selected_features)
    pipeline.fit(
        train[FEATURE_COLUMNS],
        train["outcome_yes"].astype(int),
        xgb__sample_weight=event_weights(train),
    )
    holdout = holdout.copy()
    holdout["p_yes"] = pipeline.predict_proba(holdout[FEATURE_COLUMNS])[:, 1]
    holdout["p_no"] = 1 - holdout["p_yes"]
    holdout["market_yes_mid"] = (holdout["yes_bid"] + holdout["yes_ask"]) / 2
    holdout.to_csv(output / "holdout_predictions.csv", index=False)

    y = holdout["outcome_yes"].astype(int).to_numpy()
    p = np.clip(holdout["p_yes"].to_numpy(), 1e-6, 1 - 1e-6)
    market = np.clip(holdout["market_yes_mid"].to_numpy(), 1e-6, 1 - 1e-6)
    event_metrics = []
    for event_id, group in holdout.groupby("event_id", sort=False):
        ey = group["outcome_yes"].astype(int).to_numpy()
        ep = group["p_yes"].to_numpy()
        em = group["market_yes_mid"].to_numpy()
        event_metrics.append(
            {
                "event_id": event_id,
                "markets": int(len(group)),
                "xgb_brier": brier(ey, ep),
                "market_mid_brier": brier(ey, em),
                "xgb_brier_minus_market": brier(ey, ep) - brier(ey, em),
            }
        )
    pd.DataFrame(event_metrics).to_csv(output / "holdout_by_event.csv", index=False)

    metrics = {
        "series": "KXTRUMPMENTION",
        "decision_horizon_minutes_before_event_or_close": 10,
        "train_events": int(train["event_id"].nunique()),
        "holdout_events": int(holdout["event_id"].nunique()),
        "train_rows": int(len(train)),
        "holdout_rows": int(len(holdout)),
        "holdout_yes_rate": float(y.mean()),
        "xgb_brier": brier(y, p),
        "market_mid_brier": brier(y, market),
        "xgb_log_loss": float(log_loss(y, p, labels=[0, 1])),
        "market_mid_log_loss": float(log_loss(y, market, labels=[0, 1])),
        "holdout_events_xgb_brier_better_than_mid": int(
            sum(row["xgb_brier_minus_market"] < 0 for row in event_metrics)
        ),
        "holdout_events_compared": len(event_metrics),
        "no_only_fee_adjusted_holdout_backtest": summarize_no_strategy(
            holdout, float(config.get("minimum_no_edge", args.minimum_no_edge))
        ),
        "fee_assumption": "ceil(0.07 * contract_price * (1-contract_price) to the next cent); verify current series-specific fees",
        "limits": [
            "One snapshot per market at the final available one-minute candle at least 10 minutes before event occurrence or market close, whichever comes first.",
            "Historical candlesticks do not include displayed depth, queue position, or guaranteed fills.",
            "No live or automated order placement is included.",
            "The chronological holdout contains few independent events; results are exploratory.",
        ],
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    joblib.dump(pipeline, output / "xgb_pipeline.joblib")
    pipeline.named_steps["xgb"].save_model(output / "xgb_yes_model.json")
    save_term_history(output / "term_history.json", history)
    (output / "selected_config.json").write_text(json.dumps(config or {
        "xgb": {"n_estimators": 300, "max_depth": 2, "learning_rate": 0.035,
                "subsample": 0.85, "colsample_bytree": 0.9,
                "min_child_weight": 8, "reg_lambda": 8.0},
        "features": FEATURE_COLUMNS,
        "minimum_no_edge": args.minimum_no_edge,
    }, indent=2) + "\n", encoding="utf-8")
    (output / "feature_columns.json").write_text(
        json.dumps({"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES}, indent=2) + "\n",
        encoding="utf-8",
    )
    booster = pipeline.named_steps["xgb"].get_booster()
    importance = sorted(booster.get_score(importance_type="gain").items(), key=lambda item: item[1], reverse=True)
    (output / "feature_importance.json").write_text(
        json.dumps([{"feature": key, "gain": float(value)} for key, value in importance], indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
