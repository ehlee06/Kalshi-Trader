from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
    "yes_bid", "yes_ask", "yes_mid", "yes_spread", "last_price",
    "log_volume_30m", "log_volume_60m", "log_open_interest",
    "mid_change_5m", "mid_change_30m", "bid_change_30m", "hours_since_open",
    "minutes_history", "event_peer_yes_mid", "event_peer_yes_bid",
    "event_peer_log_volume_30m", "event_market_count", "term_prior_rate",
    "term_prior_log_count",
]
CATEGORICAL_FEATURES = ["target_term"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RAW_REQUIRED = {
    "event_id", "market_ticker", "target_term", "event_start_time", "open_time",
    "close_time", "decision_time", "yes_bid", "yes_ask", "last_price", "volume_30m",
    "volume_60m", "open_interest", "mid_change_5m", "mid_change_30m",
    "bid_change_30m", "hours_since_open", "minutes_history",
}


def load_rows(path: str | Path, require_labels: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = RAW_REQUIRED.difference(df.columns)
    if require_labels and "outcome_yes" not in df:
        missing.add("outcome_yes")
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    df["event_start_time"] = pd.to_datetime(df["event_start_time"], utc=True, errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True, errors="coerce")
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True, errors="coerce")
    df["decision_time"] = pd.to_datetime(df["decision_time"], utc=True, errors="coerce")
    numeric = [
        "yes_bid", "yes_ask", "last_price", "volume_30m", "volume_60m",
        "open_interest", "mid_change_5m", "mid_change_30m", "bid_change_30m",
        "hours_since_open", "minutes_history",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["target_term"] = df["target_term"].fillna("unknown").astype(str).str.casefold().str.strip()
    if require_labels:
        df["outcome_yes"] = pd.to_numeric(df["outcome_yes"], errors="coerce")
    required_values = [
        "event_id", "market_ticker", "event_start_time", "open_time", "close_time",
        "decision_time", *numeric,
    ]
    if require_labels:
        required_values.append("outcome_yes")
    df = df.dropna(subset=required_values)
    valid_quotes = (
        df["yes_bid"].between(0, 1)
        & df["yes_ask"].between(0, 1)
        & (df["yes_ask"] >= df["yes_bid"])
    )
    pre_event = df["decision_time"] < df["event_start_time"]
    pre_close = df["decision_time"] < df["close_time"]
    valid_labels = df["outcome_yes"].isin([0, 1]) if require_labels else pd.Series(True, index=df.index)
    df = df[valid_quotes & pre_event & pre_close & valid_labels].copy()
    if df.empty:
        raise ValueError("No valid rows remain after checking timestamps, quotes, and outcomes.")
    return df.reset_index(drop=True)


def build_features(
    rows: pd.DataFrame,
    prior_counts: dict[str, dict[str, float]] | None = None,
    update_priors_from_labels: bool = False,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Create pre-decision features and optionally roll term priors forward by event."""
    df = rows.copy().sort_values(["event_start_time", "event_id", "market_ticker"]).reset_index(drop=True)
    df["yes_mid"] = (df["yes_bid"] + df["yes_ask"]) / 2.0
    df["yes_spread"] = df["yes_ask"] - df["yes_bid"]
    df["log_volume_30m"] = np.log1p(df["volume_30m"].clip(lower=0))
    df["log_volume_60m"] = np.log1p(df["volume_60m"].clip(lower=0))
    df["log_open_interest"] = np.log1p(df["open_interest"].clip(lower=0))

    event = df.groupby("event_id", sort=False)
    count = event["yes_mid"].transform("size").astype(float)
    safe_peers = (count - 1).clip(lower=1)
    df["event_peer_yes_mid"] = ((event["yes_mid"].transform("sum") - df["yes_mid"]) / safe_peers)
    df["event_peer_yes_bid"] = ((event["yes_bid"].transform("sum") - df["yes_bid"]) / safe_peers)
    peer_volume_sum = event["volume_30m"].transform("sum") - df["volume_30m"]
    df["event_peer_log_volume_30m"] = np.log1p(peer_volume_sum.clip(lower=0) / safe_peers)
    df["event_market_count"] = (count - 1).clip(lower=0)
    solo = count <= 1
    df.loc[solo, "event_peer_yes_mid"] = df.loc[solo, "yes_mid"]
    df.loc[solo, "event_peer_yes_bid"] = df.loc[solo, "yes_bid"]
    df.loc[solo, "event_peer_log_volume_30m"] = df.loc[solo, "log_volume_30m"]

    history: dict[str, dict[str, float]] = defaultdict(lambda: {"yes": 0.0, "total": 0.0})
    for term, values in (prior_counts or {}).items():
        history[term] = {"yes": float(values.get("yes", 0)), "total": float(values.get("total", 0))}
    df["term_prior_rate"] = 0.5
    df["term_prior_log_count"] = 0.0
    for _, indices in df.groupby("event_id", sort=False).groups.items():
        idx = list(indices)
        terms = df.loc[idx, "target_term"].astype(str)
        for row_index, term in zip(idx, terms):
            counts = history[term]
            df.at[row_index, "term_prior_rate"] = (counts["yes"] + 1.0) / (counts["total"] + 2.0)
            df.at[row_index, "term_prior_log_count"] = float(np.log1p(counts["total"]))
        if update_priors_from_labels and "outcome_yes" in df:
            for term, group in df.loc[idx].groupby("target_term", sort=False):
                history[str(term)]["yes"] += float(group["outcome_yes"].sum())
                history[str(term)]["total"] += float(len(group))
    for name in NUMERIC_FEATURES:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df, {key: dict(value) for key, value in history.items()}


def save_term_history(path: str | Path, history: dict[str, dict[str, float]]) -> None:
    Path(path).write_text(json.dumps(history, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_term_history(path: str | Path) -> dict[str, dict[str, float]]:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}
