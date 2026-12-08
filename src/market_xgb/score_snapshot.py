from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib

from market_xgb.features import build_features, load_rows, load_term_history
from market_xgb.train_xgb import fee_per_contract


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a CSV of same-event market snapshots with trained XGBoost.")
    parser.add_argument("--input", required=True, help="CSV matching collector columns; include all same-event markets when available")
    parser.add_argument("--pipeline", default="artifacts/xgb_pipeline.joblib")
    parser.add_argument("--term-history", default="artifacts/term_history.json")
    parser.add_argument("--minimum-edge", type=float, default=0.03)
    parser.add_argument("--output", default="artifacts/scored_snapshots.csv")
    args = parser.parse_args()

    rows = load_rows(args.input, require_labels=False)
    history = load_term_history(args.term_history)
    featured, _ = build_features(rows, prior_counts=history, update_priors_from_labels=False)
    pipeline = joblib.load(args.pipeline)
    featured["p_yes"] = pipeline.predict_proba(featured[pipeline.feature_names_in_])[:, 1]
    featured["p_no"] = 1 - featured["p_yes"]
    featured["no_ask_estimate"] = 1 - featured["yes_bid"]
    featured["no_fee_estimate"] = featured["no_ask_estimate"].map(fee_per_contract)
    featured["expected_no_value_after_costs"] = (
        featured["p_no"] - featured["no_ask_estimate"] - featured["no_fee_estimate"]
    )
    featured["yes_fee_estimate"] = featured["yes_ask"].map(fee_per_contract)
    featured["expected_yes_value_after_costs"] = (
        featured["p_yes"] - featured["yes_ask"] - featured["yes_fee_estimate"]
    )
    featured["no_edge_threshold_met"] = featured["expected_no_value_after_costs"] >= args.minimum_edge
    featured["yes_edge_threshold_met"] = featured["expected_yes_value_after_costs"] >= args.minimum_edge
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(output, index=False)
    print(
        json.dumps(
            {
                "scored_rows": int(len(featured)),
                "no_edge_rows": int(featured["no_edge_threshold_met"].sum()),
                "yes_edge_rows": int(featured["yes_edge_threshold_met"].sum()),
                "output": str(output),
                "note": "Quote complements and fees are estimates. Check current executable depth and the market's settlement rules yourself.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
