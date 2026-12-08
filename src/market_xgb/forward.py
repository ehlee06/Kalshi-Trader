"""Frozen-rule forward test. `freeze` trains one model per horizon on all events
available now and records them; `evaluate` later scores ONLY events that were
not in the freeze. No tuning ever happens here. Read-only data; no orders."""
from __future__ import annotations
import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd
from market_xgb.features import FEATURE_COLUMNS, build_features, load_rows
from market_xgb.train_xgb import event_ids_in_time_order, event_weights, make_pipeline
from market_xgb.tune_no import BASE, summarize, trades

def freeze(tune_dir: Path, data_dir: Path, out: Path, drop_last_events: int = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "horizons": {}}
    for m, tf in ((60, "tune_no_60.json"), (180, "tune_no_180.json"), (360, "tune_no_360.json")):
        sel = json.loads((tune_dir / tf).read_text())[0]["selected"]
        feats, _ = build_features(load_rows(data_dir / f"obs_{m}min.csv", True), update_priors_from_labels=True)
        ev = event_ids_in_time_order(feats)
        if drop_last_events: ev = ev[:-drop_last_events]
        train = feats[feats.event_id.astype(str).isin(set(ev))]
        pipe = make_pipeline(sel["params"], BASE["features"])
        pipe.fit(train[FEATURE_COLUMNS], train["outcome_yes"].astype(int), xgb__sample_weight=event_weights(train))
        joblib.dump(pipe, out / f"frozen_{m}min.joblib")
        manifest["horizons"][str(m)] = {"blend_weight": sel["blend_weight"], "min_edge": sel["min_edge"],
                                        "params": sel["params"], "frozen_event_ids": [str(e) for e in ev]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("frozen", {m: len(h["frozen_event_ids"]) for m, h in manifest["horizons"].items()})

def evaluate(frozen: Path, data_dir: Path, out: Path) -> None:
    man = json.loads((frozen / "manifest.json").read_text()); res = {"frozen_at_utc": man["frozen_at_utc"],
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "horizons": {}}
    for m, h in man["horizons"].items():
        feats, _ = build_features(load_rows(data_dir / f"fwd_{m}min.csv", True), update_priors_from_labels=True)
        new = feats[~feats.event_id.astype(str).isin(set(h["frozen_event_ids"]))]
        if new.event_id.nunique() == 0:
            res["horizons"][m] = {"new_events": 0}; continue
        pipe = joblib.load(frozen / f"frozen_{m}min.joblib")
        p = np.clip(pipe.predict_proba(new[FEATURE_COLUMNS])[:, 1], 1e-6, 1 - 1e-6)
        mid = np.clip((new.yes_bid + new.yes_ask) / 2, 1e-6, 1 - 1e-6); y = new.outcome_yes.astype(int).to_numpy()
        res["horizons"][m] = {"new_events": int(new.event_id.nunique()), "new_rows": int(len(new)),
            "model_brier": float(((p - y) ** 2).mean()), "mid_brier": float(((mid.to_numpy() - y) ** 2).mean()),
            "frozen_rule": summarize(trades(new, p, h["blend_weight"], h["min_edge"])),
            "naive_no_all_unsettled": summarize(trades(new, np.full(len(new), .5), 0.0, -9))}
    out.write_text(json.dumps(res, indent=2) + "\n"); print(json.dumps(res, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("--tune-dir", default="artifacts"); f.add_argument("--data-dir", default="data")
    f.add_argument("--out", default="frozen"); f.add_argument("--drop-last-events", type=int, default=0)
    e = sub.add_parser("evaluate"); e.add_argument("--frozen", default="frozen"); e.add_argument("--data-dir", default="data")
    e.add_argument("--out", default="artifacts/forward_latest.json")
    a = ap.parse_args()
    if a.cmd == "freeze": freeze(Path(a.tune_dir), Path(a.data_dir), Path(a.out), a.drop_last_events)
    else: evaluate(Path(a.frozen), Path(a.data_dir), Path(a.out))
