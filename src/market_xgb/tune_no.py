"""Walk-forward tuning of when NO is underpriced. Tunes on the earliest 50% of
events only; scores the chosen strategy once on the next 25% (fresh) and, for
reference, on the last 25% (already seen earlier, so not independent)."""
from __future__ import annotations
import itertools, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from market_xgb.features import FEATURE_COLUMNS, build_features, load_rows
from market_xgb.train_xgb import event_weights, event_ids_in_time_order, fee_per_contract, make_pipeline

BASE = json.loads(Path("skydiscover/best_config.json").read_text())
GRID = [dict(max_depth=d, n_estimators=n, learning_rate=lr, min_child_weight=mcw, reg_lambda=rl,
             subsample=0.85, colsample_bytree=0.75)
        for d, n, lr, mcw, rl in itertools.product([2, 3], [150, 400], [0.02, 0.05], [5, 15], [5, 20])]
EDGES = [0.03, 0.05, 0.08, 0.12]; WEIGHTS = [0.25, 0.5, 1.0]

def fit_predict(train, test, params):
    pipe = make_pipeline(params, BASE["features"])
    pipe.fit(train[FEATURE_COLUMNS], train["outcome_yes"].astype(int), xgb__sample_weight=event_weights(train))
    return np.clip(pipe.predict_proba(test[FEATURE_COLUMNS])[:, 1], 1e-6, 1 - 1e-6)

def trades(df, p_model, w, edge):
    mid = (df.yes_bid + df.yes_ask) / 2
    p = w * p_model + (1 - w) * mid
    no_ask = (1 - df.yes_bid).clip(0, 1)
    fee = no_ask.map(fee_per_contract)
    ex = (1 - p) - no_ask - fee
    pnl = (1 - df.outcome_yes) - no_ask - fee
    sel = (ex >= edge) & (df.yes_bid >= 0.05) & (df.yes_ask <= 0.95)   # unsettled quotes only
    return pd.DataFrame({"event_id": df.event_id[sel], "pnl": pnl[sel], "cost": (no_ask + fee)[sel]})

def summarize(t, boots=2000, seed=3):
    if len(t) == 0: return dict(trades=0, events=0, ret=None, lo=None, hi=None, profitable_events=0)
    g = t.groupby("event_id").agg(p=("pnl", "sum"), c=("cost", "sum"))
    rng = np.random.default_rng(seed); n = len(g); r = []
    for _ in range(boots):
        s = g.iloc[rng.integers(0, n, n)]; r.append(s.p.sum() / s.c.sum())
    lo, hi = np.percentile(r, [2.5, 97.5])
    return dict(trades=int(len(t)), events=int(n), ret=float(g.p.sum() / g.c.sum()), lo=float(lo), hi=float(hi),
                profitable_events=int((g.p > 0).sum()), pnl=float(g.p.sum()))

def run(path):
    feats, _ = build_features(load_rows(path, True), update_priors_from_labels=True)
    ev = event_ids_in_time_order(feats); n = len(ev)
    a, b = int(n * 0.50), int(n * 0.75)
    tune_ev, new_ev, old_ev = ev[:a], ev[a:b], ev[b:]
    sub = lambda ids: feats[feats.event_id.astype(str).isin(set(ids))]
    tune = sub(tune_ev)
    # rolling-origin folds inside the tune block
    cuts = [int(len(tune_ev) * f) for f in (0.5, 0.67, 0.84)] + [len(tune_ev)]
    folds = [(sub(tune_ev[:cuts[i]]), sub(tune_ev[cuts[i]:cuts[i + 1]])) for i in range(3)]
    best = None; n_cfg = 0
    for params in GRID:
        preds = [fit_predict(tr, va, params) for tr, va in folds]
        for w, edge in itertools.product(WEIGHTS, EDGES):
            n_cfg += 1
            t = pd.concat([trades(va, p, w, edge) for (tr, va), p in zip(folds, preds)])
            if len(t) < 30: continue
            s = summarize(t, boots=300)
            score = s["lo"]                      # conservative: lower bound across validation events
            if best is None or score > best[0]: best = (score, params, w, edge, s)
    out = {"file": str(path), "events": n, "tune_events": len(tune_ev), "fresh_test_events": len(new_ev),
           "seen_events": len(old_ev), "configs_tried": n_cfg}
    naive = lambda df: trades(df, np.full(len(df), 0.5), 0.0, -9)   # buy NO on every unsettled market
    if best is None:
        out["selected"] = None; out["note"] = "no config produced >=30 validation trades"; return out
    score, params, w, edge, vs = best
    out["selected"] = dict(params=params, blend_weight=w, min_edge=edge, validation=vs)
    for name, ids in (("fresh_test", new_ev), ("seen_last_25pct", old_ev)):
        te = sub(ids); trn = sub([e for e in ev if e not in set(ids) and ev.index(e) < ev.index(ids[0])])
        p = fit_predict(trn, te, params)
        out[name] = dict(model=summarize(trades(te, p, w, edge)), naive_no_all_unsettled=summarize(naive(te)))
    return out

if __name__ == "__main__":
    res = [run(Path(p)) for p in sys.argv[2:]]
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
