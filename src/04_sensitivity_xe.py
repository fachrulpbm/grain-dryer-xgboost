"""Sensitivity to the equilibrium moisture content (8, 10, 12% w.b.), nonlinear data, main split.
K70 is recalibrated for each value with Equation (4)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from common import DATA, RESULTS, FEATURES as F, k70_for, minute_rows, rmse, sessions, simulate_session, tune_xgb, xgb

split = json.load(open(DATA / "split_tuning.json"))
test_ids = set(split["test_ids"]); train_ids = split["train_ids"]
out = []
for me in [8.0, 10.0, 12.0]:
    k70 = k70_for(me); r = np.random.default_rng(22); fr = []; durs = []
    for sid, m0, tair, tg0, grp in sessions():
        d, meta = simulate_session(sid, m0, tair, tg0, r, "nonlinear", me_wb=me, k70=k70)
        d["group"] = grp; fr.append(d); durs.append((grp, meta["duration"]))
    d1 = minute_rows(pd.concat(fr, ignore_index=True))
    tr = d1[d1.session.isin(train_ids)]; te = d1[d1.session.isin(test_ids)]; ex = d1[d1.group == "ext"]
    X, y, g = tr[F].values, tr.remaining.values, tr.session.values
    _, md, ne = tune_xgb(X, y, g)
    din = [D for grp, D in durs if grp == "in"]
    for name, mdl in [("LR", make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)), ("XGBoost", xgb(ne, md).fit(X, y))]:
        pt = mdl.predict(te[F].values); pe = mdl.predict(ex[F].values); last = te.remaining.values <= 120
        out.append(dict(Xe=me, k70=k70, dur_min=round(min(din)), dur_max=round(max(din)), model=name,
                        rmse_test=rmse(te.remaining.values, pt), rmse_last120=rmse(te.remaining.values[last], pt[last]),
                        rmse_ext=rmse(ex.remaining.values, pe),
                        depth=md if name == "XGBoost" else None, trees=ne if name == "XGBoost" else None))
R = pd.DataFrame(out); R.to_csv(RESULTS / "sensitivity_Xe.csv", index=False)
print(R.round(2).to_string(index=False))
