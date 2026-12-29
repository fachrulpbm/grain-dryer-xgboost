"""Permutation importance on the nonlinear test sessions, and estimates for extrapolation sessions E02 and E03."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from common import DATA, RESULTS, FEATURES as F, load_minute_rows, rmse, xgb

sp = json.load(open(DATA / "split_tuning.json")); test_ids = set(sp["test_ids"]); train_ids = sp["train_ids"]
d1, _ = load_minute_rows()
D = d1[d1["shape"] == "nonlinear"]
tr = D[D.session.isin(train_ids)]; te = D[D.session.isin(test_ids)]; ex = D[D.group == "ext"]
xg = xgb(200, 3).fit(tr[F].values, tr.remaining.values)   # tuned values for the nonlinear data
lr = make_pipeline(StandardScaler(), LinearRegression()).fit(tr[F].values, tr.remaining.values)
rng = np.random.default_rng(5); rows = []
for nm, m in [("LR", lr), ("XGBoost", xg)]:
    base = rmse(te.remaining, m.predict(te[F].values))
    for j, f in enumerate(F):
        inc = []
        for _ in range(20):
            X = te[F].values.copy(); X[:, j] = rng.permutation(X[:, j])
            inc.append(rmse(te.remaining, m.predict(X)) - base)
        rows.append(dict(model=nm, feature=f, inc_mean=np.mean(inc), inc_sd=np.std(inc, ddof=1), base=base))
PI = pd.DataFrame(rows); PI.to_csv(RESULTS / "permutation_importance.csv", index=False)
print(PI.round(1).to_string(index=False))
E = []
for sid in ["E02", "E03"]:
    q = ex[ex.session == sid].copy()
    q["xgb"] = np.maximum(xg.predict(q[F].values), 0); q["lr"] = np.maximum(lr.predict(q[F].values), 0)
    E.append(q[["session", "t_min", "remaining", "xgb", "lr"]])
pd.concat(E).to_csv(RESULTS / "extrapolation_sessions_E02_E03.csv", index=False)
