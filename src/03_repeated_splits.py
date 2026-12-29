"""Ten random session splits (seeds 100-109), tuning repeated in each."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from common import RESULTS, FEATURES as F, load_minute_rows, rmse, tune_xgb, xgb

d1, meta = load_minute_rows()
ins = sorted(meta.loc[meta.group == "in", "session"].unique())
rows = []
for rep in range(10):
    rng = np.random.default_rng(100 + rep)
    te = set(rng.choice(ins, 15, replace=False)); tr = [s for s in ins if s not in te]
    for shape in ["linear", "nonlinear"]:
        D = d1[d1["shape"] == shape]; A = D[D.session.isin(tr)]; B = D[D.session.isin(te)]; E = D[D.group == "ext"]
        X, y, g = A[F].values, A.remaining.values, A.session.values
        _, md, ne = tune_xgb(X, y, g)
        for nm, m in [("LR", make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)), ("XGBoost", xgb(ne, md).fit(X, y))]:
            rows.append(dict(rep=rep, data=shape, model=nm,
                             test=rmse(B.remaining.values, m.predict(B[F].values)),
                             ext=rmse(E.remaining.values, m.predict(E[F].values)),
                             depth=md if nm == "XGBoost" else None, trees=ne if nm == "XGBoost" else None))
RS = pd.DataFrame(rows); RS.to_csv(RESULTS / "repeated_splits.csv", index=False)
print(RS.groupby(["data", "model"])[["test", "ext"]].agg(["mean", "std", "min", "max"]).round(1))
