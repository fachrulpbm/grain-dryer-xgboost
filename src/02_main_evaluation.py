"""Main session split (35 train / 15 test), tuning, test and extrapolation results,
random row split (leakage), 10-minute smoothing, and RMSE per test session."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from common import DATA, RESULTS, FEATURES as F, load_minute_rows, metrics, tune_xgb, xgb

RESULTS.mkdir(exist_ok=True)
d1, meta = load_minute_rows()
ins = sorted(meta.loc[meta.group == "in", "session"].unique())
rng = np.random.default_rng(7)
test_ids = set(rng.choice(ins, 15, replace=False))
train_ids = [s for s in ins if s not in test_ids]

res, tuned, per_session = [], {}, []
for shape in ["linear", "nonlinear"]:
    D = d1[d1["shape"] == shape]
    tr = D[D.session.isin(train_ids)]; te = D[D.session.isin(test_ids)]; ex = D[D.group == "ext"]
    X, y, g = tr[F].values, tr.remaining.values, tr.session.values
    lr = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)
    cv, md, ne = tune_xgb(X, y, g)
    tuned[shape] = dict(cv_rmse=cv, max_depth=md, n_estimators=ne)
    xg = xgb(ne, md).fit(X, y)
    for name, mdl in [("LR", lr), ("XGBoost", xg)]:
        for split, S in [("test", te), ("extrapolation", ex)]:
            p = mdl.predict(S[F].values); mm = metrics(S.remaining.values, p)
            last = S.remaining.values <= 120; ml = metrics(S.remaining.values[last], p[last])
            res.append(dict(data=shape, model=name, split=split, **mm, rmse_last120=ml["rmse"]))
        for sid, S in ex.groupby("session"):
            mm = metrics(S.remaining.values, mdl.predict(S[F].values))
            res.append(dict(data=shape, model=name, split="ext_" + sid, **mm, rmse_last120=np.nan))
        for sid, S in te.groupby("session"):
            p = np.maximum(mdl.predict(S[F].values), 0)
            per_session.append(dict(data=shape, model=name, session=sid,
                                    rmse=float(np.sqrt(np.mean((p - S.remaining.values) ** 2)))))
    if shape == "nonlinear":
        # Leakage check: random 80/20 split of rows over all in-range sessions
        A = D[D.group == "in"]; idx = np.random.default_rng(1).permutation(len(A)); cut = int(.8 * len(A))
        a_tr, a_te = A.iloc[idx[:cut]], A.iloc[idx[cut:]]
        for name, mdl in [("XGBoost", xgb(ne, md)), ("LR", make_pipeline(StandardScaler(), LinearRegression()))]:
            mdl.fit(a_tr[F].values, a_tr.remaining.values)
            res.append(dict(data=shape, model=name, split="random_rows",
                            **metrics(a_te.remaining.values, mdl.predict(a_te[F].values)), rmse_last120=np.nan))
        # Smoothing check: causal 10-minute moving average within each session
        Ds = D.copy(); Ds[F] = Ds.groupby("session")[F].transform(lambda s: s.rolling(10, min_periods=1).mean())
        trs = Ds[Ds.session.isin(train_ids)]; tes = Ds[Ds.session.isin(test_ids)]
        for name, mdl in [("LR", make_pipeline(StandardScaler(), LinearRegression())), ("XGBoost", xgb(ne, md))]:
            mdl.fit(trs[F].values, trs.remaining.values); p = mdl.predict(tes[F].values)
            last = tes.remaining.values <= 120
            res.append(dict(data=shape, model=name, split="test_smoothed10",
                            **metrics(tes.remaining.values, p), rmse_last120=metrics(tes.remaining.values[last], p[last])["rmse"]))

R = pd.DataFrame(res); R.to_csv(RESULTS / "results_all.csv", index=False)
PS = pd.DataFrame(per_session); PS.to_csv(RESULTS / "per_session_rmse_test.csv", index=False)
json.dump(dict(tuned=tuned, train_ids=train_ids, test_ids=sorted(test_ids)),
          open(DATA / "split_tuning.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(R[~R.split.str.startswith("ext_")].round(3).to_string(index=False))
print(tuned)
for shape in ["linear", "nonlinear"]:
    p = PS[PS.data == shape].pivot(index="session", columns="model", values="rmse")
    print(shape, "XGBoost better in", int((p.XGBoost < p.LR).sum()), "of", len(p),
          "test sessions; Wilcoxon p =", f"{wilcoxon(p['LR'], p['XGBoost']).pvalue:.2g}")
