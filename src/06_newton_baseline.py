"""Physics-based reference: Newton model inverted (Equation 10), with the exact and a misestimated
drying constant, and a check against the reported LPG dryer (27% -> 12% in 17.6 h at 62.11 C)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json
import numpy as np
import pandas as pd
from common import DATA, RESULTS, K70, A_TEMP, ME_WB, TARGET, db, load_minute_rows

sp = json.load(open(DATA / "split_tuning.json")); test_ids = set(sp["test_ids"])
d1, _ = load_minute_rows()


def newton_remaining(df, factor=1.0, me=ME_WB, target=TARGET):
    X = df.mc / (100 - df.mc); Xe = db(me); Xf = db(target)
    k = factor * K70 * np.exp(A_TEMP * (df.tair - 70))
    return np.maximum(np.log(np.clip((X - Xe) / (Xf - Xe), 1e-9, None)) / k, 0)


def r(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


rows = []
for shape in ["nonlinear", "linear"]:
    D = d1[d1["shape"] == shape]; te = D[D.session.isin(test_ids)]; ex = D[D.group == "ext"]
    for f in [0.8, 0.9, 1.0, 1.1, 1.2]:
        pt, pe = newton_remaining(te, f), newton_remaining(ex, f)
        last = te.remaining <= 120
        rows.append(dict(data=shape, k_factor=f, rmse_test=r(te.remaining, pt),
                         mae_test=float(np.mean(abs(te.remaining - pt))),
                         r2_test=float(1 - np.sum((te.remaining - pt) ** 2) / np.sum((te.remaining - te.remaining.mean()) ** 2)),
                         rmse_last120=r(te.remaining[last], pt[last]), rmse_ext=r(ex.remaining, pe)))
    if shape == "nonlinear":
        print({s: round(r(g.remaining, newton_remaining(g)), 1) for s, g in ex.groupby("session")})
R = pd.DataFrame(rows); R.to_csv(RESULTS / "newton_baseline.csv", index=False)
print(R.round(2).to_string(index=False))

# LPG dryer check (summary values reported in the literature)
for me in [10, 8, 6]:
    Xe = db(me); k = K70 * np.exp(A_TEMP * (62.11 - 70))
    t = np.log((db(27) - Xe) / (db(12) - Xe)) / k / 60
    k_need = np.log((db(27) - Xe) / (db(12) - Xe)) / (17.6 * 60)
    print(f"Xe {me}%: predicted {t:.1f} h (reported 17.6 h); k needed {k_need:.5f} vs model {k:.5f} per min")
