"""Generate the synthetic dataset: 56 sessions x {linear, nonlinear}, 5-second rows."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import DATA, sessions, simulate_session

DATA.mkdir(exist_ok=True)
frames, metas = [], []
for shape in ["linear", "nonlinear"]:
    r = np.random.default_rng({"linear": 11, "nonlinear": 22}[shape])
    for sid, m0, tair, tg0, grp in sessions():
        d, meta = simulate_session(sid, m0, tair, tg0, r, shape)
        d["group"] = grp
        meta.update(shape=shape, group=grp)
        frames.append(d); metas.append(meta)
data5s = pd.concat(frames, ignore_index=True)
meta = pd.DataFrame(metas)
data5s.to_csv(DATA / "sessions_5s.csv.gz", index=False)
meta.to_csv(DATA / "sessions_meta.csv", index=False)
print(data5s.shape)
print(meta.groupby(["shape", "group"])["duration"].describe().round(0))
