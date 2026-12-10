"""Paired, patient-clustered test of each explanation map against the shuffle null (CPU, ~1 min).

For every gradable gold image i and every map (model, method, head; maps averaged over seeds):
  energy_i      = share of map i on image i's own region (ICM or TE)
  null_i        = mean share of map i on the regions of 200 other gradable images from OTHER patients
  excess_i      = energy_i - null_i           (paired within the image)
The mean excess gets a 95% bootstrap CI over patients (2,000 resamples, each patient with all its images)
and a one-sided bootstrap p-value (share of resamples with mean excess <= 0), Holm-adjusted across all maps.

Usage:  python scripts/shuffle_paired.py
Output: $PAHVP_IVF_ROOT/explain/shuffle_paired.csv
"""
import os
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf")); EX = BASE / "explain"
G = 40; NNULL = 200; NB = 2000; rng = np.random.default_rng(0)
split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
gold = split[split.role == "test"].set_index("Image")
norm = lambda v: (str(v).strip()[:-2] if str(v).strip().endswith(".0") else str(v).strip())

S = np.load(BASE / "segment/kromp_masks.npz"); M = S["masks"]; sidx = {n: i for i, n in enumerate(S["images"])}
k = M.shape[1] // G
down = lambda m: m.astype(np.float32).reshape(len(m), G, k, G, k).mean((2, 4))
REG = {"ICM": down(M == 3), "TE": down(M == 2)}

maps = {}
for f in sorted(EX.glob("maps_*_s*.npz")):
    kind = f.stem.split("_")[1]; z = np.load(f); names = list(z["images"])
    for key in z.files:
        if key == "images":
            continue
        meth, h = key.rsplit("_", 1)
        if h in REG:
            maps.setdefault((kind, "gradxinput" if kind == "vlm" else meth, h), []).append((names, z[key].astype(np.float32)))

rows = []
for (kind, meth, h), lst in sorted(maps.items()):
    names = lst[0][0]
    A = np.mean([a for _, a in lst], 0)
    keep = np.array([norm(gold.at[n, h]) in {"0", "1", "2"} for n in names])
    names = [n for n, kp in zip(names, keep) if kp]; A = A[keep]; A = A / (A.sum((1, 2), keepdims=True) + 1e-8)
    R = REG[h][np.array([sidx[n] for n in names])]
    pats = np.array([gold.at[n, "patient"] for n in names])
    own = (A * R).sum((1, 2))
    null = np.empty(len(A))
    for i in range(len(A)):
        pool = np.nonzero(pats != pats[i])[0]
        j = rng.choice(pool, NNULL, replace=True)
        null[i] = (A[i][None] * R[j]).sum((1, 2)).mean()
    ex = own - null
    up = np.unique(pats); rows_of = {p: np.nonzero(pats == p)[0] for p in up}
    bs = np.array([ex[np.concatenate([rows_of[p] for p in rng.choice(up, len(up))])].mean() for _ in range(NB)])
    rows.append(dict(model=kind, method=meth, head=h, n_images=len(ex), n_patients=len(up), n_seeds=len(lst),
                     energy=own.mean(), shuffle_null=null.mean(), excess=ex.mean(),
                     lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p_one_sided=(bs <= 0).mean()))
out = pd.DataFrame(rows)
# Holm adjustment across all maps; a bootstrap p of 0 is treated as 1/NB (no resample at or below zero)
pv = np.maximum(out.p_one_sided.values, 1 / NB); order = np.argsort(pv); m = len(pv); adj = np.empty(m); run = 0.0
for r, i in enumerate(order):
    run = max(run, min(1.0, (m - r) * pv[i])); adj[i] = run
out["p_holm"] = adj
out.to_csv(EX / "shuffle_paired.csv", index=False)
pd.set_option("display.width", 200); print(out.round(3).to_string(index=False))
