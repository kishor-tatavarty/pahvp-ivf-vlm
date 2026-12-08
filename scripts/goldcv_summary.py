"""Summary table for the paper: CNN and VLM under silver vs gold supervision, plus VLM seeds and vision-LoRA runs.
Per run: accuracy, macro-F1, quadratic-weighted kappa (EXP: grades 1-5; ICM/TE: A/B/C only),
and the A-rate (share of A predictions where gold is A/B/C) vs the gold A-rate -> the label-bias test.
Usage: python goldcv_summary.py      Output: goldcv/summary.csv
"""
import os
import glob, re
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf")); OUT = BASE / "goldcv"; OUT.mkdir(exist_ok=True)
NC = {"EXP": 5, "ICM": 4, "TE": 4}

def norm(s):
    s = s.astype(str).str.strip().replace({"ND": "3", "NA": "", "nan": "", "?": ""})
    return pd.to_numeric(s, errors="coerce")

def qwk(y, p, k):
    if len(y) < 2: return np.nan
    O = np.zeros((k, k))
    for a, b in zip(y, p): O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / max((W * E).sum(), 1e-9)

def f1(y, p, k):
    f = [2 * ((p == c) & (y == c)).sum() / max(2 * ((p == c) & (y == c)).sum() + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum(), 1)
         for c in range(k) if ((p == c) | (y == c)).any()]
    return float(np.mean(f))

def metrics(g, p):
    """g, p: dict head -> numeric Series (aligned). Returns one row."""
    r = {}
    for h, k in NC.items():
        m = g[h].notna(); y = g[h][m].astype(int); q = p[h][m].fillna(-9).astype(int)
        r[f"{h}_acc"] = (q == y).mean(); r[f"{h}_f1"] = f1(y.values, q.values, k)
        if h == "EXP":
            ok = q >= 0; r["EXP_qwk"] = qwk(y[ok].values, q[ok].values, 5)
        else:
            abc = y.isin([0, 1, 2]); both = abc & q.isin([0, 1, 2])
            r[f"{h}_qwk"] = qwk(y[both].values, q[both].values, 3)
            r[f"{h}_Arate"] = (q[abc] == 0).mean(); r[f"{h}_Arate_gold"] = (y[abc] == 0).mean()
    return r

rows = []
# ---- CNN ----
f = OUT / "cnn_goldcv_preds.csv"
if f.exists():
    c = pd.read_csv(f, dtype=str, keep_default_na=False)
    for (mode, seed), d in c.groupby(["mode", "seed"]):
        g = {h: norm(d[h]) for h in NC}
        p = {h: pd.Series(d[[f"{h}_logit{i}" for i in range(k)]].astype(float).values.argmax(1), index=d.index) for h, k in NC.items()}
        rows.append(dict(model="CNN ConvNeXt-T", mode=mode, run=f"seed{seed}", **metrics(g, p)))

# ---- VLM ----
def vlm_rows(files, model, mode, run):
    d = pd.concat([pd.read_csv(x, dtype=str, keep_default_na=False) for x in files])
    d = d[d.repeat.astype(int) == 0].reset_index(drop=True)
    g = {h: norm(d[f"{h}_gold"]) for h in NC}; p = {h: norm(d[f"{h}_pred"]) for h in NC}
    rows.append(dict(model=model, mode=mode, run=run, n=len(d), **metrics(g, p)))

V = BASE / "vlm"
def F(tag, size="7B"): return sorted(glob.glob(str(V / f"finetuned_Qwen2.5-VL-{size}-Instruct_gold_{tag}_t0.0_r1.csv")))
for tag in ["v3", "v3s1", "v3s2"]:
    if F(tag): vlm_rows(F(tag), "VLM Qwen 7B", "silver_only", tag)
if F("v3_32b", "32B"): vlm_rows(F("v3_32b", "32B"), "VLM Qwen 32B", "silver_only", "v3_32b")
for tag in ["vl1e5s0", "vl1e5s1", "vl1e5s2"]:
    if F(tag): vlm_rows(F(tag), "VLM Qwen 7B + vision LoRA 1e-5", "silver_only", tag)
for mode, pre in [("silver_gold", "gcv_sg"), ("gold_only", "gcv_go")]:
    fs = [x for k in range(5) for x in F(f"{pre}_f{k}")]
    if len(fs) == 5: vlm_rows(fs, "VLM Qwen 7B", mode, pre)
    elif fs: print(f"WARNING {pre}: only {len(fs)}/5 folds found, skipped")

R = pd.DataFrame(rows); R.to_csv(OUT / "summary_runs.csv", index=False)
cols = [c for c in R.columns if c not in ("model", "mode", "run", "n")]
S = R.groupby(["model", "mode"])[cols].agg(["mean", "std"]); S.columns = [f"{a}_{b}" for a, b in S.columns]
S.insert(0, "runs", R.groupby(["model", "mode"]).size()); S.to_csv(OUT / "summary.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
show = ["EXP_acc", "ICM_acc", "TE_acc", "EXP_qwk", "ICM_qwk", "TE_qwk", "ICM_Arate", "TE_Arate"]
T = R.groupby(["model", "mode"])[show].agg(lambda s: f"{s.mean():.3f}" + (f"±{s.std():.3f}" if len(s) > 1 else ""))
T.insert(0, "runs", R.groupby(["model", "mode"]).size())
print(T.to_string())
print(f"\nGold A-rate (A/B/C images): ICM {R.ICM_Arate_gold.iloc[0]:.2f}  TE {R.TE_Arate_gold.iloc[0]:.2f}")
print("Bias test: if gold training pulls A-rate toward the gold A-rate and lifts ICM/TE accuracy, the silver-label bias claim holds.")
