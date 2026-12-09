"""Explanation study, part 4 (CPU only): where do the models look, and do they take shortcuts?

1. Where does the heat go?  Share of each saved explanation map (explain.py / explain_vlm.py)
   that falls on: outside the embryo, zona (ZP), trophectoderm (TE), inner cell mass (ICM),
   blastocoel cavity (inside the embryo, none of the three). Compared with each region's area.
2. Shortcut check.  Association (Cramer's V) between each model's ICM (and TE) prediction and its own
   expansion prediction, versus the same association in the gold panel's grades.
   If a model's ICM grade follows its expansion grade far more than the panel's does, it is
   likely grading ICM from overall expansion rather than from the ICM.
3. A-rate.  Share of gradable images each model calls grade A, versus the panel.

Uses gold test images; ICM/TE analyses only where the panel graded A/B/C.
Usage:  python scripts/diagnose.py
Output: $PAHVP_IVF_ROOT/explain/{regions.csv, shortcut.csv, arate.csv}
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from skimage.morphology import convex_hull_image

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf")); EX = BASE / "explain"
G = 40; HEADS = ["EXP", "ICM", "TE"]
split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
gold = split[split.role == "test"].set_index("Image")
def norm(v):
    v = str(v).strip()
    return v[:-2] if v.endswith(".0") else v
GRADABLE = {"0", "1", "2"}

# ---------- 1. regions
S = np.load(BASE / "segment/kromp_masks.npz"); M = S["masks"]; sidx = {n: i for i, n in enumerate(S["images"])}
k = M.shape[1] // G
fill = np.stack([convex_hull_image(np.isin(m, [1, 2, 3])) if np.isin(m, [1, 2, 3]).any() else np.zeros_like(m, bool) for m in M])  # whole embryo incl. cavity; hull also works when the embryo is cut off at the image edge
REG = {"outside": ~fill, "ZP": M == 1, "TE": M == 2, "ICM": M == 3, "cavity": fill & (M == 0)}
REG = {r: m.astype(np.float32).reshape(len(M), G, k, G, k).mean((2, 4)) for r, m in REG.items()}
rows = []
for f in sorted(EX.glob("maps_*_s*.npz")):
    kind, seed = f.stem.split("_")[1], int(f.stem.split("_s")[-1])
    z = np.load(f); names = list(z["images"]); ix = np.array([sidx[n] for n in names])
    for key in z.files:
        if key == "images":
            continue
        meth, h = key.rsplit("_", 1)
        A = z[key].astype(np.float32); tot = A.sum((1, 2)) + 1e-8
        keep = np.array([h == "EXP" or norm(gold.at[n, h]) in GRADABLE for n in names])
        for r, R in REG.items():
            e = ((A * R[ix]).sum((1, 2)) / tot)[keep]; a = R[ix].mean((1, 2))[keep]
            rows.append(dict(model=kind, seed=seed, method="gradxinput" if kind == "vlm" else meth, head=h,
                             region=r, heat=e.mean(), area=a.mean()))
R_ = pd.DataFrame(rows).groupby(["model", "method", "head", "region"])[["heat", "area"]].mean().reset_index()
R_["ratio"] = R_.heat / R_.area
R_.to_csv(EX / "regions.csv", index=False)
pd.set_option("display.width", 220)
print("== Where does the heat go? share of map on each region (area share in brackets)")
piv = R_.assign(cell=R_.heat.round(2).astype(str) + " (" + R_.area.round(2).astype(str) + ")")
print(piv.pivot_table(index=["model", "method", "head"], columns="region", values="cell", aggfunc="first")
      [["ICM", "TE", "cavity", "ZP", "outside"]].to_string())

# ---------- predictions: CNNs (5 seeds) and VLM v3
def cnn_preds(suffix):
    out = []
    for s in range(5):
        p = BASE / "runs" / f"B_seed{s}{suffix}" / "preds.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, dtype=str, keep_default_na=False); d = d[d.role == "test"].copy()
        for h, kk in [("EXP", 5), ("ICM", 4), ("TE", 4)]:
            d[f"{h}_pred"] = d[[f"{h}_logit{c}" for c in range(kk)]].astype(float).values.argmax(1).astype(str)
        d["seed"] = s; out.append(d)
    return pd.concat(out) if out else None
P = {"convnext": cnn_preds(""), "cnnlstm": cnn_preds("_cnnlstm")}
v = pd.read_csv(BASE / "vlm/finetuned_Qwen2.5-VL-7B-Instruct_gold_v3_t0.0_r1.csv", dtype=str, keep_default_na=False)
v = v.rename(columns={"EXP_gold": "EXP", "ICM_gold": "ICM", "TE_gold": "TE"}); v["seed"] = 0
for h in ["ICM", "TE"]:
    v[f"{h}_pred"] = v[f"{h}_pred"].replace({"ND": "3"})
P["vlm"] = v

def cramers_v(x, y):
    """strength of association between two categorical columns (0 = none, 1 = one determines the other)"""
    t = pd.crosstab(x, y).values.astype(float)
    if min(t.shape) < 2:
        return 0.0
    n = t.sum(); e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    chi2 = ((t - e) ** 2 / np.where(e > 0, e, 1)).sum()
    return float(np.sqrt(chi2 / (n * (min(t.shape) - 1))))

# ---------- 2. shortcut + 3. A-rate
sc, ar = [], []
for kind, d in P.items():
    if d is None:
        continue
    for h in ["ICM", "TE"]:
        for s, g in d.groupby("seed"):
            g = g[g[h].map(norm).isin(GRADABLE)]
            gold_h, gold_e = g[h].map(norm), g["EXP"].map(norm)
            pred_h, pred_e = g[f"{h}_pred"].map(norm), g["EXP_pred"].map(norm)
            sc.append(dict(model=kind, seed=s, head=h,
                           V_model_grade_vs_its_exp=cramers_v(pred_e, pred_h),
                           V_gold_grade_vs_gold_exp=cramers_v(gold_e, gold_h),
                           V_model_grade_vs_gold_grade=cramers_v(gold_h, pred_h)))
            ar.append(dict(model=kind, seed=s, head=h, A_rate=(pred_h == "0").mean(), gold_A_rate=(gold_h == "0").mean(),
                           ND_on_gradable=(pred_h == "3").mean(), accuracy=(pred_h == gold_h).mean()))
SC = pd.DataFrame(sc).groupby(["model", "head"]).mean(numeric_only=True).drop(columns="seed").round(3)
AR = pd.DataFrame(ar).groupby(["model", "head"]).mean(numeric_only=True).drop(columns="seed").round(3)
SC.to_csv(EX / "shortcut.csv"); AR.to_csv(EX / "arate.csv")
print("\n== Shortcut check (Cramer's V, 0 = unrelated, 1 = fully determined)")
print("   model's grade tied to its own expansion call much more than the panel's grade is tied to the panel's")
print("   expansion -> it likely grades ICM/TE from overall expansion; last column = how well it tracks the panel")
print(SC.to_string())
print("\n== How often each model says A (gradable images only)")
print(AR.to_string())
