"""Robustness checks requested in review (CPU only, uses saved outputs).

A. Anatomy baselines for the ICM and TE maps (gradable images only, maps averaged over seeds):
   - energy share on the region, reported both as ratio of means and mean of per-image ratios
   - centre null      : a fixed Gaussian blob at the image centre (no image information)
   - embryo-centre null: a Gaussian at the centre of each embryo, scaled to its size
   - shuffle null     : each map scored against a different embryo's region mask
                        (200 random derangements; keeps realistic region positions)
B. Expansion association, restricted so the Gardner ND rule cannot drive it:
   only embryos with gold AND predicted expansion 3-5 and an A/B/C prediction.
   - Cramer's V (model ICM/TE vs its own expansion) vs the panel's V
   - conditional test: within each gold grade, does the model's grade still vary with its
     expansion call? (V averaged over strata, vs a within-stratum permutation null)
C. VLM rationale location: match rate vs 'always centre' with bootstrap CIs and paired difference.
   Location rule (prespecified): the ICM sentence is scanned for upper/top, lower/bottom, left,
   right, centre/center/central/middle; the segmented ICM centroid is binned on a 3x3 grid; a stated
   axis must match its bin; 'centre' claims the middle bin on any axis not otherwise named.

Usage:  python scripts/robust.py
Output: $PAHVP_IVF_ROOT/explain/{robust_anatomy.csv, robust_expansion.csv, robust_rationale.csv}
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from skimage.morphology import convex_hull_image

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf")); EX = BASE / "explain"
G = 40; rng = np.random.default_rng(0); NPERM = 200
pd.set_option("display.width", 220)
split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
gold = split[split.role == "test"].set_index("Image")
norm = lambda v: (str(v).strip()[:-2] if str(v).strip().endswith(".0") else str(v).strip())
GR = {"0", "1", "2"}

def boot(x, f=np.mean, n=2000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    b = [f(rng.choice(x, len(x))) for _ in range(n)]
    return f(x), np.percentile(b, 2.5), np.percentile(b, 97.5)

# ---------------- A. anatomy baselines
S = np.load(BASE / "segment/kromp_masks.npz"); M = S["masks"]; sidx = {n: i for i, n in enumerate(S["images"])}
k = M.shape[1] // G
down = lambda m: m.astype(np.float32).reshape(len(m), G, k, G, k).mean((2, 4))
REG = {"ICM": down(M == 3), "TE": down(M == 2)}
hull = np.stack([convex_hull_image(np.isin(m, [1, 2, 3])) if np.isin(m, [1, 2, 3]).any() else np.ones_like(m, bool) for m in M])
yy, xx = np.mgrid[:G, :G] + 0.5
centre = np.exp(-(((yy - G / 2) ** 2 + (xx - G / 2) ** 2) / (2 * (0.2 * G) ** 2)))
emb_c = []
for h_ in hull:
    ys, xs = np.nonzero(h_); cy, cx = ys.mean() / k, xs.mean() / k
    sd = 0.25 * np.sqrt(h_.sum()) / k
    emb_c.append(np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sd ** 2))))
emb_c = np.stack(emb_c)

maps = {}
for f in sorted(EX.glob("maps_*_s*.npz")):
    kind = f.stem.split("_")[1]; z = np.load(f); names = list(z["images"])
    for key in z.files:
        if key == "images":
            continue
        meth, h = key.rsplit("_", 1)
        if h not in REG:
            continue
        meth = "gradxinput" if kind == "vlm" else meth
        maps.setdefault((kind, meth, h), []).append((names, z[key].astype(np.float32)))

def energy(A, R):
    return (A * R).sum((1, 2)) / (A.sum((1, 2)) + 1e-8)

rowsA = []
for (kind, meth, h), lst in sorted(maps.items()):
    names = lst[0][0]
    A = np.mean([a for _, a in lst], 0)                                   # average maps over seeds
    keep = np.array([norm(gold.at[n, h]) in GR for n in names])
    names = [n for n, kp in zip(names, keep) if kp]; A = A[keep]
    ix = np.array([sidx[n] for n in names]); R = REG[h][ix]; area = R.mean((1, 2))
    e = energy(A, R)
    e_centre = energy(np.repeat(centre[None], len(R), 0), R)
    e_embc = energy(emb_c[ix], R)
    null = []
    for _ in range(NPERM):
        p = rng.permutation(len(R))
        while np.any(p == np.arange(len(R))):
            p = rng.permutation(len(R))
        null.append(energy(A, R[p]).mean())
    null = np.array(null)
    m, lo, hi = boot(e)
    rowsA.append(dict(model=kind, method=meth, head=h, n=len(e), n_seeds=len(lst),
                      energy=m, energy_lo=lo, energy_hi=hi, area=area.mean(),
                      ratio_of_means=e.mean() / area.mean(), mean_of_ratios=np.nanmean(e / np.where(area > 0, area, np.nan)),
                      centre_null=e_centre.mean(), embryo_centre_null=e_embc.mean(),
                      shuffle_null=null.mean(), shuffle_null_hi=np.percentile(null, 97.5),
                      p_vs_shuffle=(1 + (null >= e.mean()).sum()) / (1 + NPERM),
                      excess_over_embryo_centre=e.mean() - e_embc.mean()))
A_ = pd.DataFrame(rowsA); A_.to_csv(EX / "robust_anatomy.csv", index=False)
print("== A. Anatomy vs stricter baselines (energy = share of map on the graded region)")
cols = ["model", "method", "head", "n", "energy", "energy_lo", "energy_hi", "area", "ratio_of_means", "mean_of_ratios",
        "centre_null", "embryo_centre_null", "shuffle_null", "shuffle_null_hi", "p_vs_shuffle"]
print(A_[cols].round(3).to_string(index=False))

# ---------------- B. expansion association, ND rule removed
def cramers_v(x, y):
    t = pd.crosstab(x, y).values.astype(float)
    if min(t.shape) < 2:
        return np.nan
    n = t.sum(); e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    return float(np.sqrt(((t - e) ** 2 / np.where(e > 0, e, 1)).sum() / (n * (min(t.shape) - 1))))

def cnn_preds(suffix):
    out = []
    for s in range(5):
        p = BASE / "runs" / f"B_seed{s}{suffix}" / "preds.csv"
        if p.exists():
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

rowsB = []
EXP35 = {"2", "3", "4"}
for kind, d in P.items():
    if d is None:
        continue
    for h in ["ICM", "TE"]:
        vs = []
        for s, g in d.groupby("seed"):
            g = g.assign(gexp=g.EXP.map(norm), pexp=g.EXP_pred.map(norm), ggr=g[h].map(norm), pgr=g[f"{h}_pred"].map(norm))
            g = g[g.gexp.isin(EXP35) & g.pexp.isin(EXP35) & g.ggr.isin(GR) & g.pgr.isin(GR)]
            v_model, v_gold = cramers_v(g.pexp, g.pgr), cramers_v(g.gexp, g.ggr)
            strata = [(len(x), cramers_v(x.pexp, x.pgr)) for _, x in g.groupby("ggr") if len(x) >= 10]
            cond = np.nansum([n * c for n, c in strata]) / max(sum(n for n, _ in strata), 1)
            null = []
            for _ in range(NPERM):
                gg = g.copy(); gg["pexp"] = gg.groupby("ggr").pexp.transform(lambda x: rng.permutation(x.values))
                st = [(len(x), cramers_v(x.pexp, x.pgr)) for _, x in gg.groupby("ggr") if len(x) >= 10]
                null.append(np.nansum([n * c for n, c in st]) / max(sum(n for n, _ in st), 1))
            vs.append(dict(n=len(g), V_model_vs_own_exp=v_model, V_panel_vs_panel_exp=v_gold,
                           V_within_true_grade=cond, null_within=np.mean(null), null_within_hi=np.percentile(null, 97.5),
                           p_within=(1 + (np.array(null) >= cond).sum()) / (1 + NPERM),
                           V_model_vs_panel=cramers_v(g.ggr, g.pgr)))
        r = pd.DataFrame(vs).mean(); r["model"], r["head"], r["n_seeds"] = kind, h, len(vs); rowsB.append(r)
B_ = pd.DataFrame(rowsB)[["model", "head", "n_seeds", "n", "V_model_vs_own_exp", "V_panel_vs_panel_exp",
                           "V_within_true_grade", "null_within", "null_within_hi", "p_within", "V_model_vs_panel"]]
B_.to_csv(EX / "robust_expansion.csv", index=False)
print("\n== B. Expansion association, embryos with expansion 3-5 only (ND rule cannot drive it)")
print("   V_within_true_grade: does the model's grade still move with its expansion call when the panel's grade is fixed?")
print(B_.round(3).to_string(index=False))

# ---------------- C. rationale location with CIs
f = EX / "vlm_reasons.csv"
if f.exists():
    R_ = pd.read_csv(f, dtype=str, keep_default_na=False)
    R_ = R_[R_.icm_gold.isin(GR) & R_.icm_place_match.isin(["0.0", "1.0"])].copy()
    match = R_.icm_place_match.astype(float).values
    always = (R_.icm_true_place == "middle centre").astype(float).values
    diffs = [np.mean(match[i] - always[i]) for i in (rng.integers(0, len(match), len(match)) for _ in range(2000))]
    c = boot(match); a = boot(always)
    out = dict(n=len(match), match=c[0], match_lo=c[1], match_hi=c[2], always_centre=a[0], always_lo=a[1], always_hi=a[2],
               diff=match.mean() - always.mean(), diff_lo=np.percentile(diffs, 2.5), diff_hi=np.percentile(diffs, 97.5),
               share_saying_centre_only=(R_.icm_stated == "centre").mean(),
               match_excluding_centre_only=R_[R_.icm_stated != "centre"].icm_place_match.astype(float).mean())
    pd.DataFrame([out]).to_csv(EX / "robust_rationale.csv", index=False)
    print("\n== C. VLM rationale location (ICM-gradable images with a location stated)")
    print(pd.DataFrame([out]).round(3).T.to_string(header=False))
