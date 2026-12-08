"""Uncertainty and supporting statistics for the paper (patient-clustered).
- Paired bootstrap over PATIENTS (2,000 resamples) for kappa of each configuration and key differences;
  a configuration's kappa is averaged over its seeds within each resample.
- Run-level SD of kappa across seeds.
- Matched seed-0 comparison (CNN seed 0 vs VLM v3 seed 0, same training images).
- ND handling: images with a panel A/B/C grade that a model called ND.
- Second-opinion test (CNN seed 0, VLM 7B v3 seed 0): error among accepted and share of CNN errors referred,
  for VLM-CNN disagreement vs CNN-confidence referral at the same review rate, with clustered CIs.
Usage: python bootstrap_ci.py <folder with cnn_goldcv_preds.csv and finetuned_*.csv>
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd

D = Path(sys.argv[1]); NB = 2000; rng = np.random.default_rng(0)
NC = {"EXP": 5, "ICM": 4, "TE": 4}

def norm(s):
    return pd.to_numeric(s.astype(str).str.strip().replace({"ND": "3", "NA": "", "nan": "", "?": ""}), errors="coerce")

def qwk(y, p, k):
    if len(y) < 2: return np.nan
    O = np.zeros((k, k)); np.add.at(O, (y, p), 1)
    W = (np.subtract.outer(np.arange(k), np.arange(k)) ** 2) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / max((W * E).sum(), 1e-9)

def kappa(g, p, h):
    m = ~np.isnan(g); g, p = g[m].astype(int), np.nan_to_num(p[m], nan=-9).astype(int)
    if h == "EXP":
        ok = p >= 0; return qwk(g[ok], p[ok], 5)
    both = np.isin(g, [0, 1, 2]) & np.isin(p, [0, 1, 2])
    return qwk(g[both], p[both], 3)

def acc(g, p):
    m = ~np.isnan(g); return (np.nan_to_num(p[m], nan=-9) == g[m]).mean()

c = pd.read_csv(D / "cnn_goldcv_preds.csv", dtype=str, keep_default_na=False)
base = c[(c["mode"] == "silver_only") & (c.seed == "0")].set_index("Image").sort_index()
images = list(base.index); pat = base.patient.values
gold = {h: norm(base[h]).values for h in NC}
upat = np.unique(pat); rows_of = {p: np.where(pat == p)[0] for p in upat}

def cnn_runs(mode):
    out = []
    for s, d in sorted(c[c["mode"] == mode].groupby("seed"), key=lambda t: int(t[0])):
        d = d.set_index("Image").loc[images]
        L = {h: d[[f"{h}_logit{i}" for i in range(k)]].astype(float).values for h, k in NC.items()}
        out.append({h: L[h].argmax(1).astype(float) for h in NC} | {f"{h}_L": L[h] for h in NC})
    return out

def vlm_runs(tags):
    out = []
    for t in tags:
        fs = sorted(glob.glob(str(D / f"finetuned_Qwen2.5-VL-*-Instruct_gold_{t}_t0.0_r1.csv")))
        v = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in fs])
        v = v[v.repeat.astype(int) == 0].set_index("Image").reindex(images)
        out.append({h: norm(v[f"{h}_pred"]).values for h in NC})
    return out

CONF = {"CNN silver": cnn_runs("silver_only"), "CNN silver->gold": cnn_runs("silver_gold"),
        "VLM 7B silver": vlm_runs(["v3", "v3s1", "v3s2"]), "VLM 7B vision 1e-5": vlm_runs(["vl1e5s0", "vl1e5s1", "vl1e5s2"]),
        "VLM 32B silver": vlm_runs(["v3_32b"])}

boots = [np.concatenate([rows_of[p] for p in rng.choice(upat, len(upat))]) for _ in range(NB)]
full = np.arange(len(images))
def kstat(name, h, ix): return np.mean([kappa(gold[h][ix], r[h][ix], h) for r in CONF[name]])
def ci(v): return np.nanpercentile(v, [2.5, 97.5])

print(f"== {len(images)} gold images from {len(upat)} patients; bootstrap over patients, {NB} resamples\n")
out = []
for h in NC:
    for name in CONF:
        per_seed = [kappa(gold[h], r[h], h) for r in CONF[name]]
        lo, hi = ci([kstat(name, h, b) for b in boots])
        out.append(dict(what=f"{name} {h} kappa", estimate=np.mean(per_seed), seed_sd=np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan, lo=lo, hi=hi))
for h in ["ICM", "TE"]:
    for a, b_ in [("CNN silver", "VLM 7B silver"), ("CNN silver->gold", "CNN silver"), ("VLM 7B vision 1e-5", "VLM 7B silver")]:
        lo, hi = ci([kstat(a, h, b) - kstat(b_, h, b) for b in boots])
        out.append(dict(what=f"{a} minus {b_} {h} kappa", estimate=kstat(a, h, full) - kstat(b_, h, full), lo=lo, hi=hi))
R = pd.DataFrame(out); pd.set_option("display.width", 220)
print(R.round(3).to_string(index=False)); R.to_csv(D / "bootstrap_ci.csv", index=False)

# matched seed-0 comparison
cn, vl = CONF["CNN silver"][0], CONF["VLM 7B silver"][0]
print("\n== Matched seed-0 (same 975 training images)")
for h in NC:
    print(f"{h}: CNN acc {acc(gold[h], cn[h]):.3f} kappa {kappa(gold[h], cn[h], h):.3f} | VLM acc {acc(gold[h], vl[h]):.3f} kappa {kappa(gold[h], vl[h], h):.3f}")

# ND handling
print("\n== Panel A/B/C images that a model graded ND (dropped from ICM/TE kappa, counted as errors in accuracy)")
for h in ["ICM", "TE"]:
    abc = np.isin(gold[h], [0, 1, 2])
    for name in ["CNN silver", "VLM 7B silver", "VLM 32B silver"]:
        n = [int((abc & (r[h] == 3)).sum()) for r in CONF[name]]
        print(f"{h} {name}: {n} of {int(abc.sum())} per run")

# second-opinion test, seed 0
print("\n== Second opinion (CNN seed 0, VLM 7B v3 seed 0); bootstrap over patients")
def soft(L): p = np.exp(L - L.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
def referral(ix, h):
    g = gold[h][ix]; ok = ~np.isnan(g); g = g[ok].astype(int)
    cp = cn[h][ix][ok]; vp = vl[h][ix][ok]; conf = soft(cn[f"{h}_L"][ix][ok]).max(1)
    err = cp != g; dis = (vp != cp) | np.isnan(vp); cov = 1 - dis.mean()
    n_keep = int(round(cov * len(g))); keep = np.zeros(len(g), bool); keep[np.argsort(-conf)[:n_keep]] = True
    return dict(cov=cov, err_vlm=err[~dis].mean(), err_conf=err[keep].mean(),
                caught_vlm=(err & dis).sum() / max(err.sum(), 1), caught_conf=(err & ~keep).sum() / max(err.sum(), 1))
for h in ["EXP", "ICM", "TE"]:
    f = referral(full, h); bs = [referral(b, h) for b in boots]
    d_err = ci([x["err_vlm"] - x["err_conf"] for x in bs]); d_c = ci([x["caught_vlm"] - x["caught_conf"] for x in bs])
    print(f"{h}: review rate {1 - f['cov']:.2f} | error among accepted VLM-rule {f['err_vlm']:.3f} vs confidence {f['err_conf']:.3f} "
          f"(diff 95% CI {d_err[0]:+.3f} to {d_err[1]:+.3f}) | CNN errors referred VLM-rule {f['caught_vlm']:.2f} vs confidence {f['caught_conf']:.2f} "
          f"(diff CI {d_c[0]:+.2f} to {d_c[1]:+.2f})")
