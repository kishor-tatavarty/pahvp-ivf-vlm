"""Explanation study, part 2: do the heat maps land on the structure being graded?

Combines the saved explanation maps (explain.py, 40x40) with the predicted region masks
(segment.py, 320x320 -> 40x40 area fractions) for the 300 gold test images.

Only images the gold panel graded A/B/C for that head are used (ND / NA excluded).
Target region per head:  ICM head -> ICM,  TE head -> TE,  EXP head -> whole embryo (convex hull of ZP+TE+ICM, i.e. including the blastocoel).
Per image, head and method:
  energy    = share of the map's total weight that falls inside the target region
  area      = share of the image the region occupies (what a uniform/random map would get)
  enrich    = energy / area   (1 = no better than random; >1 = concentrated on the region)
  pointing  = 1 if the map's peak lies in the region
  cross     = energy that falls in the OTHER graded region (ICM head on TE and vice versa)
Summaries: mean with a 95% bootstrap CI over images, per model, method and head;
and seed-to-seed stability of each model's maps (mean Spearman correlation between seeds).

Usage:  python scripts/anatomy.py   (the VLM map, from explain_vlm.py, is grad x input stored as "gradcam")
Output: $PAHVP_IVF_ROOT/explain/anatomy_per_image.csv, anatomy_summary.csv, stability.csv
"""
import os, argparse
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="convnext,cnnlstm,vlm")
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
EX, SEG = BASE / "explain", BASE / "segment"
G = 40
HEADS = ["EXP", "ICM", "TE"]

S = np.load(SEG / "kromp_masks.npz"); seg_names = list(S["images"]); M = S["masks"]
k = M.shape[1] // G
def frac(cls):                                   # N x 40 x 40 share of each cell in the class set
    m = np.isin(M, cls).astype(np.float32)
    return m.reshape(len(m), G, k, G, k).mean((2, 4))
from skimage.morphology import convex_hull_image
def embryo_frac():                               # whole embryo = ZP+TE+ICM with the enclosed blastocoel filled in
    m = np.stack([convex_hull_image(np.isin(x, [1, 2, 3])) if np.isin(x, [1, 2, 3]).any() else np.zeros_like(x, bool) for x in M]).astype(np.float32)
    return m.reshape(len(m), G, k, G, k).mean((2, 4))
REG = {"ICM": frac([3]), "TE": frac([2]), "EXP": embryo_frac()}
OTHER = {"ICM": REG["TE"], "TE": REG["ICM"]}
seg_idx = {n: i for i, n in enumerate(seg_names)}
# ICM and TE are only meaningful where the gold panel could grade them (A/B/C = 0/1/2; ND = 3, NA = blank).
# On early/compact embryos the panel says ND and the segmentation is unreliable too, so those are excluded.
split = pd.read_csv(BASE / "splits" / "B_seed0.csv", dtype=str, keep_default_na=False)
gold = split[split.role == "test"].set_index("Image")
def gradable(n, h):
    if h == "EXP":
        return True
    v = str(gold.at[n, h]).strip()
    return v in {"0", "1", "2", "0.0", "1.0", "2.0"}

def boot_ci(x, rng):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    b = rng.choice(x, (args.boot, len(x))).mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])

rows, maps_by = [], {}
for kind in args.models.split(","):
    for seed in [int(s) for s in args.seeds.split(",")]:
        f = EX / f"maps_{kind}_s{seed}.npz"
        if not f.exists():
            if not (kind == "vlm" and seed > 0):
                print("missing", f)
            continue
        z = np.load(f); names = list(z["images"]); ix = np.array([seg_idx[n] for n in names])
        for meth in ["gradcam", "lime"]:
            if f"{meth}_EXP" not in z.files:
                continue
            for h in HEADS:
                A = z[f"{meth}_{h}"].astype(np.float32)                 # N x 40 x 40
                maps_by[(kind, meth, h, seed)] = (names, A)
                R = REG[h][ix]
                tot = A.sum((1, 2)) + 1e-8
                energy = (A * R).sum((1, 2)) / tot
                area = R.mean((1, 2))
                peak = A.reshape(len(A), -1).argmax(1)
                pointing = R.reshape(len(R), -1)[np.arange(len(R)), peak] > 0.5
                cross = (A * OTHER[h][ix]).sum((1, 2)) / tot if h in OTHER else np.full(len(A), np.nan)
                for i, n in enumerate(names):
                    if not gradable(n, h):
                        continue
                    rows.append(dict(image=n, model=kind, seed=seed, method=meth, head=h,
                                     energy=energy[i], area=area[i],
                                     enrich=energy[i] / area[i] if area[i] > 0 else np.nan,
                                     pointing=float(pointing[i]), cross=cross[i]))

D = pd.DataFrame(rows); D.to_csv(EX / "anatomy_per_image.csv", index=False)
rng = np.random.default_rng(0); out = []
for (kind, meth, h), g in D.groupby(["model", "method", "head"]):
    per_img = g.groupby("image")[["energy", "area", "enrich", "pointing", "cross"]].mean()   # average over seeds first
    r = dict(model=kind, method=meth, head=h, n_images=len(per_img), n_seeds=g.seed.nunique())
    for c in ["energy", "area", "enrich", "pointing", "cross"]:
        m, lo, hi = boot_ci(per_img[c], rng); r[c] = m; r[c + "_lo"] = lo; r[c + "_hi"] = hi
    out.append(r)
O = pd.DataFrame(out); O.to_csv(EX / "anatomy_summary.csv", index=False)

# seed-to-seed stability: Spearman correlation of the same image's map across seed pairs
def spearman(a, b):
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return np.corrcoef(ra, rb)[0, 1]
stab = []
for kind in args.models.split(","):
    for meth in ["gradcam", "lime"]:
        for h in HEADS:
            seeds = sorted(s for (k_, m_, h_, s) in maps_by if (k_, m_, h_) == (kind, meth, h))
            cs = []
            for a in range(len(seeds)):
                for b in range(a + 1, len(seeds)):
                    na, A = maps_by[(kind, meth, h, seeds[a])]; nb, B = maps_by[(kind, meth, h, seeds[b])]
                    assert na == nb
                    cs += [spearman(A[i].ravel(), B[i].ravel()) for i in range(len(A))]
            if cs:
                stab.append(dict(model=kind, method=meth, head=h, mean_spearman=float(np.nanmean(cs)), pairs=len(cs)))
pd.DataFrame(stab).to_csv(EX / "stability.csv", index=False)

pd.set_option("display.width", 200)
f = lambda c: O[c].round(2).astype(str) + " [" + O[c + "_lo"].round(2).astype(str) + ", " + O[c + "_hi"].round(2).astype(str) + "]"
show = O[["model", "method", "head"]].assign(area=O.area.round(2), energy=f("energy"), enrich=f("enrich"),
                                              pointing=f("pointing"), cross=O.cross.round(2))
print("== Do the maps land on the graded structure? (enrich 1 = random; higher = more focused)")
print(show.to_string(index=False))
print("\n== Seed-to-seed stability of maps (Spearman, 1 = identical)")
print(pd.DataFrame(stab).round(3).to_string(index=False))
