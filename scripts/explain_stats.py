"""Recompute the explanation-study statistics in the paper from the released per-image files (CPU, < 1 min).

Reads results/explain/*.csv and splits/B_seed0.csv (patient IDs) and prints, with 95% patient-clustered
bootstrap intervals (2,000 resamples of patients, each drawn with all its images):
  - anatomy energy per model / map / region (maps averaged over seeds within each image)   -> Table 6
  - paired region-deletion differences (target minus equal-area control), all and shifted-only -> Table 7
  - matched 20% pixel deletion (top, bottom, random pixels, random blocks)                  -> Table 7
  - VLM rationale location: match rate, always-centre baseline, paired difference
The shuffle-null excess and Holm p-values come from results/explain/shuffle_paired.csv
(produced by scripts/shuffle_paired.py, which needs the saved heat maps).

Usage: python scripts/explain_stats.py
"""
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]; EX = R / "results/explain"
rng = np.random.default_rng(0); NB = 2000
split = pd.read_csv(R / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
PAT = dict(zip(split.Image, split.patient))

def cboot(df, col):
    rng = np.random.default_rng(0)
    d = df.assign(p=df.image.map(PAT)); g = d.groupby("p")[col].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values; k = len(s)
    b = [(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, k, k)) for _ in range(NB)]
    return f"{d[col].mean():.3f} ({np.percentile(b, 2.5):.3f} to {np.percentile(b, 97.5):.3f}); images {len(d)}, patients {d.p.nunique()}"

print("== Anatomy: energy on the graded region")
A = pd.read_csv(EX / "anatomy_per_image.csv")
for (m, me, h), g in A[A["head"].isin(["ICM", "TE"])].groupby(["model", "method", "head"]):
    per = g.groupby("image")[["energy", "pointing"]].mean().reset_index()
    print(f"{m:9s} {me:8s} {h:3s} energy {cboot(per, 'energy')} | pointing {per.pointing.mean():.2f}")

print("\n== Shuffle-null excess (paired) and Holm p, from shuffle_paired.csv")
print(pd.read_csv(EX / "shuffle_paired.csv").round(3).to_string(index=False))

print("\n== Region deletion: target minus equal-area control (blur fill)")
D = pd.read_csv(EX / "deletion2_region.csv"); D["fam"] = D.model.str.replace(r"_s\d", "", regex=True)
for (fm, h), g in D.groupby(["fam", "head"]):
    for lab, gg in [("all controls", g), ("shifted only", g[g.control == "shifted"])]:
        per = gg.groupby("image")[["drop_target_blur", "drop_control_blur"]].mean().reset_index()
        per["d"] = per.drop_target_blur - per.drop_control_blur
        print(f"{fm:9s} {h:3s} {lab:13s} target {per.drop_target_blur.mean():.2f} control {per.drop_control_blur.mean():.2f} diff {cboot(per, 'd')}")

print("\n== Matched 20% pixel deletion")
M = pd.read_csv(EX / "deletion2_maps.csv"); M["fam"] = M.model.str.replace(r"_s\d", "", regex=True)
for (fm, h), g in M.groupby(["fam", "head"]):
    per = g.groupby("image")[["drop_top", "drop_bottom", "drop_random", "drop_blocks"]].mean().reset_index()
    print(f"{fm:9s} {h:3s} top {per.drop_top.mean():.2f} bottom {per.drop_bottom.mean():.2f} "
          f"random {per.drop_random.mean():.2f} blocks {per.drop_blocks.mean():.2f}")

print("\n== VLM rationale location (base model, adapter disabled, told the grade)")
V = pd.read_csv(EX / "vlm_reasons.csv", dtype=str, keep_default_na=False)
V = V[V.icm_gold.isin(["0", "1", "2"]) & V.icm_place_match.isin(["0.0", "1.0"])].copy()
V["image"] = V[V.columns[0]] if "image" not in V.columns else V["image"]
V["m"] = V.icm_place_match.astype(float); V["a"] = (V.icm_true_place == "middle centre").astype(float); V["d"] = V.m - V.a
print("match", cboot(V, "m")); print("always centre", cboot(V, "a")); print("difference", cboot(V, "d"))
