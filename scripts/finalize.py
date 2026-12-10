"""Final CPU step for the merged paper (no GPU, no torch).

1. Accuracy and quadratic-weighted kappa per criterion for the CNN-LSTM (and the ConvNeXt CNN as
   a check against the paper's Table 3), mean +- SD over the five arm-B seeds.
2. Figure: three randomly chosen ICM-gradable gold embryos (fixed seed) with the segmented ICM
   outlined, and the ICM-head maps of the CNN (Grad-CAM), the CNN-LSTM (LIME) and the VLM
   (gradient x input), all seed 0.
3. release_explain.zip with every CSV result of the explanation study, the CNN-LSTM run
   predictions/metrics and the figure, for the GitHub repository.

Usage:  pip install pandas matplotlib pillow
        python scripts/finalize.py
"""
import os, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf")); EX = BASE / "explain"
def norm(v):
    v = str(v).strip()
    v = v[:-2] if v.endswith(".0") else v
    return "3" if v.upper() == "ND" else ("" if v.upper() == "NA" else v)

def qwk(y, p, K):
    y, p = np.asarray(y, int), np.asarray(p, int)
    O = np.zeros((K, K))
    for a, b in zip(y, p):
        O[a, b] += 1
    w = np.array([[(i - j) ** 2 for j in range(K)] for i in range(K)]) / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    return 1 - (w * O).sum() / max((w * E).sum(), 1e-9)

# ---------- 1. accuracy and kappa
rows = []
for kind, suf in [("convnext", ""), ("cnnlstm", "_cnnlstm")]:
    for s in range(5):
        f = BASE / "runs" / f"B_seed{s}{suf}" / "preds.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, dtype=str, keep_default_na=False); d = d[d.role == "test"]
        r = dict(model=kind, seed=s)
        for h, k in [("EXP", 5), ("ICM", 4), ("TE", 4)]:
            pred = d[[f"{h}_logit{c}" for c in range(k)]].astype(float).values.argmax(1).astype(str)
            gold = d[h].map(norm).values
            ok = gold != ""
            r[f"{h}_acc"] = float((pred[ok] == gold[ok]).mean())
            if h == "EXP":
                r[f"{h}_k"] = qwk(gold[ok].astype(int), pred[ok].astype(int), 5)
            else:
                both = ok & np.isin(gold, ["0", "1", "2"]) & np.isin(pred, ["0", "1", "2"])
                r[f"{h}_k"] = qwk(gold[both].astype(int), pred[both].astype(int), 3)
        rows.append(r)
D = pd.DataFrame(rows)
print("== Accuracy and quadratic-weighted kappa on the 300 gold images (mean +- SD over seeds)")
for kind, g in D.groupby("model"):
    cells = [f"{g[c].mean():.3f}$\\pm${g[c].std():.3f}" for c in ["EXP_acc", "ICM_acc", "TE_acc", "EXP_k", "ICM_k", "TE_k"]]
    print(f"{kind} (n={len(g)}): " + " & ".join(cells))
D.to_csv(EX / "cnn_kappa_by_seed.csv", index=False)

# ---------- 2. figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps

S = np.load(BASE / "segment/kromp_masks.npz"); masks = dict(zip(S["images"], S["masks"]))
split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
gold = split[split.role == "test"].set_index("Image")
maps = {}
for kind, key in [("convnext", "gradcam_ICM"), ("cnnlstm", "lime_ICM"), ("vlm", "gradcam_ICM")]:
    z = np.load(EX / f"maps_{kind}_s0.npz"); maps[kind] = dict(zip(z["images"], z[key].astype(np.float32)))
cand = [n for n in gold.index if norm(gold.at[n, "ICM"]) in {"0", "1", "2"} and n in maps["vlm"]
        and 0.05 < (masks[n] == 3).mean() < 0.20]
rng = np.random.default_rng(7); pick = list(rng.choice(sorted(cand), 3, replace=False))
titles = ["Image, segmented ICM", "CNN: Grad-CAM", "CNN-LSTM: LIME", "VLM: grad x input"]
fig, ax = plt.subplots(3, 4, figsize=(9.6, 7.4))
cmap = colormaps["inferno"]
for r, n in enumerate(pick):
    img = np.asarray(Image.open(BASE / "data/kromp/Images" / n).convert("L").resize((320, 320)), np.float32) / 255
    icm = masks[n] == 3
    for c in range(4):
        a = ax[r, c]; a.imshow(img, cmap="gray", vmin=0, vmax=1)
        if c > 0:
            m = maps[["convnext", "cnnlstm", "vlm"][c - 1]][n]
            up = np.asarray(Image.fromarray(m).resize((320, 320), Image.BILINEAR))
            a.imshow(up, cmap=cmap, alpha=0.55, vmin=0, vmax=1)
        a.contour(icm.astype(float), levels=[0.5], colors=["#39d353"], linewidths=1.4)
        a.set_xticks([]); a.set_yticks([])
        if r == 0:
            a.set_title(titles[c], fontsize=10)
    g = {"0": "A", "1": "B", "2": "C"}[norm(gold.at[n, "ICM"])]
    ax[r, 0].set_ylabel(f"Panel ICM {g}", fontsize=9)
plt.tight_layout()
for ext in ["pdf", "png"]:
    plt.savefig(EX / f"fig_heatmaps.{ext}", dpi=200, bbox_inches="tight")
print("figure:", EX / "fig_heatmaps.pdf", "embryos:", pick)

# ---------- 3. release zip
out = BASE / "release_explain.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(EX.glob("*.csv")):
        zf.write(p, f"results/explain/{p.name}")
    for p in sorted((BASE / "segment").glob("*.csv")):
        zf.write(p, f"results/segment/{p.name}")
    for p in sorted((BASE / "runs").glob("B_seed*_cnnlstm/*")):
        if p.suffix in {".csv", ".json"}:
            zf.write(p, f"results/cnn_runs/{p.parent.name}/{p.name}")
    for ext in ["pdf", "png"]:
        zf.write(EX / f"fig_heatmaps.{ext}", f"paper/fig_heatmaps.{ext}")
print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")
