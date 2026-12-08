"""Does VLM-CNN disagreement catch CNN errors better than cheaper options?
Usage: python disagree.py <cnn_runs_dir> <vlm_csv> [<vlm_csv2> ...]
Compares, on the 300 gold test images, per head (EXP/ICM/TE):
  - VLM vs CNN disagreement   (the VLM as second opinion)
  - CNN vs CNN disagreement   (another seed: cheap second opinion)
  - CNN confidence threshold  (no second model at all), at the SAME coverage
Primary CNN = B_seed0 (clean arm).
"""
import sys, numpy as np, pandas as pd
from pathlib import Path

runs = Path(sys.argv[1]); vlm_files = sys.argv[2:]
NC = {"EXP": 5, "ICM": 4, "TE": 4}

def norm(s):
    s = s.astype(str).str.strip().replace({"ND": "3", "nan": "", "NA": ""})
    return pd.to_numeric(s, errors="coerce")

def cnn(seed):
    d = pd.read_csv(runs / f"B_seed{seed}/preds.csv", dtype=str, keep_default_na=False)
    d = d[d.role == "test"].set_index("Image")
    out = {}
    for h, k in NC.items():
        L = d[[f"{h}_logit{i}" for i in range(k)]].astype(float).values
        p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        out[h] = pd.DataFrame({"pred": p.argmax(1), "conf": p.max(1), "gold": norm(d[h])}, index=d.index)
    return out

def vlm(f):
    v = pd.read_csv(f, dtype=str, keep_default_na=False)
    v = v[v.repeat.astype(int) == 0].set_index("Image")
    return {h: norm(v[f"{h}_pred"]) for h in NC}

def flag_stats(c, flag):
    """flag=True -> sent to human review. Accepted = not flagged."""
    err = c.pred != c.gold
    acc = ~flag
    return dict(coverage=acc.mean(), err_accepted=err[acc].mean(),
                caught=(err & flag).sum() / max(err.sum(), 1), flagged=int(flag.sum()))

def conf_at(c, coverage):
    n = int(round(coverage * len(c)))
    keep = c.conf.rank(ascending=False, method="first") <= n
    return ~keep

C0 = cnn(0); others = [cnn(s) for s in range(1, 5)]
V = {Path(f).stem.replace("finetuned_", "").split("_gold")[0] + "|" + Path(f).stem.split("_gold_")[-1]: vlm(f) for f in vlm_files}

rows = []
for h in NC:
    c = C0[h].dropna(subset=["gold"]).copy(); c["gold"] = c.gold.astype(int)
    base_err = (c.pred != c.gold).mean()
    rows.append(dict(head=h, method="CNN alone", coverage=1.0, err_accepted=base_err, caught=0.0, flagged=0))
    # CNN vs CNN (average over 4 other seeds)
    S = [flag_stats(c, c.pred != o[h].pred.reindex(c.index)) for o in others]
    cc = {k: np.mean([s[k] for s in S]) for k in S[0]}
    rows.append(dict(head=h, method="CNN-CNN disagree", **cc))
    rows.append(dict(head=h, method="  conf @ same cov", **flag_stats(c, conf_at(c, cc["coverage"]))))
    for name, vv in V.items():
        vp = vv[h].reindex(c.index)
        dis = (vp != c.pred) | vp.isna()
        s = flag_stats(c, dis)
        # how good is the VLM where they disagree / oracle
        d_idx = dis & vp.notna()
        vlm_right = (vp[d_idx] == c.gold[d_idx]).mean() if d_idx.any() else np.nan
        cnn_right = (c.pred[d_idx] == c.gold[d_idx]).mean() if d_idx.any() else np.nan
        oracle = ((c.pred == c.gold) | (vp == c.gold)).mean()
        rows.append(dict(head=h, method=f"VLM-CNN disagree [{name}]", **s,
                         cnn_acc_when_disagree=cnn_right, vlm_acc_when_disagree=vlm_right,
                         cnn_acc_when_agree=(c.pred[~dis] == c.gold[~dis]).mean(), oracle_acc=oracle))
        rows.append(dict(head=h, method="  conf @ same cov", **flag_stats(c, conf_at(c, s["coverage"]))))

R = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(R.round(3).to_string(index=False))
R.to_csv("disagree_results.csv", index=False)
print("\nRead: lower err_accepted at the same coverage = better referral. 'caught' = share of CNN errors sent to review.")
