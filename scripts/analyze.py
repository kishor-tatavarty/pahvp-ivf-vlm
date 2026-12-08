"""PAHVP-IVF step 4: calibration, confident errors, Gardner-rule catches, risk-coverage.
Reads runs/*/preds.csv (logits for val/calib/test). Temperature fitted on calib only.
"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd

root = Path(sys.argv[1])
HEADS = {"EXP": 5, "ICM": 4, "TE": 4}

def lab(v, k):
    v = str(v).strip()
    if v == "ND": return 3
    try: x = int(float(v))
    except ValueError: return -1
    return x if 0 <= x < k else -1

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def fit_T(z, y):
    best, bt = 1e9, 1.0
    for t in np.linspace(0.3, 5, 95):
        p = softmax(z / t); nll = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
        if nll < best: best, bt = nll, t
    return bt

def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1); e = 0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e

def aurc(conf, correct):
    o = np.argsort(-conf); err = 1 - correct[o]
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))

rows = []
for d in sorted((root / "runs").iterdir()):
    arm, seed = re.match(r"(\w)_seed(\d)", d.name).groups()
    df = pd.read_csv(d / "preds.csv", dtype=str, keep_default_na=False)
    P, Y = {}, {}
    for h, k in HEADS.items():
        cols = [f"{h}_logit{c}" for c in range(k)]
        cal = df[df.role == "calib"]; te = df[df.role == "test"]
        zc, yc = cal[cols].astype(float).values, np.array([lab(v, k) for v in cal[h]])
        zt, yt = te[cols].astype(float).values, np.array([lab(v, k) for v in te[h]])
        T = fit_T(zc[yc >= 0], yc[yc >= 0])
        P[h] = softmax(zt / T); Y[h] = yt
        m = yt >= 0
        pr, pt = softmax(zt)[m], P[h][m]; y = yt[m]
        correct = (pt.argmax(1) == y).astype(float)
        conf = pt.max(1)
        rows.append(dict(arm=arm, seed=int(seed), head=h, T=T, acc=correct.mean(),
            ece_raw=ece(pr, y), ece_cal=ece(pt, y),
            mean_conf=conf.mean(),
            err=int((1 - correct).sum()),
            conf_err90=int(((conf >= 0.9) & (correct == 0)).sum()),
            share_err_conf90=float(((conf >= 0.9) & (correct == 0)).sum() / max((1 - correct).sum(), 1)),
            aurc=aurc(conf, correct)))
    # Gardner consistency on test predictions
    te = df[df.role == "test"]
    pe, pi, pt_ = P["EXP"].argmax(1), P["ICM"].argmax(1), P["TE"].argmax(1)
    early = pe <= 1
    viol = (early & ((pi != 3) | (pt_ != 3))) | (~early & ((pi == 3) | (pt_ == 3)))
    yi, yt2, ye = Y["ICM"], Y["TE"], Y["EXP"]
    icm_err = (yi >= 0) & (pi != yi); te_err = (yt2 >= 0) & (pt_ != yt2)
    ci, ct = P["ICM"].max(1), P["TE"].max(1)
    conf_err = (icm_err & (ci >= 0.9)) | (te_err & (ct >= 0.9))
    any_err = icm_err | te_err | ((ye >= 0) & (pe != ye))
    na_any = np.array([(str(a) == "NA") or (str(b) == "NA") or (str(c) == "NA") for a, b, c in zip(te.EXP, te.ICM, te.TE)])
    rows.append(dict(arm=arm, seed=int(seed), head="RULE",
        violations=int(viol.sum()),
        viol_with_error=int((viol & any_err).sum()),
        precision_viol=float((viol & any_err).sum() / max(viol.sum(), 1)),
        conf90_icmte_errors=int(conf_err.sum()),
        conf90_errors_caught_by_rule=int((conf_err & viol).sum()),
        na_images=int(na_any.sum()),
        na_shown_conf90=int((na_any & (P["EXP"].max(1) >= 0.9)).sum())))

R = pd.DataFrame(rows)
R.to_csv(root / "analysis_runs.csv", index=False)
H = R[R["head"] != "RULE"]
num = ["acc", "T", "ece_raw", "ece_cal", "mean_conf", "err", "conf_err90", "share_err_conf90", "aurc"]
print("== PER HEAD (mean over 5 seeds; sd in brackets)")
g = H.groupby(["head", "arm"])[num]
out = g.mean().round(3).astype(str) + " (" + g.std().round(3).astype(str) + ")"
print(out.to_string())
print("\n== GARDNER CONSISTENCY RULE (test, mean over seeds)")
Rr = R[R["head"] == "RULE"]
print(Rr.groupby("arm")[["violations", "viol_with_error", "precision_viol", "conf90_icmte_errors",
                          "conf90_errors_caught_by_rule", "na_images", "na_shown_conf90"]].mean().round(2).to_string())
