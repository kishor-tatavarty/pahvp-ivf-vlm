"""PAHVP-IVF step 2: build leakage-experiment splits.

Test set is FIXED (300 gold images). Only training data changes:
  A  leaky        : all silver images (official split, as prior work)
  B  clean        : silver minus images of patients who also appear in test
  C  size-matched : same size as B, but keeps ALL leaked-patient images
                    (fills the rest with random clean images) -> isolates
                    leakage from training-set size. One C per seed.
Inside every arm, train/val/calib are split BY PATIENT (70/15/15), so the
only leakage in the design is the deliberate train<->test overlap in A and C.

Usage: python make_splits.py [data_dir] [n_seeds]
Output: /workspace/pahvp-ivf/splits/{A,B,C}_seed{k}.csv + split_report.txt
"""
import os
import sys, re
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"), "data/kromp"))
n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
out = root.parent.parent / "splits"
out.mkdir(exist_ok=True)
rep = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); rep.append(s)

def pid(img):
    m = re.match(r"^0*(\d+)_0*(\d+)\.png$", str(img).strip())
    return m.group(1) if m else None

# ---------- load ----------
tr = pd.read_csv(root / "Gardner_train_silver.csv", sep=";", dtype=str)
tr = tr.rename(columns={"EXP_silver": "EXP", "ICM_silver": "ICM", "TE_silver": "TE"})
tr["patient"] = tr["Image"].map(pid)

te = pd.read_excel(root / "Gardner_test_gold.xlsx", dtype=str, keep_default_na=False)
te = te.loc[:, ~te.columns.str.startswith("Unnamed")]
te = te.rename(columns={"EXP_gold": "EXP", "ICM_gold": "ICM", "TE_gold": "TE"})
te["patient"] = te["Image"].map(pid)
te["role"] = "test"

assert tr["patient"].notna().all() and te["patient"].notna().all(), "unparseable file names"
test_patients = set(te["patient"])
tr["leaked"] = tr["patient"].isin(test_patients)

leaked = tr[tr.leaked]
clean = tr[~tr.leaked]
log("== POOL")
log(f"silver images: {len(tr)} | patients: {tr.patient.nunique()}")
log(f"test images: {len(te)} | patients: {len(test_patients)}")
log(f"leaked silver images (patient also in test): {len(leaked)} from {leaked.patient.nunique()} patients")
log(f"clean silver images: {len(clean)} from {clean.patient.nunique()} patients")

# ---------- helpers ----------
def assign_roles(df, seed, frac=(0.70, 0.15, 0.15)):
    """split df into train/val/calib by patient"""
    rng = np.random.default_rng(seed)
    pats = np.array(sorted(df.patient.unique()))
    rng.shuffle(pats)
    n = len(pats)
    n_tr, n_va = int(round(frac[0] * n)), int(round(frac[1] * n))
    role = {p: "train" for p in pats[:n_tr]}
    role.update({p: "val" for p in pats[n_tr:n_tr + n_va]})
    role.update({p: "calib" for p in pats[n_tr + n_va:]})
    df = df.copy()
    df["role"] = df.patient.map(role)
    return df

def sample_by_patient(df, n_target, seed):
    """add whole patients at random until ~n_target images (keeps patient groups intact)"""
    rng = np.random.default_rng(seed)
    pats = np.array(sorted(df.patient.unique()))
    rng.shuffle(pats)
    sizes = df.groupby("patient").size()
    keep, total = [], 0
    for p in pats:
        if total >= n_target:
            break
        keep.append(p); total += sizes[p]
    return df[df.patient.isin(keep)]

def class_dist(df):
    return {c: df[c].value_counts().sort_index().to_dict() for c in ["EXP", "ICM", "TE"]}

def save(name, df_train_pool, seed):
    d = assign_roles(df_train_pool, seed)
    full = pd.concat([d, te], ignore_index=True)
    cols = ["Image", "patient", "role", "EXP", "ICM", "TE", "leaked"] + \
           [c for c in te.columns if "Agreement" in c]
    full = full.reindex(columns=cols)
    full.to_csv(out / f"{name}_seed{seed}.csv", index=False)
    pool = d
    # sanity: no patient in two roles inside the training pool
    multi = pool.groupby("patient").role.nunique()
    assert (multi == 1).all(), f"{name}: patient spans roles"
    leak_test = len(set(pool.patient) & test_patients)
    log(f"{name}_seed{seed}: images={len(pool)} "
        f"(train={sum(pool.role=='train')}, val={sum(pool.role=='val')}, calib={sum(pool.role=='calib')}) "
        f"| leaked images={int(pool.leaked.sum())} | patients shared with test={leak_test}")
    return pool

# ---------- build arms ----------
log("\n== ARMS")
n_B = len(clean)
if len(leaked) > n_B:
    log(f"WARNING: leaked ({len(leaked)}) > clean ({n_B}); arm C will be leaked-only subset")

for s in range(n_seeds):
    A = save("A", tr, s)                          # leaky, full size
    B = save("B", clean, s)                       # clean
    if len(leaked) >= n_B:
        poolC = sample_by_patient(leaked, n_B, 1000 + s)
    else:
        fill = sample_by_patient(clean, n_B - len(leaked), 1000 + s)
        poolC = pd.concat([leaked, fill])
    C = save("C", poolC, s)                       # size-matched leaky

log("\n== CLASS DISTRIBUTION (seed 0 pools)")
for name in ["A", "B", "C"]:
    d = pd.read_csv(out / f"{name}_seed0.csv", dtype=str)
    log(name, class_dist(d[d.role != "test"]))
log("TEST", class_dist(te))

(out / "split_report.txt").write_text("\n".join(rep))
print("\nSaved to", out)
