"""Split the 300 gold images into 5 patient-grouped folds (same folds for CNN and VLM).
Output: /workspace/pahvp-ivf/splits/gold_folds.csv  (Image, patient, fold)
"""
import os
import random
from pathlib import Path
import pandas as pd

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
out = BASE / "splits/gold_folds.csv"
if out.exists():
    print("exists:", out); raise SystemExit
d = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
g = d[d.role == "test"][["Image", "patient"]].reset_index(drop=True)
pats = sorted(g.patient.unique()); random.Random(0).shuffle(pats)
size = g.patient.value_counts()
load, fold = [0] * 5, {}
for p in sorted(pats, key=lambda p: -size[p]):          # biggest patients first, into the emptiest fold
    k = load.index(min(load)); fold[p] = k; load[k] += size[p]
g["fold"] = g.patient.map(fold)
g.to_csv(out, index=False)
print("gold folds (images):", g.fold.value_counts().sort_index().to_dict())
