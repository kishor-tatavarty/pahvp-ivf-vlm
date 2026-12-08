"""PAHVP-IVF step 1: data audit for the Kromp blastocyst dataset.
Usage: python audit.py /workspace/pahvp-ivf/data/kromp
Writes audit/ folder with report + clean clinical CSV + image index.
"""
import sys, re, os
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"), "data/kromp"))
out = root.parent.parent / "audit"
out.mkdir(exist_ok=True)
lines = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)

def read_csv(name):
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(root / name, sep=";", encoding=enc, dtype=str)
        except UnicodeDecodeError:
            continue

def norm_id(img):
    """'187_1.png' and '0187_01.png' -> ('187','1'); None if not parseable."""
    m = re.match(r"^0*(\d+)_0*(\d+)\.png$", str(img).strip())
    return (m.group(1), m.group(2)) if m else (None, None)

# ---------- images ----------
imgs = sorted(p.name for p in (root / "Images").glob("*.png"))
idx = pd.DataFrame({"Image": imgs})
idx[["patient", "embryo"]] = idx["Image"].apply(lambda s: pd.Series(norm_id(s)))
log("== IMAGES")
log("images:", len(idx), "| unparseable names:", idx["patient"].isna().sum())
log("unique patients:", idx["patient"].nunique())
log("images per patient (describe):", idx.groupby("patient").size().describe().round(2).to_dict())
dup_norm = idx.duplicated(["patient", "embryo"], keep=False)
log("same patient+embryo with different file names:", int(dup_norm.sum()))
if dup_norm.any():
    log(idx[dup_norm].sort_values(["patient", "embryo"]).head(20).to_string())

# ---------- train silver ----------
tr = read_csv("Gardner_train_silver.csv")
log("\n== TRAIN SILVER rows:", len(tr), "cols:", list(tr.columns))
for c in ["EXP_silver", "ICM_silver", "TE_silver"]:
    log(c, tr[c].value_counts(dropna=False).sort_index().to_dict())

# ---------- test gold (xlsx) ----------
log("\n== TEST GOLD")
try:
    te = pd.read_excel(root / "Gardner_test_gold.xlsx", dtype=str)
    log("rows:", len(te), "cols:", list(te.columns))
    log(te.head(3).to_string())
    for c in te.columns[1:4]:
        log(c, te[c].value_counts(dropna=False).to_dict())
except Exception as e:
    log("xlsx read failed:", e, "-> pip install openpyxl")
    te = pd.read_csv(root / "Gardner_test_gold_onlyGardnerScores.csv", sep=";", header=None,
                     skip_blank_lines=True, dtype=str).iloc[:, :4]
    te.columns = ["Image", "EXP_gold", "ICM_gold", "TE_gold"]
    log("fallback csv rows:", len(te))
img_col = te.columns[0]

# ---------- coverage + leakage ----------
log("\n== COVERAGE / LEAKAGE")
s_img, t_img, all_img = set(tr["Image"]), set(te[img_col]), set(imgs)
log("train images missing on disk:", len(s_img - all_img))
log("test images missing on disk:", len(t_img - all_img))
log("images in both train and test:", len(s_img & t_img))
log("images in neither:", len(all_img - s_img - t_img))
pid = lambda S: {norm_id(x)[0] for x in S} - {None}
p_tr, p_te = pid(s_img), pid(t_img)
log("train patients:", len(p_tr), "| test patients:", len(p_te),
    "| patients in BOTH (leakage):", len(p_tr & p_te))

# ---------- clinical ----------
cl = read_csv("Clincial_annotations.csv")
log("\n== CLINICAL rows:", len(cl), "cols:", list(cl.columns))
d = cl["Image"].duplicated(keep=False)
log("duplicate Image rows:", int(d.sum()))
if d.any():
    log(cl[d].sort_values("Image").to_string())
log("clinical images missing on disk:", len(set(cl["Image"]) - all_img))

# AMH repair: Excel turned decimals into dates
MON = {"jan": 1, "jän": 1, "j�n": 1, "feb": 2, "mar": 3, "mär": 3, "m�r": 3, "apr": 4,
       "mai": 5, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "okt": 10, "oct": 10,
       "nov": 11, "dez": 12, "dec": 12}
def fix_amh(v):
    """returns (value, status) status in OK / REPAIRED / UNKNOWN / OUT_OF_RANGE"""
    if v is None or (isinstance(v, float)) or str(v).strip() in ("", "nan"):
        return None, "UNKNOWN"
    s = str(v).strip().replace(",", ".")
    try:
        x = float(s); st = "OK"
    except ValueError:
        m1 = re.match(r"^(\d+)\.(\D+)$", s)        # '10.Sep' -> 10.9
        m2 = re.match(r"^(\D+)\.(\d+)$", s)        # 'Jän.26' -> 1.26
        try:
            if m1:
                x = float(f"{m1.group(1)}.{MON[m1.group(2).lower()[:3]]}")
            elif m2:
                x = float(f"{MON[m2.group(1).lower()[:3]]}.{m2.group(2)}")
            else:
                return None, "UNKNOWN"
        except KeyError:
            return None, "UNKNOWN"
        st = "REPAIRED"
    if not (0.08 <= x <= 19.4):
        return x, "OUT_OF_RANGE"
    return x, st

res = cl["AMH"].apply(fix_amh)
cl["AMH_raw"] = cl["AMH"]
cl["AMH"] = [r[0] for r in res]
cl["AMH_status"] = [r[1] for r in res]
log("AMH status:", cl["AMH_status"].value_counts().to_dict())
log("repaired examples:\n" + cl.loc[cl.AMH_status == "REPAIRED", ["Image", "AMH_raw", "AMH"]].head(10).to_string())

for c, lo, hi in [("Age", 20, 45), ("Endo", 4, 20), ("COC", 2, 26), ("MII", 1, 22)]:
    x = pd.to_numeric(cl[c], errors="coerce")
    log(f"{c}: non-numeric={x.isna().sum()} out_of_range={((x < lo) | (x > hi)).sum()}")
log("MII > COC (impossible):", int((pd.to_numeric(cl.MII, errors='coerce') > pd.to_numeric(cl.COC, errors='coerce')).sum()))
for c in ["Fond", "d", "SS", "HA", "LB"]:
    if c in cl:
        log(c, cl[c].value_counts(dropna=False).sort_index().to_dict())
ss, ha, lb = (pd.to_numeric(cl[c], errors="coerce") for c in ["SS", "HA", "LB"])
log("outcome order violations (HA>SS or LB>HA):", int(((ha > ss) | (lb > ha)).sum()))

# ---------- save ----------
cl.to_csv(out / "clinical_clean.csv", index=False)
idx["split"] = idx["Image"].map(lambda x: "test_gold" if x in t_img else ("train_silver" if x in s_img else "none"))
idx.to_csv(out / "image_index.csv", index=False)
(out / "audit_report.txt").write_text("\n".join(lines))
print("\nSaved to", out)
