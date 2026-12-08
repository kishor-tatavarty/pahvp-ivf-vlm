"""Fairness check for explain.py: deletion test with BLUR instead of mean fill.

LIME is fitted by replacing superpixels with the image mean, and explain.py's deletion
test also uses the mean, which may favour LIME. Here the top-k% pixels of each saved map
are replaced by a heavily blurred copy of the image instead. Reuses maps_<model>_s<seed>.npz.

Usage:  python scripts/explain_blur.py --models convnext,cnnlstm --seeds 0,1,2,3,4
Output: $PAHVP_IVF_ROOT/explain/faith_blur_<tag>.csv and summary_blur.csv
"""
import os, sys, argparse, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageFilter

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="convnext,cnnlstm")
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--size", type=int, default=320)
ap.add_argument("--radius", type=float, default=12)
args = ap.parse_args()

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf")); OUT = BASE / "explain"
_argv = sys.argv; sys.argv = ["explain.py", "--size", str(args.size)]
# explain.py runs its study at import time, so we only borrow its helpers by exec'ing the top part
src = Path(__file__).with_name("explain.py").read_text().split("split = pd.read_csv")[0]
ex = {"__file__": str(Path(__file__).with_name("explain.py"))}; exec(src, ex)
sys.argv = _argv
HEADS, FRACS, TRAPZ, probs, build = ex["HEADS"], ex["FRACS"], ex["TRAPZ"], ex["probs"], ex["build"]
T = ex["T"]

def load_pair(name):
    im = Image.open(T.IMG_DIR / name).convert("RGB").resize((args.size, args.size))
    blur = im.filter(ImageFilter.GaussianBlur(args.radius))
    return (np.asarray(im, dtype=np.float32) / 255.0, np.asarray(blur, dtype=np.float32) / 255.0)

summ = []
for kind in args.models.split(","):
    for seed in [int(s) for s in args.seeds.split(",")]:
        tag = f"{kind}_s{seed}"; f = OUT / f"maps_{tag}.npz"
        if not f.exists():
            print("missing", f); continue
        z = np.load(f); names = list(z["images"]); model, _ = build(kind, seed)
        rng = np.random.default_rng(seed); rows = []
        for i, name in enumerate(names):
            img, blr = load_pair(name); H = img.shape[0]
            orders = {}
            for meth in ["gradcam", "lime"]:
                for h in HEADS:
                    m = torch.from_numpy(z[f"{meth}_{h}"][i].astype(np.float32))[None, None]
                    up = F.interpolate(m, size=(H, H), mode="bilinear", align_corners=False)[0, 0].numpy().ravel()
                    orders[(meth, h)] = np.argsort(-(up + 1e-6 * rng.random(up.size)))
            rnd = rng.permutation(H * H)
            for h in HEADS:
                orders[("random", h)] = rnd
            keys = list(orders); batch = []
            for k in keys:
                for fr in FRACS:
                    a = img.copy().reshape(-1, 3); idx = orders[k][: int(fr * H * H)]
                    a[idx] = blr.reshape(-1, 3)[idx]; batch.append(a.reshape(img.shape))
            P = probs(model, np.stack(batch)); j = 0
            for meth, h in keys:
                p = P[h][j:j + len(FRACS)]; j += len(FRACS)
                c = int(p[0].argmax()); curve = p[:, c]
                rows.append(dict(image=name, model=kind, seed=seed, method=meth, head=h,
                                 auc=float(TRAPZ(curve, FRACS) / FRACS[-1])))
            if i % 50 == 0:
                print(f"{tag} {i}/{len(names)}", flush=True)
        df = pd.DataFrame(rows); df.to_csv(OUT / f"faith_blur_{tag}.csv", index=False)
        s = df.groupby(["method", "head"]).auc.mean().reset_index(); s.insert(0, "model", tag); summ.append(s)

S = pd.concat(summ); S.to_csv(OUT / "summary_blur.csv", index=False)
print("\n== BLUR deletion AUC (lower = more faithful)")
print(S.assign(model=S.model.str.replace(r"_s\d", "", regex=True))
       .pivot_table(index=["model", "head"], columns="method", values="auc").round(3).to_string())
