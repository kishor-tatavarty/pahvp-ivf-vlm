"""Linear probe: is the ICM/TE information in the VLM's EYE (vision encoder) at all?
Frozen features -> logistic regression, trained on silver (B_seed0 train), C chosen on val, tested on the 300 gold.
  Qwen2.5-VL-7B vision encoder (frozen, mean+max pooled, 672 px)
  ConvNeXt-Tiny ImageNet (frozen, 320 px)  -> control: a generic CNN eye with the same probe
Reading: Qwen probe kappa ~0.3  -> info IS in the eye, the language side fails to use it
         Qwen probe kappa ~0    -> the eye itself does not capture ICM/TE detail
Usage: python linear_probe.py      Output: goldcv/probe_results.csv (+ cached features)
"""
import os
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf")); IMG = BASE / "data/kromp/Images"; OUT = BASE / "goldcv"; OUT.mkdir(exist_ok=True)
HEADS = {"EXP": 5, "ICM": 4, "TE": 4}
d = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
d = d[d.role.isin(["train", "val", "test"])].reset_index(drop=True)
print("images:", d.role.value_counts().to_dict(), flush=True)

def lab(v, k):
    v = str(v).strip()
    if v == "ND": return 3
    try: x = int(float(v))
    except ValueError: return -1
    return x if 0 <= x < k else -1

@torch.no_grad()
def qwen_feats():
    f = OUT / "feats_qwen7b_vision.npy"
    if f.exists(): return np.load(f)
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    name = "Qwen/Qwen2.5-VL-7B-Instruct"
    proc = AutoProcessor.from_pretrained(name)
    m = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda")
    vis = getattr(m, "visual", None) or m.model.visual
    vis.eval(); out = []
    for i, n in enumerate(d.Image):
        img = Image.open(IMG / n).convert("RGB").resize((672, 672))
        x = proc.image_processor(images=[img], return_tensors="pt")
        h = vis(x["pixel_values"].to("cuda", torch.bfloat16), x["image_grid_thw"].to("cuda")).float()
        out.append(torch.cat([h.mean(0), h.max(0).values]).cpu().numpy())
        if (i + 1) % 200 == 0: print(f"qwen features {i+1}/{len(d)}", flush=True)
    del m; torch.cuda.empty_cache()
    X = np.stack(out); np.save(f, X); return X

@torch.no_grad()
def convnext_feats():
    f = OUT / "feats_convnext_imagenet.npy"
    if f.exists(): return np.load(f)
    from torchvision import models, transforms
    m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1); m.classifier[2] = torch.nn.Identity()
    m = m.cuda().eval()
    tf = transforms.Compose([transforms.Resize((320, 320)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    for i in range(0, len(d), 64):
        x = torch.stack([tf(Image.open(IMG / n).convert("RGB")) for n in d.Image[i:i + 64]]).cuda()
        out.append(m(x).float().cpu().numpy())
    X = np.concatenate(out); np.save(f, X); return X

def qwk(y, p, k):
    O = np.zeros((k, k))
    for a, b in zip(y, p): O[a, b] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    return 1 - (W * O).sum() / max((W * E).sum(), 1e-9)

def macro_f1(y, p, k):
    f = [2 * ((p == c) & (y == c)).sum() / max(2 * ((p == c) & (y == c)).sum() + ((p == c) & (y != c)).sum() + ((p != c) & (y == c)).sum(), 1)
         for c in range(k) if ((p == c) | (y == c)).any()]
    return float(np.mean(f))

def probe(X, feat_name):
    rows = []
    for h, k in HEADS.items():
        y = np.array([lab(v, k) for v in d[h]]); ok = y >= 0
        tr, va, te = [(d.role == r).values & ok for r in ["train", "val", "test"]]
        sc = StandardScaler().fit(X[tr])
        best = None
        for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
            s = macro_f1(y[va], clf.predict(sc.transform(X[va])), k)
            if best is None or s > best[0]: best = (s, C, clf)
        p, g = best[2].predict(sc.transform(X[te])), y[te]
        r = dict(features=feat_name, head=h, C=best[1], acc=(p == g).mean(), f1=macro_f1(g, p, k))
        if h == "EXP":
            r["qwk"] = qwk(g, p, 5)
        else:
            abc = np.isin(g, [0, 1, 2]); both = abc & np.isin(p, [0, 1, 2])
            r["qwk"] = qwk(g[both], p[both], 3); r["Arate"] = (p[abc] == 0).mean(); r["Arate_gold"] = (g[abc] == 0).mean()
        rows.append(r); print(r, flush=True)
    return rows

rows = probe(convnext_feats(), "ConvNeXt-T ImageNet (frozen)") + probe(qwen_feats(), "Qwen2.5-VL-7B vision (frozen)")
R = pd.DataFrame(rows); R.to_csv(OUT / "probe_results.csv", index=False)
pd.set_option("display.width", 200)
print("\n== LINEAR PROBE on frozen features (train silver, test 300 gold)")
print(R.pivot(index="features", columns="head", values=["acc", "qwk"]).round(3).to_string())
print(R[R["head"] != "EXP"][["features", "head", "Arate", "Arate_gold"]].round(2).to_string(index=False))
print("\nReference, fine-tuned CNN silver-only: ICM kappa 0.34, TE kappa 0.55 | fine-tuned VLM: ICM kappa ~0.07-0.10")
