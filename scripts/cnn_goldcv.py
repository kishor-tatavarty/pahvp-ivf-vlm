"""CNN on gold labels: 5-fold patient-grouped CV on the 300 gold images, 5 seeds.
Modes (all tested on the held-out gold fold):
  silver_only : existing B_seed{k} model (no gold training)        -> taken from runs/B_seed{k}/preds.csv
  silver_gold : B_seed{k} model fine-tuned on the other 4 gold folds (lr 2e-5, 10 epochs)
  gold_only   : ImageNet ConvNeXt trained only on the other 4 gold folds (lr 1e-4, 25 epochs)
Output: /workspace/pahvp-ivf/goldcv/cnn_goldcv_preds.csv (logits per image, mode, seed)
"""
import sys, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader

_argv = sys.argv; sys.argv = ["train.py"]
import train as T                     # reuse dataset, network and predict from train.py
sys.argv = _argv

BASE = T.BASE; OUT = BASE / "goldcv"; OUT.mkdir(exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
MODES = {"silver_gold": (2e-5, 10), "gold_only": (1e-4, 25)}

split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
gold = split[split.role == "test"].reset_index(drop=True)
gf = pd.read_csv(BASE / "splits/gold_folds.csv", dtype=str, keep_default_na=False)
gold["fold"] = gold.Image.map(dict(zip(gf.Image, gf.fold.astype(int))))

def fit(tr, init, lr, epochs, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = T.Net().to(T.dev)
    if init:
        model.load_state_dict(torch.load(init, map_location=T.dev))
    crit = {}
    for h, k in T.HEADS.items():
        y = np.array([T.lab(v, h) for v in tr[h]]); y = y[y >= 0]
        w = 1 / np.sqrt(np.bincount(y, minlength=k).astype(float) + 1); w = w / w.mean()
        crit[h] = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=T.dev), ignore_index=-1)
    dl = DataLoader(T.DS(tr, True), batch_size=32, shuffle=True, num_workers=8, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        model.train()
        for x, y in dl:
            with torch.autocast(T.dev, dtype=torch.bfloat16, enabled=T.dev == "cuda"):
                o = model(x.to(T.dev))
                loss = sum(crit[h](o[h].float(), y[h].to(T.dev)) for h in T.HEADS)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    return model

def rows(df, logits, mode, seed):
    d = df.reset_index(drop=True).copy(); d["mode"] = mode; d["seed"] = seed
    for h, k in T.HEADS.items():
        for c in range(k):
            d[f"{h}_logit{c}"] = logits[h][:, c]
    return d

res, t0 = [], time.time()
for seed in SEEDS:
    p = pd.read_csv(BASE / f"runs/B_seed{seed}/preds.csv", dtype=str, keep_default_na=False)
    p = p[p.role == "test"].copy(); p["mode"] = "silver_only"; p["seed"] = seed
    p["fold"] = p.Image.map(dict(zip(gold.Image, gold.fold)))
    res.append(p)
    for mode, (lr, ep) in MODES.items():
        for f in range(5):
            tr, te = gold[gold.fold != f], gold[gold.fold == f]
            init = BASE / f"runs/B_seed{seed}/model.pt" if mode == "silver_gold" else None
            m = fit(tr, init, lr, ep, seed)
            lg = T.predict(m, DataLoader(T.DS(te, False), batch_size=64, num_workers=8))
            res.append(rows(te, lg, mode, seed))
            print(f"seed {seed} {mode} fold {f} done ({time.time()-t0:.0f}s)", flush=True)
    pd.concat(res).to_csv(OUT / "cnn_goldcv_preds.csv", index=False)   # save after each seed
print("saved", OUT / "cnn_goldcv_preds.csv")
