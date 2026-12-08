"""PAHVP-IVF step 3: train Gardner grading models for leakage arms A/B/C.

One model per (arm, seed): ConvNeXt-Tiny (ImageNet) + 3 heads
  EXP: 5 classes (Gardner 1-5)   ICM/TE: 4 classes (A, B, C, ND=not defined)
Heads are INDEPENDENT on purpose, so we can later count Gardner-rule
violations (e.g. ICM graded while EXP is 1-2).

Usage:
  python train.py                       # all arms A,B,C x seeds 0-4
  python train.py --arms B --seeds 0    # quick single run
Skips runs that already finished (safe to restart after pod stop).

Outputs: /workspace/pahvp-ivf/runs/{arm}_seed{k}/
  preds.csv    logits for val/calib/test images (for calibration, conformal, PAHVP)
  metrics.json test accuracy / macro-F1 per head (NA excluded)
  model.pt     best weights (for heatmaps later)
"""
import os
import argparse, json, time, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
IMG_DIR = BASE / "data/kromp/Images"
HEADS = {"EXP": 5, "ICM": 4, "TE": 4}
ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="A,B,C")
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--patience", type=int, default=6)
ap.add_argument("--size", type=int, default=320)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--arch", default="convnext", choices=["convnext", "cnnlstm"],
                help="convnext = ConvNeXt-Tiny (paper 1); cnnlstm = the CNN-LSTM of Kodali et al. 2025, trained from scratch")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

def lab(v, head):
    """label string -> int; NA/missing -> -1 (ignored)"""
    v = str(v).strip()
    if v == "ND":
        return 3
    try:
        x = int(float(v))
    except ValueError:
        return -1
    return x if 0 <= x < HEADS[head] else -1

class DS(Dataset):
    def __init__(self, df, train):
        self.df = df.reset_index(drop=True)
        self.y = {h: torch.tensor([lab(v, h) for v in self.df[h]]) for h in HEADS}
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if train:
            self.tf = transforms.Compose([
                transforms.Resize((args.size, args.size)),
                transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                transforms.RandomApply([transforms.RandomRotation(180)], p=0.7),
                transforms.ColorJitter(0.15, 0.15),
                transforms.ToTensor(), norm])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((args.size, args.size)), transforms.ToTensor(), norm])
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        name = self.df.Image[i]
        img = Image.open(IMG_DIR / name).convert("RGB")
        return self.tf(img), {h: self.y[h][i] for h in HEADS}

def conv_bn(cin, cout, k=3):
    return [nn.Conv2d(cin, cout, k, padding=k // 2), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

class CNNLSTM(nn.Module):
    """CNN-LSTM following Table 2 of Kodali et al. (arXiv:2506.06680): 13 conv layers
    (32/64 filters, BN + ReLU), max/avg pooling, 40% dropout, an LSTM with 128 hidden units
    reading the final feature map row by row, then two fully connected layers.
    Extended from one binary head to the three Gardner heads used here."""
    def __init__(self):
        super().__init__()
        L = conv_bn(3, 32)                                          # 1
        L += conv_bn(32, 64) + conv_bn(64, 64) + conv_bn(64, 64) + conv_bn(64, 64)   # 2-5
        L += conv_bn(64, 32) + conv_bn(32, 32) + conv_bn(32, 32) + conv_bn(32, 32)       # 6-9
        L += [nn.MaxPool2d(3, 2, 1)]
        L += conv_bn(32, 64) + conv_bn(64, 64)                      # 10-11
        L += [nn.MaxPool2d(5, 2, 2)]
        L += conv_bn(64, 64) + conv_bn(64, 32)                      # 12-13
        L += [nn.AvgPool2d(5, 2, 2)]
        self.features = nn.Sequential(nn.MaxPool2d(2, 2), *L)   # extra stem pool keeps memory sane at 224-320 px
        self.drop = nn.Dropout(0.4)
        self.lstm = nn.LSTM(32 * 8, 128, batch_first=True)
        self.pool_w = nn.AdaptiveAvgPool2d((None, 8))
        self.fc = nn.Sequential(nn.Linear(128, 128), nn.ReLU(inplace=True))
        self.heads = nn.ModuleDict({h: nn.Linear(128, k) for h, k in HEADS.items()})
    def forward(self, x):
        f = self.drop(self.pool_w(self.features(x)))           # B x 32 x H x 8
        seq = f.permute(0, 2, 1, 3).flatten(2)                 # B x H x 256: one step per feature-map row
        _, (h, _) = self.lstm(seq)
        z = self.fc(h[-1])
        return {k: self.heads[k](z) for k in HEADS}

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Identity()
        self.body = m
        self.heads = nn.ModuleDict({h: nn.Linear(768, k) for h, k in HEADS.items()})
    def forward(self, x):
        f = self.body(x)
        return {h: self.heads[h](f) for h in HEADS}

def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = ((p == c) & (y == c)).sum(); fp = ((p == c) & (y != c)).sum(); fn = ((p != c) & (y == c)).sum()
        if tp + fp + fn == 0:
            continue
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f)) if f else float("nan")

@torch.no_grad()
def predict(model, dl):
    model.eval(); out = {h: [] for h in HEADS}
    for x, _ in dl:
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            o = model(x.to(dev))
        for h in HEADS:
            out[h].append(o[h].float().cpu())
    return {h: torch.cat(v).numpy() for h, v in out.items()}

def score(df, logits):
    r = {}
    for h, k in HEADS.items():
        y = np.array([lab(v, h) for v in df[h]]); m = y >= 0
        p = logits[h].argmax(1)
        r[f"{h}_acc"] = float((p[m] == y[m]).mean())
        r[f"{h}_f1"] = macro_f1(y[m], p[m], k)
        r[f"{h}_n"] = int(m.sum())
    r["mean_f1"] = float(np.mean([r[f"{h}_f1"] for h in HEADS]))
    return r

def run(arm, seed):
    out = BASE / "runs" / (f"{arm}_seed{seed}" + ("" if args.arch == "convnext" else f"_{args.arch}"))
    if (out / "metrics.json").exists():
        print(f"skip {arm}_seed{seed} (done)"); return
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    df = pd.read_csv(BASE / "splits" / f"{arm}_seed{seed}.csv", dtype=str, keep_default_na=False)
    parts = {r: df[df.role == r] for r in ["train", "val", "calib", "test"]}
    dl = {r: DataLoader(DS(d, r == "train"), batch_size=args.bs, shuffle=(r == "train"),
                        num_workers=args.workers, pin_memory=True, drop_last=(r == "train"))
          for r, d in parts.items()}

    # class weights (inverse sqrt frequency) from train labels
    crit = {}
    for h, k in HEADS.items():
        y = np.array([lab(v, h) for v in parts["train"][h]]); y = y[y >= 0]
        cnt = np.bincount(y, minlength=k).astype(float) + 1
        w = (1 / np.sqrt(cnt)); w = w / w.mean()
        crit[h] = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev), ignore_index=-1)

    if args.arch == "cnnlstm":   # settings from the original paper: Adam 1e-3, step decay every 5 epochs
        model = CNNLSTM().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    else:
        model = Net().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, bad, t0 = -1, 0, time.time()
    for ep in range(args.epochs):
        model.train(); tot = 0
        for x, y in dl["train"]:
            x = x.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                o = model(x)
                loss = sum(crit[h](o[h].float(), y[h].to(dev)) for h in HEADS)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        v = score(parts["val"], predict(model, dl["val"]))["mean_f1"]
        print(f"{arm}_seed{seed} ep{ep:02d} loss={tot/len(dl['train']):.3f} val_f1={v:.3f} ({time.time()-t0:.0f}s)", flush=True)
        if v > best:
            best, bad = v, 0; torch.save(model.state_dict(), out / "model.pt")
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(torch.load(out / "model.pt", map_location=dev))
    rows = []
    for r in ["val", "calib", "test"]:
        lg = predict(model, dl[r]); d = parts[r].reset_index(drop=True).copy()
        for h, k in HEADS.items():
            for c in range(k):
                d[f"{h}_logit{c}"] = lg[h][:, c]
        rows.append(d)
        if r == "test":
            met = score(parts["test"], lg)
    pd.concat(rows).to_csv(out / "preds.csv", index=False)
    met.update(arm=arm, seed=seed, arch=args.arch, best_val_f1=best, n_train=len(parts["train"]), minutes=round((time.time()-t0)/60, 1))
    (out / "metrics.json").write_text(json.dumps(met, indent=2))
    print("TEST", json.dumps(met), flush=True)

if __name__ == "__main__":
    for s in [int(x) for x in args.seeds.split(",")]:
        for a in args.arms.split(","):
            run(a, s)
    # summary
    ms = [json.loads(p.read_text()) for p in (BASE / "runs").glob("*/metrics.json")]
    if ms:
        t = pd.DataFrame(ms)
        t["arch"] = t["arch"].fillna("convnext") if "arch" in t else "convnext"
        cols = [c for c in t.columns if c.endswith("_f1") or c.endswith("_acc")]
        print("\n== SUMMARY (mean ± sd over seeds, by arch and arm)")
        print(t.groupby(["arch", "arm"])[cols].agg(["mean", "std"]).round(3).T.to_string())
