"""Locate the ICM and TE on the Kromp gold images.

1. Train a segmentation model (DeepLabV3-ResNet50, COCO-pretrained) on the Saeedi et al. (2017)
   blastocyst dataset: 249 HMC images with expert ZP / TE / ICM masks. Classes:
   0 background/blastocoel, 1 ZP, 2 TE, 3 ICM (ICM over TE over ZP where masks overlap).
2. Report Jaccard (IoU) per class on a held-out 20% of the Saeedi images.
3. Predict masks for the 300 Kromp gold test images and save overlays for a visual check.

The Saeedi data are used for non-commercial research with permission and are not redistributed.
Cite: Saeedi P, Yee D, Au J, Havelock J. IEEE Trans Biomed Eng 64(12):2968-2978, 2017.

Data:   $PAHVP_IVF_ROOT/data/saeedi/{Images,GT_ICM,GT_TE,GT_ZP}
Output: $PAHVP_IVF_ROOT/segment/{seg_model.pt, saeedi_val_iou.csv, kromp_masks.npz, overlays/*.png}
Usage:  python scripts/segment.py --epochs 60
"""
import os, argparse, random, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet50

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--size", type=int, default=320)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
SD = BASE / "data/saeedi"; OUT = BASE / "segment"; (OUT / "overlays").mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
CLS = ["bg", "ZP", "TE", "ICM"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def norm_name(p):
    return urllib.parse.unquote(p.name).lower()

def find_mask(folder, stem, tag):
    want = f"{stem} {tag}_mask".lower()
    for p in (SD / folder).iterdir():
        if norm_name(p).rsplit(".", 1)[0] == want:
            return p
    return None

pairs = []
for p in sorted((SD / "Images").iterdir()):
    stem = norm_name(p).rsplit(".", 1)[0]
    m = {t: find_mask(f"GT_{t}", stem, t.lower()) for t in ["ZP", "TE", "ICM"]}
    if all(m.values()):
        pairs.append((p, m))
print(f"Saeedi: {len(pairs)} image/mask sets found ({len(list((SD / 'Images').iterdir()))} images)", flush=True)

def load(p, m):
    img = Image.open(p).convert("L").resize((args.size, args.size), Image.BILINEAR)
    y = np.zeros((args.size, args.size), np.int64)
    for k, t in [(1, "ZP"), (2, "TE"), (3, "ICM")]:
        mk = np.asarray(Image.open(m[t]).convert("L").resize((args.size, args.size), Image.NEAREST)) > 127
        y[mk] = k
    return np.asarray(img, np.float32) / 255.0, y

data = [load(p, m) for p, m in pairs]
idx = np.random.permutation(len(data)); nval = max(1, len(data) // 5)
val_i, tr_i = idx[:nval], idx[nval:]

def to_x(g):                                     # grey HxW -> normalised 3xHxW
    x = torch.from_numpy(g)[None].repeat(3, 1, 1)
    return (x - MEAN) / STD

def batch(ids, train):
    xs, ys = [], []
    for i in ids:
        g, y = data[i]; g, y = g.copy(), y.copy()
        if train:
            k = random.randint(0, 3); g, y = np.rot90(g, k), np.rot90(y, k)
            if random.random() < 0.5: g, y = g[:, ::-1], y[:, ::-1]
            g = np.clip(g * random.uniform(0.85, 1.15) + random.uniform(-0.08, 0.08), 0, 1)
        xs.append(to_x(np.ascontiguousarray(g))); ys.append(torch.from_numpy(np.ascontiguousarray(y)))
    return torch.stack(xs), torch.stack(ys)

model = deeplabv3_resnet50(weights="DEFAULT")
model.classifier[4] = nn.Conv2d(256, 4, 1); model.aux_classifier = None
model.to(dev)
freq = np.bincount(np.concatenate([data[i][1].ravel() for i in tr_i]), minlength=4).astype(float)
w = torch.tensor((freq.sum() / (4 * freq)) ** 0.5, dtype=torch.float32, device=dev)
crit = nn.CrossEntropyLoss(weight=w)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

@torch.no_grad()
def predict(x):
    model.eval(); out = []
    for i in range(0, len(x), 16):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            o = model(x[i:i + 16].to(dev))["out"]
        out.append(o.float().argmax(1).cpu())
    return torch.cat(out).numpy()

def iou(pred, y):
    return {c: float(((pred == k) & (y == k)).sum() / max(((pred == k) | (y == k)).sum(), 1)) for k, c in enumerate(CLS)}

xv, yv = batch(val_i, False); best = -1
for ep in range(args.epochs):
    model.train(); perm = np.random.permutation(tr_i); tot = 0
    for j in range(0, len(perm) - args.bs + 1, args.bs):
        x, y = batch(perm[j:j + args.bs], True)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss = crit(model(x.to(dev))["out"].float(), y.to(dev))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item()
    sched.step()
    r = iou(predict(xv), yv.numpy()); score = (r["TE"] + r["ICM"]) / 2
    print(f"ep{ep:02d} loss={tot:.2f} IoU ZP={r['ZP']:.3f} TE={r['TE']:.3f} ICM={r['ICM']:.3f}", flush=True)
    if score > best:
        best = score; torch.save(model.state_dict(), OUT / "seg_model.pt"); best_r = dict(r, epoch=ep)

model.load_state_dict(torch.load(OUT / "seg_model.pt", map_location=dev))
pd.DataFrame([best_r]).to_csv(OUT / "saeedi_val_iou.csv", index=False)
print("BEST Saeedi held-out IoU:", {k: round(v, 3) for k, v in best_r.items()}, flush=True)

# ---- predict Kromp gold test images
split = pd.read_csv(BASE / "splits" / "B_seed0.csv", dtype=str, keep_default_na=False)
names = list(split[split.role == "test"].Image)
IMG = BASE / "data/kromp/Images"
xs = []
for n in names:
    g = np.asarray(Image.open(IMG / n).convert("L").resize((args.size, args.size), Image.BILINEAR), np.float32) / 255.0
    xs.append(to_x(g))
pred = predict(torch.stack(xs)).astype(np.uint8)
np.savez_compressed(OUT / "kromp_masks.npz", images=np.array(names), masks=pred)
frac = pd.DataFrame({"image": names, **{f"frac_{c}": (pred == k).mean((1, 2)) for k, c in enumerate(CLS)}})
frac.to_csv(OUT / "kromp_mask_fractions.csv", index=False)
print(frac.describe().round(3).to_string(), flush=True)
print("images with no ICM found:", int((frac.frac_ICM == 0).sum()), "| no TE found:", int((frac.frac_TE == 0).sum()))

col = np.array([[0, 0, 0], [80, 80, 255], [0, 200, 0], [255, 60, 60]], np.uint8)   # ZP blue, TE green, ICM red
tiles = []
for i in np.linspace(0, len(names) - 1, 16).astype(int):
    g = (xs[i][0] * STD[0] + MEAN[0]).clamp(0, 1).numpy()
    rgb = np.repeat((g * 255).astype(np.uint8)[..., None], 3, 2)
    over = np.where(pred[i][..., None] > 0, (0.55 * rgb + 0.45 * col[pred[i]]).astype(np.uint8), rgb)
    tiles.append(np.concatenate([rgb, over], 1))
    Image.fromarray(tiles[-1]).save(OUT / "overlays" / f"{i:03d}_{Path(names[i]).stem}.png")
rows = [np.concatenate(tiles[r:r + 2], 1) for r in range(0, len(tiles), 2)]
grid = Image.fromarray(np.concatenate(rows, 0)); grid = grid.resize((grid.width // 2, grid.height // 2))
grid.save(OUT / "overlay_grid.jpg", quality=85)
print("overlays written to", OUT / "overlays", "and one contact sheet:", OUT / "overlay_grid.jpg")
