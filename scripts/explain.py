"""Explanation study, part 1: Grad-CAM and LIME for the CNNs, with faithfulness tests.

For every model (ConvNeXt-Tiny and CNN-LSTM, arm B, chosen seeds) and every gold test image
(300), and for each Gardner head (EXP, ICM, TE), with the predicted class as target:

  * Grad-CAM on the last convolutional block.
  * LIME: SLIC superpixels, N random on/off masks (off = image mean), ridge fit per head.
  * Deletion test: remove the top-k% pixels by each map (filled with the image mean) and
    record the predicted-class probability; same with a random ordering as baseline.
  * Agreement: IoU between the top-20% regions of Grad-CAM and LIME.

Outputs under $PAHVP_IVF_ROOT/explain/:
  maps_<model>.npz      heat maps at 40x40 (float16): gradcam[head], lime[head], image names
  faith_<model>.csv     one row per image x head x method: deletion probabilities, AUC
  summary.csv           mean deletion AUC (lower = more faithful) and IoU per model and head

Usage:
  pip install scikit-image scikit-learn
  python scripts/explain.py --models convnext,cnnlstm --seeds 0 --lime_n 500
"""
import os, sys, argparse, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="convnext,cnnlstm")
ap.add_argument("--seeds", default="0")
ap.add_argument("--size", type=int, default=320)
ap.add_argument("--lime_n", type=int, default=500)
ap.add_argument("--segments", type=int, default=60)
ap.add_argument("--bs", type=int, default=100)
ap.add_argument("--limit", type=int, default=0, help="first N images only (smoke test)")
args = ap.parse_args()

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
OUT = BASE / "explain"; OUT.mkdir(exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# import the model classes from train.py without running its argument parser on our argv
_argv = sys.argv; sys.argv = ["train.py", "--size", str(args.size)]
spec = importlib.util.spec_from_file_location("train", Path(__file__).with_name("train.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
sys.argv = _argv
HEADS = list(T.HEADS)
from skimage.segmentation import slic
from sklearn.linear_model import Ridge

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
FRACS = [0.0, 0.05, 0.10, 0.20, 0.40, 0.60]
G = 40  # stored map resolution
TRAPZ = getattr(np, "trapezoid", None) or np.trapz

def load_img(name):
    im = Image.open(T.IMG_DIR / name).convert("RGB").resize((args.size, args.size))
    return np.asarray(im, dtype=np.float32) / 255.0            # H x W x 3 in [0,1]

def to_tensor(imgs):                                           # N x H x W x 3 -> normalised N x 3 x H x W
    x = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2)
    return ((x - MEAN) / STD)

@torch.no_grad()
def probs(model, imgs):
    out = {h: [] for h in HEADS}
    for i in range(0, len(imgs), args.bs):
        x = to_tensor(imgs[i:i + args.bs]).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            o = model(x)
        for h in HEADS:
            out[h].append(F.softmax(o[h].float(), 1).cpu())
    return {h: torch.cat(v).numpy() for h, v in out.items()}

def build(kind, seed):
    run = BASE / "runs" / (f"B_seed{seed}" + ("" if kind == "convnext" else "_cnnlstm"))
    m = T.Net() if kind == "convnext" else T.CNNLSTM()
    m.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    m.eval().to(dev)
    layer = m.body.features[-1] if kind == "convnext" else m.features[-1]   # last ConvNeXt stage / final pooled conv map (hooking the in-place ReLU breaks backward hooks)
    return m, layer

def gradcam(model, layer, img):
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda mod, gi, go: grads.__setitem__("g", go[0]))
    x = to_tensor(img[None]).to(dev).requires_grad_(True)
    maps = {}
    with torch.backends.cudnn.flags(enabled=False):            # LSTM backward needs train-mode cudnn otherwise
        o = model(x)
        for h in HEADS:
            model.zero_grad(set_to_none=True)
            c = int(o[h].argmax(1))
            o[h][0, c].backward(retain_graph=True)
            a, g = acts["a"].detach()[0].float(), grads["g"].detach()[0].float()
            cam = F.relu((g.mean((1, 2), keepdim=True) * a).sum(0))
            cam = F.interpolate(cam[None, None], size=(G, G), mode="bilinear", align_corners=False)[0, 0]
            maps[h] = (cam / (cam.max() + 1e-8)).cpu().numpy()
    h1.remove(); h2.remove()
    return maps

def lime(model, img, rng):
    seg = slic(img, n_segments=args.segments, compactness=10, start_label=0)
    k = seg.max() + 1
    Z = rng.integers(0, 2, size=(args.lime_n, k)); Z[0] = 1
    fill = img.mean((0, 1))
    batch = np.repeat(img[None], args.lime_n, 0)
    for i in range(args.lime_n):
        off = ~Z[i].astype(bool)[seg]
        batch[i][off] = fill
    P = probs(model, batch)
    dist = 1 - Z.mean(1)                                       # fraction switched off
    w = np.exp(-(dist ** 2) / 0.25 ** 2)
    maps = {}
    for h in HEADS:
        c = int(P[h][0].argmax())
        coef = Ridge(alpha=1.0).fit(Z, P[h][:, c], sample_weight=w).coef_
        m = np.clip(coef, 0, None)[seg]
        m = torch.from_numpy(m.astype(np.float32))[None, None]
        m = F.interpolate(m, size=(G, G), mode="area")[0, 0].numpy()
        maps[h] = m / (m.max() + 1e-8)
    return maps

def deletion(model, img, maps_by_method, rng):
    """predicted-class probability after removing the top-k% pixels of each map"""
    H = img.shape[0]; fill = img.mean((0, 1))
    orders = {}
    for meth, mh in maps_by_method.items():
        for h, m in mh.items():
            up = F.interpolate(torch.from_numpy(m.astype(np.float32))[None, None], size=(H, H),
                               mode="bilinear", align_corners=False)[0, 0].numpy().ravel()
            orders[(meth, h)] = np.argsort(-(up + 1e-6 * rng.random(up.size)))
    rand = rng.permutation(H * H)
    for h in HEADS:
        orders[("random", h)] = rand
    keys = list(orders); batch = []
    for key in keys:
        for f in FRACS:
            im = img.copy().reshape(-1, 3)
            im[orders[key][: int(f * H * H)]] = fill
            batch.append(im.reshape(img.shape))
    P = probs(model, np.stack(batch))
    rows, j = [], 0
    for meth, h in keys:
        p = P[h][j:j + len(FRACS)]; j += len(FRACS)
        c = int(p[0].argmax()); curve = p[:, c]
        auc = float(TRAPZ(curve, FRACS) / FRACS[-1])
        rows.append(dict(method=meth, head=h, pred=c, auc=auc, **{f"p{int(f*100)}": float(v) for f, v in zip(FRACS, curve)}))
    return rows

def iou_top(a, b, q=0.8):
    ta, tb = a >= np.quantile(a, q), b >= np.quantile(b, q)
    return float((ta & tb).sum() / max((ta | tb).sum(), 1))

split = pd.read_csv(BASE / "splits" / "B_seed0.csv", dtype=str, keep_default_na=False)
test = split[split.role == "test"].reset_index(drop=True)
if args.limit:
    test = test.head(args.limit)
names = list(test.Image)
print(f"{len(names)} gold test images, device {dev}", flush=True)

summ = []
for kind in args.models.split(","):
    for seed in [int(s) for s in args.seeds.split(",")]:
        tag = f"{kind}_s{seed}"
        model, layer = build(kind, seed)
        rng = np.random.default_rng(seed)
        store = {f"{m}_{h}": [] for m in ["gradcam", "lime"] for h in HEADS}
        rows = []
        for i, name in enumerate(names):
            img = load_img(name)
            gc = gradcam(model, layer, img)
            lm = lime(model, img, rng)
            for h in HEADS:
                store[f"gradcam_{h}"].append(gc[h].astype(np.float16)); store[f"lime_{h}"].append(lm[h].astype(np.float16))
            for r in deletion(model, img, {"gradcam": gc, "lime": lm}, rng):
                r.update(image=name, model=kind, seed=seed)
                if r["method"] != "random":
                    r["iou_gc_lime"] = iou_top(gc[r["head"]], lm[r["head"]])
                rows.append(r)
            if i % 25 == 0:
                print(f"{tag} {i}/{len(names)}", flush=True)
        np.savez_compressed(OUT / f"maps_{tag}.npz", images=np.array(names),
                            **{k: np.stack(v) for k, v in store.items()})
        df = pd.DataFrame(rows); df.to_csv(OUT / f"faith_{tag}.csv", index=False)
        s = df.groupby(["method", "head"]).agg(auc=("auc", "mean"), p20=("p20", "mean"),
                                               iou=("iou_gc_lime", "mean")).reset_index()
        s.insert(0, "model", tag); summ.append(s)
        print(s.round(3).to_string(index=False), flush=True)

S = pd.concat(summ); S.to_csv(OUT / "summary.csv", index=False)
print("\n== deletion AUC (lower = removing the highlighted region hurts the prediction more = more faithful)")
print(S.pivot_table(index=["model", "head"], columns="method", values="auc").round(3).to_string())
