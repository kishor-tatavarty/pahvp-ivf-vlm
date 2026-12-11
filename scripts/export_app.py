"""Export the five arm-B ConvNeXt seeds for the in-browser grading demo (CPU is enough, ~10 min).

Each seed becomes one ONNX file with:
  input  "image"  float32 [1,3,320,320], ImageNet-normalised RGB
  output "logits" float32 [1,13]   = EXP(5) | ICM(4) | TE(4)
  output "cams"   float32 [1,13,10,10]  Grad-CAM for EVERY class of every head
Grad-CAM is computed in closed form inside the graph: the head is avgpool -> LayerNorm -> Linear,
so d(logit)/d(feature map) is the same at every position and can be written without autograd.
The script checks this against autograd Grad-CAM, quantises the weights to int8, and checks that the
int8 ensemble agrees with the full-precision models on the 300 gold test images.

Usage:  pip install -q onnx onnxruntime pandas
        python scripts/export_app.py
Output: $PAHVP_IVF_ROOT/app/  (seed0-4.onnx, ort files, examples, validation.json)
"""
import os, json, shutil, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf")); OUT = BASE / "app"; OUT.mkdir(exist_ok=True)
IMG = BASE / "data/kromp/Images"; HEADS = {"EXP": 5, "ICM": 4, "TE": 4}; SIZE = 320
torch.set_grad_enabled(False)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.convnext_tiny(weights=None); m.classifier[2] = nn.Identity(); self.body = m
        self.heads = nn.ModuleDict({h: nn.Linear(768, k) for h, k in HEADS.items()})
    def forward(self, x):
        f = self.body(x); return {h: self.heads[h](f) for h in HEADS}

class AppNet(nn.Module):
    """logits + closed-form Grad-CAM for all 13 classes"""
    def __init__(self, net):
        super().__init__()
        self.features = net.body.features; ln = net.body.classifier[0]
        self.register_buffer("g", ln.weight.detach().clone()); self.register_buffer("b", ln.bias.detach().clone()); self.eps = ln.eps
        self.register_buffer("W", torch.cat([net.heads[h].weight for h in HEADS]).detach().clone())   # 13x768
        self.register_buffer("c", torch.cat([net.heads[h].bias for h in HEADS]).detach().clone())
    def forward(self, x):
        A = self.features(x)                                   # 1x768x10x10
        p = A.mean((2, 3))                                     # 1x768
        mu = p.mean(1, keepdim=True); sd = torch.sqrt(((p - mu) ** 2).mean(1, keepdim=True) + self.eps)
        xh = (p - mu) / sd
        logits = (xh * self.g + self.b) @ self.W.t() + self.c  # 1x13
        v = self.W * self.g                                    # 13x768
        grad = (v - v.mean(1, keepdim=True) - xh * (v * xh).mean(1, keepdim=True)) / sd    # 13x768 = dlogit/dpooled
        alpha = grad / (A.shape[2] * A.shape[3])
        cams = F.relu(torch.einsum("kc,nchw->nkhw", alpha, A))
        return logits, cams

norm = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(),
                           transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
test = sorted(split[split.role == "test"].Image)
X = torch.stack([norm(Image.open(IMG / n).convert("RGB")) for n in test])
report = {"seeds": []}

# 1) closed form vs autograd Grad-CAM (seed 0, 4 images, every class)
net = Net(); net.load_state_dict(torch.load(BASE / "runs/B_seed0/model.pt", map_location="cpu")); net.eval(); app = AppNet(net).eval()
worst = 0.0
with torch.enable_grad():
    for i in range(4):
        x = X[i:i + 1]; store = {}
        hk = net.body.features[-1].register_forward_hook(lambda m, a, o: store.__setitem__("A", o))
        out = net(x); hk.remove(); A = store["A"]; flat = torch.cat([out[h] for h in HEADS], 1)
        _, cams = app(x)
        for k in range(13):
            g, = torch.autograd.grad(flat[0, k], A, retain_graph=True)
            ref = F.relu((g.mean((2, 3), keepdim=True) * A).sum(1))[0]
            worst = max(worst, float((ref - cams[0, k]).abs().max() / (ref.abs().max() + 1e-8)))
print(f"closed-form vs autograd Grad-CAM: max relative difference {worst:.2e}"); report["gradcam_max_rel_diff"] = worst

# 2) export + int8 quantisation + agreement check
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
full, q8 = [], []
for s in range(5):
    net = Net(); net.load_state_dict(torch.load(BASE / f"runs/B_seed{s}/model.pt", map_location="cpu")); net.eval(); app = AppNet(net).eval()
    fp = OUT / f"seed{s}_fp32.onnx"; qp = OUT / f"seed{s}.onnx"
    kw = dict(input_names=["image"], output_names=["logits", "cams"], opset_version=17)
    try:
        torch.onnx.export(app, X[:1], fp, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(app, X[:1], fp, **kw)
    quantize_dynamic(str(fp), str(qp), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"])
    fp.unlink()
    full.append(torch.cat([app(X[i:i + 32])[0] for i in range(0, len(X), 32)]).numpy())
    sess = ort.InferenceSession(str(qp), providers=["CPUExecutionProvider"])
    lg, cm = [], []
    for i in range(len(X)):
        l, c = sess.run(None, {"image": X[i:i + 1].numpy()}); lg.append(l[0]); cm.append(c[0])
    q8.append(np.array(lg))
    _, cref = app(X[:8]); cref = cref.numpy(); cq = np.array(cm[:8])
    r = np.mean([np.corrcoef(cref[i].ravel(), cq[i].ravel())[0, 1] for i in range(8)])
    agree = {h: float((full[-1][:, a:a + k].argmax(1) == q8[-1][:, a:a + k].argmax(1)).mean())
             for (h, k), a in zip(HEADS.items(), [0, 5, 9])}
    mb = qp.stat().st_size / 2 ** 20
    print(f"seed {s}: {mb:.1f} MB, int8 vs fp32 grade agreement {agree}, heat-map correlation {r:.3f}")
    report["seeds"].append(dict(seed=s, mb=mb, agree=agree, cam_corr=float(r)))

# 3) ensemble accuracy on the gold test images, fp32 vs int8
g = split.set_index("Image").loc[test]
def lab(v, k):
    v = str(v).strip()
    if v == "ND": return 3
    try: x = int(float(v))
    except ValueError: return -1
    return x if 0 <= x < k else -1
sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
for name, L in [("fp32", full), ("int8", q8)]:
    acc = {}
    for (h, k), a in zip(HEADS.items(), [0, 5, 9]):
        y = np.array([lab(v, k) for v in g[h]]); m = y >= 0
        p = np.mean([sm(l[:, a:a + k]) for l in L], 0).argmax(1)
        acc[h] = round(float((p[m] == y[m]).mean()), 3)
    print(f"5-seed ensemble accuracy on gold test ({name}): {acc}"); report[f"ensemble_acc_{name}"] = acc

# 4) browser runtime files (onnxruntime-web 1.17.3) and three example images
for f in ["ort.min.js", "ort-wasm-simd.wasm", "ort-wasm.wasm"]:
    urllib.request.urlretrieve(f"https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/{f}", OUT / f)
# six example embryos for the demo: ICM A, B, C, an early embryo, one CNN-panel disagreement, one more
ens = {}
for (h, k), a0 in zip(HEADS.items(), [0, 5, 9]):
    ens[h] = np.mean([sm(l[:, a0:a0 + k]) for l in q8], 0).argmax(1)
icm_lab = np.array([lab(v, 4) for v in g["ICM"]]); exp_lab = np.array([lab(v, 5) for v in g["EXP"]])
rs = np.random.default_rng(11); picks = []
def pick(mask, why):
    idx = [i for i in np.nonzero(mask)[0] if i not in [p_[0] for p_ in picks]]
    if idx: picks.append((int(rs.choice(idx)), why))
agree = ens["ICM"] == icm_lab
pick((icm_lab == 0) & agree & (exp_lab >= 2), "ICM A, model agrees")
pick((icm_lab == 1) & agree, "ICM B, model agrees")
pick((icm_lab == 2), "ICM C")
pick((exp_lab <= 1) & (icm_lab == 3), "early blastocyst (ICM/TE not gradable)")
pick((icm_lab == 1) & (ens["ICM"] == 0), "disagreement: panel B, model A")
pick((icm_lab == 0) & agree & (exp_lab == 4), "fully expanded, ICM A")
G = ["1", "2", "3", "4", "5"]; L = ["A", "B", "C", "ND"]
def gtxt(v, h):
    x = lab(v, 5 if h == "EXP" else 4)
    return "NA" if x < 0 else (G[x] if h == "EXP" else L[x])
examples = []
for j, (i, why) in enumerate(picks, 1):
    n = test[i]; fn = f"example{j}.jpg"
    Image.open(IMG / n).convert("RGB").resize((SIZE, SIZE)).save(OUT / fn, quality=90)
    examples.append(dict(file=fn, source_image=n, why=why,
                         panel={h: gtxt(g.at[n, h], h) for h in HEADS}))
json.dump(examples, open(OUT / "examples.json", "w"), indent=1)
report["examples"] = examples
json.dump(report, open(OUT / "validation.json", "w"), indent=1)
print("done:", sorted(p.name for p in OUT.iterdir()))
