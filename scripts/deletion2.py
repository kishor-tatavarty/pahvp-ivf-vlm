"""Controlled deletion tests requested in review (GPU).

1. Region test (no heat map involved): does the ICM (or TE) grade depend on the ICM (or TE)?
   Replace the segmented region with a blurred copy of the image (and, separately, the image mean),
   and compare with replacing an EQUAL-AREA control region inside the same embryo that does not
   overlap the target (the target mask shifted to a free position; random in-embryo pixels as fallback).
   Measured: drop in probability of the originally predicted grade, and how often the grade flips.
2. Map test with matched controls: delete 20% of pixels chosen four ways with the same area:
   top-ranked by the map, bottom-ranked by the map, random pixels, random 16x16 blocks. Blur fill.
3. Segmentation uncertainty: per-image IoU of the segmentation model on its 50 held-out Saeedi images
   (same split as segment.py), with bootstrap 95% CIs.

Models: ConvNeXt and CNN-LSTM (arm B, seeds via --seeds) and the fine-tuned VLM (v3, seed 0).
Images: gold test images the panel graded A/B/C for the head being tested.
Usage:  python scripts/deletion2.py --seeds 0,1,2,3,4 [--no_vlm] [--limit 5]
Output: $PAHVP_IVF_ROOT/explain/{deletion2_region.csv, deletion2_maps.csv, seg_iou_ci.csv}
"""
import os, sys, re, json, argparse, importlib.util, random
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageFilter
from skimage.morphology import convex_hull_image

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--size", type=int, default=320)
ap.add_argument("--px", type=int, default=672)
ap.add_argument("--frac", type=float, default=0.20)
ap.add_argument("--no_vlm", action="store_true")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf")); EX = BASE / "explain"
IMG = BASE / "data/kromp/Images"; dev = "cuda"
GR = {"0", "1", "2"}; HEADS = ["ICM", "TE"]; CLS = {"ICM": 3, "TE": 2}
norm = lambda v: (str(v).strip()[:-2] if str(v).strip().endswith(".0") else str(v).strip())
rng = np.random.default_rng(0)

_argv = sys.argv; sys.argv = ["train.py", "--size", str(args.size)]
spec = importlib.util.spec_from_file_location("train", Path(__file__).with_name("train.py"))
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T); sys.argv = _argv
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
gold = split[split.role == "test"].reset_index(drop=True)
if args.limit:
    gold = gold.head(args.limit)
S = np.load(BASE / "segment/kromp_masks.npz"); smask = dict(zip(S["images"], S["masks"]))

def resize_mask(m, n):
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((n, n), Image.NEAREST)) > 127

def control_mask(target, hull):
    """equal-area region inside the embryo, not overlapping the target"""
    ys, xs = np.nonzero(target); H = target.shape[0]
    free = hull & ~target
    for _ in range(60):
        dy, dx = rng.integers(-H // 2, H // 2, 2)
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < H)
        if ok.mean() < 0.98:
            continue
        c = np.zeros_like(target); c[y2[ok], x2[ok]] = True
        if (c & free).sum() >= 0.9 * target.sum() and (c & target).sum() <= 0.05 * target.sum():
            return c & free, "shifted"
    fy, fx = np.nonzero(free)
    pick = rng.choice(len(fy), min(target.sum(), len(fy)), replace=False)
    c = np.zeros_like(target); c[fy[pick], fx[pick]] = True
    return c, "random_pixels"

def apply(arr, mask, fill):
    out = arr.copy(); out[mask] = fill[mask] if fill.ndim == 3 else fill
    return out

def masks_for(name, n):
    seg = np.asarray(Image.fromarray(smask[name]).resize((n, n), Image.NEAREST))
    hull = convex_hull_image(np.isin(seg, [1, 2, 3]))
    return seg, hull

# ---------------- scorers: return {head: prob vector} for a batch of HxWx3 float images in [0,1]
def cnn_scorer(model):
    @torch.no_grad()
    def f(imgs):
        x = ((torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2) - MEAN) / STD).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16):
            o = model(x)
        return {h: F.softmax(o[h].float(), 1).cpu().numpy() for h in HEADS}
    return f

rows_r, rows_m = [], []
def run_model(tag, scorer, n_px, maps=None, blocks=16):
    for i, r in gold.iterrows():
        name = r.Image
        im = Image.open(IMG / name).convert("RGB").resize((n_px, n_px))
        arr = np.asarray(im, np.float32) / 255.0
        blur = np.asarray(im.filter(ImageFilter.GaussianBlur(12 * n_px / 320)), np.float32) / 255.0
        meanc = arr.mean((0, 1))
        seg, hull = masks_for(name, n_px)
        base = scorer([arr])
        for h in HEADS:
            if norm(r[h]) not in GR:
                continue
            c = int(base[h][0].argmax()); tgt = seg == CLS[h]
            if tgt.sum() < 20 or c == 3:
                continue
            ctrl, how = control_mask(tgt, hull)
            imgs = [apply(arr, tgt, blur), apply(arr, ctrl, blur), apply(arr, tgt, meanc), apply(arr, ctrl, meanc)]
            P = scorer(imgs)[h]
            p0 = base[h][0, c]
            rows_r.append(dict(model=tag, image=name, head=h, pred=c, p0=p0, control=how,
                               drop_target_blur=p0 - P[0, c], drop_control_blur=p0 - P[1, c],
                               drop_target_mean=p0 - P[2, c], drop_control_mean=p0 - P[3, c],
                               flip_target_blur=float(P[0].argmax() != c), flip_control_blur=float(P[1].argmax() != c)))
            if maps is not None and name in maps[h]:
                m = maps[h][name]
                up = F.interpolate(torch.from_numpy(m.astype(np.float32))[None, None], size=(n_px, n_px),
                                   mode="bilinear", align_corners=False)[0, 0].numpy().ravel()
                kpx = int(args.frac * n_px * n_px); order = np.argsort(-(up + 1e-6 * rng.random(up.size)))
                sel = {"top": order[:kpx], "bottom": order[-kpx:], "random": rng.permutation(n_px * n_px)[:kpx]}
                bm = np.zeros((n_px, n_px), bool); b = n_px // 20
                while bm.sum() < kpx:
                    y, x = rng.integers(0, n_px - b, 2); bm[y:y + b, x:x + b] = True
                ims = []
                for kname in ["top", "bottom", "random"]:
                    mm = np.zeros(n_px * n_px, bool); mm[sel[kname]] = True
                    ims.append(apply(arr, mm.reshape(n_px, n_px), blur))
                ims.append(apply(arr, bm, blur))
                Q = scorer(ims)[h]
                rows_m.append(dict(model=tag, image=name, head=h, **{f"drop_{k}": p0 - Q[j, c]
                                   for j, k in enumerate(["top", "bottom", "random", "blocks"])}))
        if i % 50 == 0:
            print(f"{tag} {i}/{len(gold)}", flush=True)

def load_maps(kind, seed):
    f = EX / f"maps_{kind}_s{seed}.npz"
    if not f.exists():
        return None
    z = np.load(f); names = list(z["images"]); key = "gradcam"
    return {h: dict(zip(names, z[f"{key}_{h}"])) for h in HEADS}

seeds = [int(s) for s in args.seeds.split(",")]
for kind in ["convnext", "cnnlstm"]:
    for s in seeds:
        run = BASE / "runs" / (f"B_seed{s}" + ("" if kind == "convnext" else "_cnnlstm"))
        if not (run / "model.pt").exists():
            continue
        m = T.Net() if kind == "convnext" else T.CNNLSTM()
        m.load_state_dict(torch.load(run / "model.pt", map_location="cpu")); m.eval().to(dev)
        run_model(f"{kind}_s{s}", cnn_scorer(m), args.size, load_maps(kind, s))
        del m; torch.cuda.empty_cache()

if not args.no_vlm:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from peft import PeftModel
    MID = "Qwen/Qwen2.5-VL-7B-Instruct"
    PROMPT = ("Grade this day-5 human blastocyst with the Gardner system. "
              "Expansion 1-5; ICM and TE A, B or C; if expansion is 1 or 2, ICM and TE are ND. "
              'Answer ONLY with JSON: {"expansion": <1-5>, "icm": "A|B|C|ND", "te": "A|B|C|ND"}')
    proc = AutoProcessor.from_pretrained(MID)
    vm = PeftModel.from_pretrained(Qwen2_5_VLForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="cuda"),
                                   BASE / "vlm/lora_Qwen2.5-VL-7B-Instruct_v3"); vm.eval()
    tok = proc.tokenizer
    LET = ["A", "B", "C", "ND"]
    def inputs(img_arr):
        img = Image.fromarray((np.clip(img_arr, 0, 1) * 255).astype(np.uint8))
        m = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
        t = proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        return proc(text=[t], images=[img], return_tensors="pt").to("cuda")
    state = {}
    @torch.no_grad()
    def vlm_scorer(imgs):
        """probabilities over A/B/C/ND for the icm and te value tokens, teacher-forcing the answer
        the model gave on the unmodified image (prefix up to each value)"""
        out = {h: [] for h in HEADS}
        for a in imgs:
            inp = inputs(a)
            if "prefix" not in state:                                   # first call = unmodified image
                o = vm.generate(**inp, max_new_tokens=40, do_sample=False)
                gen = tok.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
                state["prefix"] = {}
                for h, key in [("ICM", "icm"), ("TE", "te")]:
                    mm = re.search(rf'"{key}"\s*:\s*"', gen)
                    state["prefix"][h] = gen[:mm.end()] if mm else None
            for h in HEADS:
                pre = state["prefix"][h]
                if pre is None:
                    out[h].append(np.full(4, 0.25)); continue
                ids = tok(pre, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
                full = torch.cat([inp["input_ids"], ids], 1)
                lg = vm(input_ids=full, attention_mask=torch.ones_like(full), pixel_values=inp["pixel_values"],
                        image_grid_thw=inp["image_grid_thw"]).logits[0, -1].float()
                first = [tok(l, add_special_tokens=False).input_ids[0] for l in LET]
                out[h].append(F.softmax(lg[first], 0).cpu().numpy())
        return {h: np.stack(v) for h, v in out.items()}
    vmaps = load_maps("vlm", 0)
    def run_vlm():
        for i, r in gold.iterrows():
            state.clear()
            one = gold.iloc[[i]]
            g_saved = globals()["gold"]; globals()["gold"] = one.reset_index(drop=True)
            run_model("vlm_s0", vlm_scorer, args.px, vmaps)
            globals()["gold"] = g_saved
            if i % 25 == 0:
                print(f"vlm {i}/{len(g_saved)}", flush=True)
            torch.cuda.empty_cache()
    run_vlm()

R = pd.DataFrame(rows_r); R.to_csv(EX / "deletion2_region.csv", index=False)
Mx = pd.DataFrame(rows_m); Mx.to_csv(EX / "deletion2_maps.csv", index=False)

def ci(x):
    x = np.asarray(x, float); b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return f"{x.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
pd.set_option("display.width", 220)
R["family"] = R.model.str.replace(r"_s\d", "", regex=True)
print("\n== 1. Region test: probability drop when the graded region vs an equal-area control is replaced")
out = []
for (fam, h), g in R.groupby(["family", "head"]):
    per = g.groupby("image")[["drop_target_blur", "drop_control_blur", "drop_target_mean", "drop_control_mean",
                              "flip_target_blur", "flip_control_blur"]].mean()
    out.append(dict(model=fam, head=h, n=len(per), target_blur=ci(per.drop_target_blur), control_blur=ci(per.drop_control_blur),
                    diff_blur=ci(per.drop_target_blur - per.drop_control_blur),
                    diff_mean=ci(per.drop_target_mean - per.drop_control_mean),
                    flip_target=f"{per.flip_target_blur.mean():.2f}", flip_control=f"{per.flip_control_blur.mean():.2f}",
                    shifted_controls=f"{(g.control == 'shifted').mean():.2f}"))
print(pd.DataFrame(out).to_string(index=False))
if len(Mx):
    Mx["family"] = Mx.model.str.replace(r"_s\d", "", regex=True)
    print(f"\n== 2. Map test: probability drop after removing {args.frac:.0%} of pixels (blur), equal area")
    out = []
    for (fam, h), g in Mx.groupby(["family", "head"]):
        per = g.groupby("image")[["drop_top", "drop_bottom", "drop_random", "drop_blocks"]].mean()
        out.append(dict(model=fam, head=h, n=len(per), top=ci(per.drop_top), bottom=ci(per.drop_bottom),
                        random=ci(per.drop_random), blocks=ci(per.drop_blocks), top_minus_random=ci(per.drop_top - per.drop_random)))
    print(pd.DataFrame(out).to_string(index=False))

# ---------------- 3. segmentation IoU with CIs (same held-out split as segment.py)
try:
    import urllib.parse
    from torchvision.models.segmentation import deeplabv3_resnet50
    SD = BASE / "data/saeedi"
    nn_ = lambda p: urllib.parse.unquote(p.name).lower()
    def find(folder, stem, tag):
        for p in (SD / folder).iterdir():
            if nn_(p).rsplit(".", 1)[0] == f"{stem} {tag}_mask":
                return p
    pairs = []
    for p in sorted((SD / "Images").iterdir()):
        stem = nn_(p).rsplit(".", 1)[0]; mm = {t: find(f"GT_{t}", stem, t.lower()) for t in ["ZP", "TE", "ICM"]}
        if all(mm.values()):
            pairs.append((p, mm))
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    idx = np.random.permutation(len(pairs)); val = idx[: max(1, len(pairs) // 5)]
    seg = deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=None)
    seg.classifier[4] = torch.nn.Conv2d(256, 4, 1); seg.aux_classifier = None
    seg.load_state_dict(torch.load(BASE / "segment/seg_model.pt", map_location="cpu")); seg.eval().to(dev)
    res = []
    for i in val:
        p, mm = pairs[i]
        g_ = np.asarray(Image.open(p).convert("L").resize((args.size, args.size), Image.BILINEAR), np.float32) / 255.0
        y = np.zeros((args.size, args.size), int)
        for kk, t in [(1, "ZP"), (2, "TE"), (3, "ICM")]:
            y[np.asarray(Image.open(mm[t]).convert("L").resize((args.size, args.size), Image.NEAREST)) > 127] = kk
        x = ((torch.from_numpy(g_)[None, None].repeat(1, 3, 1, 1) - MEAN) / STD).to(dev)
        with torch.no_grad():
            pr = seg(x)["out"].argmax(1)[0].cpu().numpy()
        res.append({c: ((pr == kk) & (y == kk)).sum() / max(((pr == kk) | (y == kk)).sum(), 1) for kk, c in [(1, "ZP"), (2, "TE"), (3, "ICM")]})
    Rs = pd.DataFrame(res); Rs.to_csv(EX / "seg_iou_per_image.csv", index=False)
    print(f"\n== 3. Segmentation IoU on {len(Rs)} held-out Saeedi images (mean of per-image IoU, 95% CI)")
    print({c: ci(Rs[c]) for c in Rs})
except Exception as e:
    print("segmentation CI skipped:", e)
