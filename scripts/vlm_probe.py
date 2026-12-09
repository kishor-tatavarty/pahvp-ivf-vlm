"""Explanation study, part 5: why does the VLM fail? Two causal tests on the 300 gold images.

Habit test (does it answer from the picture or from habit?)
  blank : the same question with a plain grey image
  swap  : the same question with a different embryo's image (fixed random derangement)
  -> if ICM/TE answers barely change, the picture is not driving them.
Resolution test (is the 24x24 compression the problem?)
  zoom  : a square crop around the segmented ICM (from segment.py), enlarged to 672 px;
          same prompt; only the ICM (and TE) answers are scored.
  -> if ICM agreement with the panel rises, the detail was being lost in compression.

The normal-image answers are read from the benchmark predictions (same model, prompt, greedy decoding).
Usage:  python scripts/vlm_probe.py --tag v3 [--limit 5]
Output: $PAHVP_IVF_ROOT/explain/vlm_probe.csv and printed summary
"""
import os, re, json, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--tag", default="v3")
ap.add_argument("--px", type=int, default=672)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--zoom_min", type=float, default=0.35, help="smallest crop side, as a share of the image")
args = ap.parse_args()

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
IMG = BASE / "data/kromp/Images"; OUT = BASE / "explain"; OUT.mkdir(exist_ok=True)
PROMPT = ("Grade this day-5 human blastocyst with the Gardner system. "
          "Expansion 1-5; ICM and TE A, B or C; if expansion is 1 or 2, ICM and TE are ND. "
          'Answer ONLY with JSON: {"expansion": <1-5>, "icm": "A|B|C|ND", "te": "A|B|C|ND"}')
INV = {"A": "0", "B": "1", "C": "2", "ND": "3"}
name = args.model.split("/")[-1]

proc = AutoProcessor.from_pretrained(args.model)
base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(base, BASE / "vlm" / f"lora_{name}_{args.tag}"); model.eval()

@torch.no_grad()
def ask(img):
    m = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
    t = proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[t], images=[img], return_tensors="pt").to("cuda")
    o = model.generate(**inp, max_new_tokens=40, do_sample=False)
    ans = proc.batch_decode(o[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    try:
        d = json.loads(re.search(r"\{.*?\}", ans, re.S).group(0))
        return str(int(d["expansion"]) - 1), INV.get(str(d["icm"]).upper(), "?"), INV.get(str(d["te"]).upper(), "?"), ans
    except Exception:
        return "", "", "", ans

S = np.load(BASE / "segment/kromp_masks.npz"); smask = dict(zip(S["images"], S["masks"]))
def zoom(name):
    im = Image.open(IMG / name).convert("RGB"); W, H = im.size
    m = smask[name] == 3
    if m.sum() == 0:
        return None
    ys, xs = np.nonzero(m); sy, sx = H / m.shape[0], W / m.shape[1]
    y0, y1, x0, x1 = ys.min() * sy, ys.max() * sy, xs.min() * sx, xs.max() * sx
    side = max(y1 - y0, x1 - x0) * 1.6; side = min(max(side, args.zoom_min * min(W, H)), min(W, H))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    top = int(np.clip(cy - side / 2, 0, H - side)); left = int(np.clip(cx - side / 2, 0, W - side))
    return im.crop((left, top, left + int(side), top + int(side))).resize((args.px, args.px), Image.BICUBIC)

split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
gold = split[split.role == "test"].reset_index(drop=True)
if args.limit:
    gold = gold.head(args.limit)
normal = pd.read_csv(BASE / "vlm" / f"finetuned_{name}_gold_{args.tag}_t0.0_r1.csv", dtype=str, keep_default_na=False)
normal = normal.set_index("Image")
rng = np.random.default_rng(0); n = len(gold)
perm = rng.permutation(n)
while np.any(perm == np.arange(n)) and n > 1:
    perm = rng.permutation(n)
grey = Image.new("RGB", (args.px, args.px), (128, 128, 128))

rows = []
for k, r in gold.iterrows():
    nm = normal.loc[r.Image]
    rec = dict(image=r.Image, EXP_gold=r.EXP, ICM_gold=r.ICM, TE_gold=r.TE,
               EXP_normal=nm.EXP_pred, ICM_normal=nm.ICM_pred.replace("ND", "3"), TE_normal=nm.TE_pred.replace("ND", "3"))
    conds = {"blank": grey,
             "swap": Image.open(IMG / gold.Image[perm[k]]).convert("RGB").resize((args.px, args.px)),
             "zoom": zoom(r.Image)}
    for c, img in conds.items():
        if img is None:
            continue
        e, i, t, raw = ask(img)
        rec.update({f"EXP_{c}": e, f"ICM_{c}": i, f"TE_{c}": t, f"raw_{c}": raw.strip()})
    rec["swap_source"] = gold.Image[perm[k]]
    rows.append(rec)
    if k % 25 == 0:
        print(f"probe {k}/{n}", flush=True)

D = pd.DataFrame(rows); D.to_csv(OUT / "vlm_probe.csv", index=False)

def qwk(y, p, K=3):
    y, p = np.asarray(y, int), np.asarray(p, int)
    O = np.zeros((K, K))
    for a, b in zip(y, p):
        O[a, b] += 1
    w = np.array([[(i - j) ** 2 for j in range(K)] for i in range(K)]) / (K - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    return 1 - (w * O).sum() / max((w * E).sum(), 1e-9)

out = []
for h in ["ICM", "TE"]:
    g = D[D[f"{h}_gold"].isin(["0", "1", "2"])]
    for c in ["normal", "blank", "swap", "zoom"]:
        col = f"{h}_{c}"
        if col not in g:
            continue
        x = g[g[col].isin(["0", "1", "2", "3"])]
        both = x[x[col].isin(["0", "1", "2"])]
        out.append(dict(head=h, condition=c, n=len(x),
                        agree_with_panel=(x[col] == x[f"{h}_gold"]).mean(),
                        kappa=qwk(both[f"{h}_gold"], both[col]) if len(both) > 5 else np.nan,
                        A_rate=(x[col] == "0").mean(),
                        same_as_normal=(x[col] == x[f"{h}_normal"]).mean() if c != "normal" else 1.0))
O = pd.DataFrame(out).round(3)
O.to_csv(OUT / "vlm_probe_summary.csv", index=False)
print("\n== VLM habit and resolution tests (images the panel graded A/B/C)")
print("   same_as_normal near 1 for blank/swap = the answer does not depend on the picture")
print(O.to_string(index=False))
