"""Explanation study, part 3: the fine-tuned VLM (Qwen2.5-VL-7B + LoRA "v3", seed 0).

Per gold test image:
 1. Grade it exactly as in the benchmark (greedy, JSON prompt).
 2. Heat map per head (EXP, ICM, TE): gradient x input on the vision encoder's output tokens
    (24x24 for a 672-px image) for the log-probability of the grade token the model wrote,
    teacher-forcing its own answer. Saved at 40x40 under the key "gradcam_<head>" so
    anatomy.py can score it like the CNN maps (method label: grad x input).
 3. Deletion test on the same maps: remove the top-k% pixels (image-mean fill) and record the
    probability of the same grade token; random ordering as baseline.
 4. Written reasons: the base model (adapter switched off) is told the grade and asked to say
    what supports it and WHERE the ICM is. The stated location is compared with the ICM
    position from segment.py (3x3 grid: upper/middle/lower x left/centre/right).

Outputs in $PAHVP_IVF_ROOT/explain/: maps_vlm_s0.npz, faith_vlm_s0.csv, vlm_reasons.csv
Usage:  python scripts/explain_vlm.py --tag v3 [--limit 5]
"""
import os, re, json, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--tag", default="v3")
ap.add_argument("--px", type=int, default=672)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--no_reasons", action="store_true")
args = ap.parse_args()

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
IMG = BASE / "data/kromp/Images"; OUT = BASE / "explain"; OUT.mkdir(exist_ok=True)
HEADS = ["EXP", "ICM", "TE"]; FRACS = [0.0, 0.05, 0.10, 0.20, 0.40, 0.60]; G = 40
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
PROMPT = ("Grade this day-5 human blastocyst with the Gardner system. "
          "Expansion 1-5; ICM and TE A, B or C; if expansion is 1 or 2, ICM and TE are ND. "
          'Answer ONLY with JSON: {"expansion": <1-5>, "icm": "A|B|C|ND", "te": "A|B|C|ND"}')
REASON = ("This day-5 human blastocyst was graded expansion {e}, inner cell mass (ICM) {i}, trophectoderm (TE) {t}. "
          "In two short sentences: (1) say where the ICM is in the image (e.g. upper left, centre, lower right) and "
          "what about it supports grade {i}; (2) say what about the trophectoderm supports grade {t}.")

name = args.model.split("/")[-1]
proc = AutoProcessor.from_pretrained(args.model)
base = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(base, BASE / "vlm" / f"lora_{name}_{args.tag}"); model.eval()
for p in model.parameters():
    p.requires_grad_(False)
visual = next(m for n, m in model.named_modules() if n.endswith("visual") and hasattr(m, "merger"))
cap = {}
def hook(mod, inp, out):
    cap["emb"] = out
    if out.requires_grad:
        out.retain_grad()
visual.register_forward_hook(hook)

def load(name):
    return Image.open(IMG / name).convert("RGB").resize((args.px, args.px))

def chat(img, text):
    m = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}]
    t = proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    return proc(text=[t], images=[img], return_tensors="pt").to("cuda")

def value_positions(gen_ids):
    """token index (within gen_ids) of the first token of each grade value"""
    toks = [proc.tokenizer.decode(gen_ids[:j + 1]) for j in range(len(gen_ids))]
    text = toks[-1]
    pats = {"EXP": r'"expansion"\s*:\s*"?(\d)', "ICM": r'"icm"\s*:\s*"(\w+)"', "TE": r'"te"\s*:\s*"(\w+)"'}
    pos = {}
    for h, pat in pats.items():
        m = re.search(pat, text)
        if not m:
            return None
        c = m.start(1)
        pos[h] = next(j for j, s in enumerate(toks) if len(s) > c)
    return pos, text

def token_probs(img, full_ids, plen, pos, grad=False):
    inp = chat(img, PROMPT)
    pv = inp["pixel_values"]
    if grad:
        pv = pv.clone().requires_grad_(True)
    with torch.set_grad_enabled(grad):
        o = model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids), pixel_values=pv,
                  image_grid_thw=inp["image_grid_thw"])
    lp = {}
    for h, j in pos.items():
        t = plen + j
        lp[h] = F.log_softmax(o.logits[0, t - 1].float(), -1)[full_ids[0, t]]
    return lp, inp["image_grid_thw"][0]

def grad_maps(img, full_ids, plen, pos):
    lp, thw = token_probs(img, full_ids, plen, pos, grad=True)
    gh, gw = int(thw[1]) // 2, int(thw[2]) // 2
    maps = {}
    for k, h in enumerate(HEADS):
        model.zero_grad(set_to_none=True)
        if cap["emb"].grad is not None:
            cap["emb"].grad = None
        lp[h].backward(retain_graph=k < len(HEADS) - 1)
        e, g = cap["emb"].detach().float(), cap["emb"].grad.float()
        a = F.relu((e * g).sum(-1)).reshape(1, 1, gh, gw)
        a = F.interpolate(a, size=(G, G), mode="bilinear", align_corners=False)[0, 0]
        maps[h] = (a / (a.max() + 1e-8)).cpu().numpy()
    return maps, {h: float(v.exp()) for h, v in lp.items()}

@torch.no_grad()
def deletion(img, full_ids, plen, pos, maps, rng):
    arr = np.asarray(img, np.float32); H = arr.shape[0]; fill = arr.mean((0, 1)); rows = []
    rand = rng.permutation(H * H)
    for h in HEADS:
        up = F.interpolate(torch.from_numpy(maps[h])[None, None], size=(H, H), mode="bilinear",
                           align_corners=False)[0, 0].numpy().ravel()
        for meth, order in [("gradxinput", np.argsort(-(up + 1e-6 * rng.random(up.size)))), ("random", rand)]:
            curve = []
            for f in FRACS:
                a = arr.copy().reshape(-1, 3); a[order[: int(f * H * H)]] = fill
                im = Image.fromarray(a.reshape(arr.shape).astype(np.uint8))
                lp, _ = token_probs(im, full_ids, plen, {h: pos[h]})
                curve.append(float(lp[h].exp()))
            rows.append(dict(method=meth, head=h, auc=float(TRAPZ(curve, FRACS) / FRACS[-1]),
                             **{f"p{int(round(f * 100))}": v for f, v in zip(FRACS, curve)}))
    return rows

# ICM position from segment.py masks (3x3 grid)
S = np.load(BASE / "segment/kromp_masks.npz"); smask = dict(zip(S["images"], S["masks"]))
def icm_place(n):
    m = smask[n] == 3
    if m.sum() == 0:
        return None
    ys, xs = np.nonzero(m); cy, cx = ys.mean() / m.shape[0], xs.mean() / m.shape[1]
    v = "upper" if cy < 1 / 3 else "lower" if cy > 2 / 3 else "middle"
    hz = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre"
    return v, hz
WORDS = {"upper": ["upper", "top"], "lower": ["lower", "bottom"], "left": ["left"], "right": ["right"],
         "centre": ["centre", "center", "central", "middle"]}
def stated_place(txt):
    s = txt.lower().split("(2)")[0]
    return {k for k, ws in WORDS.items() if any(re.search(rf"\b{w}\b", s) for w in ws)}
def place_match(stated, true):
    """the stated vertical and horizontal position must both agree with the segmented ICM centroid;
    'centre' alone claims the middle on any axis not otherwise named"""
    if not stated or true is None:
        return np.nan
    v, hz = true
    cv = "upper" if "upper" in stated else "lower" if "lower" in stated else "middle" if "centre" in stated else None
    ch = "left" if "left" in stated else "right" if "right" in stated else "centre" if "centre" in stated else None
    checks = [x == y for x, y in [(cv, v), (ch, hz)] if x is not None]
    return float(all(checks)) if checks else np.nan

split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
gold = split[split.role == "test"].reset_index(drop=True)
if args.limit:
    gold = gold.head(args.limit)
rng = np.random.default_rng(0)
store = {f"gradcam_{h}": [] for h in HEADS}; faith, reasons, names = [], [], []
LET = {"A": "A", "B": "B", "C": "C", "ND": "ND"}
for k, r in gold.iterrows():
    img = load(r.Image)
    inp = chat(img, PROMPT); plen = inp["input_ids"].shape[1]
    with torch.no_grad():
        o = model.generate(**inp, max_new_tokens=40, do_sample=False)
    gen = o[0, plen:]
    vp = value_positions(gen.tolist())
    if vp is None:
        print("unparseable answer for", r.Image); continue
    pos, ans = vp
    maps, prob = grad_maps(img, o, plen, pos)
    names.append(r.Image)
    for h in HEADS:
        store[f"gradcam_{h}"].append(maps[h].astype(np.float16))
    for row in deletion(img, o, plen, pos, maps, rng):
        row.update(image=r.Image, model="vlm", seed=0); faith.append(row)
    rec = dict(image=r.Image, answer=ans.strip(), **{f"p_{h}": prob[h] for h in HEADS})
    if not args.no_reasons:
        try:
            d = json.loads(re.search(r"\{.*?\}", ans, re.S).group(0))
            q = REASON.format(e=d["expansion"], i=d["icm"], t=d["te"])
            ri = chat(img, q)
            with torch.no_grad(), model.disable_adapter():
                ro = model.generate(**ri, max_new_tokens=120, do_sample=False)
            txt = proc.batch_decode(ro[:, ri["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        except Exception as ex:
            txt = f"ERROR {ex}"
        true = icm_place(r.Image); st = stated_place(txt)
        rec.update(reason=txt, icm_true_place=" ".join(true) if true else "", icm_stated=" ".join(sorted(st)),
                   icm_place_match=place_match(st, true), icm_gold=r.ICM, te_gold=r.TE)
    reasons.append(rec)
    if k % 10 == 0:
        print(f"vlm {k}/{len(gold)} {ans.strip()}", flush=True)

np.savez_compressed(OUT / "maps_vlm_s0.npz", images=np.array(names), **{k: np.stack(v) for k, v in store.items()})
F_ = pd.DataFrame(faith); F_.to_csv(OUT / "faith_vlm_s0.csv", index=False)
R_ = pd.DataFrame(reasons); R_.to_csv(OUT / "vlm_reasons.csv", index=False)
print("\n== VLM deletion AUC (lower = more faithful)")
print(F_.pivot_table(index="head", columns="method", values="auc").round(3).to_string())
if "icm_place_match" in R_:
    g = R_[R_.icm_gold.isin(["0", "1", "2"])]
    base = (g.icm_true_place == "middle centre").mean()          # what always answering "centre" would score
    first = g.reason.str.split(r"\(2\)").str[0].str.lower().str.replace(r"[^a-z ]", "", regex=True).str.split().str[:12].str.join(" ")
    print(f"\n== Written reasons (ICM-gradable images, n={len(g)}): location stated in {g.icm_stated.ne('').mean():.0%}; "
          f"stated location matches segmented ICM in {g.icm_place_match.mean():.0%} of those "
          f"(baseline: always saying 'centre' would match {base:.0%})")
    print("stated locations:", g.icm_stated.value_counts().to_dict())
    print(f"repetition: {first.nunique()} distinct opening phrases (first 12 words of the ICM sentence) across {len(g)} images; "
          f"most common used {first.value_counts().iloc[0]} times")
    print(g[["image", "answer", "reason"]].head(5).to_string(index=False))
