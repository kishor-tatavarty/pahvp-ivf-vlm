"""PAHVP-IVF: VLM as a visual grader (Qwen2.5-VL), pilot.

The VLM looks at the image itself and grades Gardner expansion, ICM and TE,
like an embryologist. Few-shot examples come ONLY from the clean training
set (arm B, seed 0, role=train); queries come from the gold test set.

Usage on the pod:
  python vlm_grade.py --mode zero --n 20 --repeats 3
  python vlm_grade.py --mode few  --n 20 --repeats 3
Output: /workspace/pahvp-ivf/vlm/<model>_<mode>_n<N>.csv + printed summary
"""
import os
import argparse, json, re, random, time
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
IMG = BASE / "data/kromp/Images"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--mode", choices=["zero", "few"], default="few")
ap.add_argument("--n", type=int, default=20, help="number of gold test images (0 = all 300)")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--temp", type=float, default=0.7)
ap.add_argument("--shots", type=int, default=6)
ap.add_argument("--px", type=int, default=448, help="image side in pixels sent to the model")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
random.seed(args.seed); torch.manual_seed(args.seed)

RULES = """You are an experienced clinical embryologist grading a day-5 human blastocyst image with the Gardner system.
Expansion (1-5): 1 early blastocyst, cavity less than half the embryo; 2 cavity at least half; 3 full blastocyst, cavity fills the embryo;
4 expanded, cavity larger than the early embryo and zona thinning; 5 hatching, trophectoderm herniating through the zona.
Inner cell mass (ICM): A many cells, tightly packed; B several cells, loosely grouped; C very few cells.
Trophectoderm (TE): A many cells forming a cohesive layer; B few cells forming a loose layer; C very few large cells.
If expansion is 1 or 2, ICM and TE are not yet gradable: answer ND for both.
Answer ONLY with JSON: {"expansion": <1-5>, "icm": "A|B|C|ND", "te": "A|B|C|ND"}"""

ICM_TXT = {0: "A", 1: "B", 2: "C", 3: "ND"}

def load_img(name):
    im = Image.open(IMG / name).convert("RGB")
    return im.resize((args.px, args.px))

def label_txt(r):
    return json.dumps({"expansion": int(r.EXP) + 1, "icm": ICM_TXT[int(r.ICM)], "te": ICM_TXT[int(r.TE)]})

# ---------- data ----------
split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
train = split[split.role == "train"]
gold = split[split.role == "test"].reset_index(drop=True)
gold = gold.sample(frac=1, random_state=args.seed).reset_index(drop=True)
if args.n:
    gold = gold.head(args.n)

shots = []
if args.mode == "few":
    # one example per expansion grade, then extra full blastocysts covering ICM/TE grades A, B, C
    for g in ["0", "1", "2", "3", "4"]:
        c = train[train.EXP == g]
        if len(c): shots.append(c.sample(1, random_state=args.seed).iloc[0])
    for q in ["1", "2"]:
        c = train[(train.EXP.isin(["2", "3"])) & (train.ICM == q)]
        if len(c) and len(shots) < args.shots + 2: shots.append(c.sample(1, random_state=args.seed).iloc[0])
    shots = shots[: max(args.shots, 1)]

def build(query_name):
    content = [{"type": "text", "text": RULES}]
    for i, s in enumerate(shots, 1):
        content += [{"type": "text", "text": f"\nExample {i}:"}, {"type": "image", "image": load_img(s.Image)},
                    {"type": "text", "text": f"Grade: {label_txt(s)}"}]
    content += [{"type": "text", "text": "\nNow grade this blastocyst:"}, {"type": "image", "image": load_img(query_name)}]
    return [{"role": "user", "content": content}]

def parse(txt):
    m = re.search(r"\{.*?\}", txt, re.S)
    if not m: return None
    try:
        d = json.loads(m.group(0))
        e = int(d.get("expansion")); i = str(d.get("icm")).upper(); t = str(d.get("te")).upper()
        inv = {"A": "0", "B": "1", "C": "2", "ND": "ND"}
        return str(e - 1), inv.get(i, "?"), inv.get(t, "?")
    except Exception:
        return None

# ---------- model ----------
proc = AutoProcessor.from_pretrained(args.model)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
model.eval()

rows, t0 = [], time.time()
for k, r in gold.iterrows():
    msgs = build(r.Image)
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    images = [c["image"] for c in msgs[0]["content"] if c["type"] == "image"]
    inputs = proc(text=[text], images=images, return_tensors="pt").to("cuda")
    for rep in range(args.repeats):
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60, do_sample=args.temp > 0, temperature=args.temp)
        ans = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        p = parse(ans)
        rows.append(dict(Image=r.Image, repeat=rep, raw=ans.strip().replace("\n", " "),
                         EXP_pred=p[0] if p else "", ICM_pred=p[1] if p else "", TE_pred=p[2] if p else "",
                         EXP_gold=r.EXP, ICM_gold=r.ICM, TE_gold=r.TE))
    print(f"{k+1}/{len(gold)} {r.Image} -> {rows[-1]['raw'][:80]} ({time.time()-t0:.0f}s)", flush=True)

out_dir = BASE / "vlm"; out_dir.mkdir(exist_ok=True)
name = args.model.split("/")[-1]
R = pd.DataFrame(rows)
R.to_csv(out_dir / f"{name}_{args.mode}_n{len(gold)}.csv", index=False)

# ---------- quick summary ----------
print(f"\n== {name} | {args.mode}-shot ({len(shots)} examples) | {len(gold)} gold images x {args.repeats} repeats")
print("unparseable answers:", int((R.EXP_pred == "").sum()))
for h in ["EXP", "ICM", "TE"]:
    m = (R[f"{h}_gold"] != "NA") & (R[f"{h}_gold"] != "")
    acc = (R.loc[m, f"{h}_pred"] == R.loc[m, f"{h}_gold"]).mean()
    agree = R.groupby("Image")[f"{h}_pred"].nunique().eq(1).mean()
    print(f"{h}: accuracy vs gold = {acc:.2f} | same answer in all repeats = {agree:.2f}")
print("pred distribution ICM:", R.ICM_pred.value_counts().to_dict())
