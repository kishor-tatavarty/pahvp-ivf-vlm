"""PAHVP-IVF: fine-tune a VLM (Qwen2.5-VL) on the SAME silver training images as the CNN,
then test on the SAME 300 gold images.

Train: splits/B_seed0.csv role=train (clean, patient-grouped). Val loss: role=val.
LoRA on the language model only; vision tower frozen.

Usage on the pod:
  python finetune_vlm.py                      # train 7B, then evaluate on gold (greedy)
  python finetune_vlm.py --eval_only          # evaluate an existing adapter
  python finetune_vlm.py --eval_repeats 3 --eval_temp 0.7   # extra: variability check
Output: /workspace/pahvp-ivf/vlm/lora_<model>/ (adapter), gold predictions CSV, summary
"""
import os
import argparse, json, re, random, time, math
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model, PeftModel

BASE = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
IMG = BASE / "data/kromp/Images"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--px", type=int, default=672)
ap.add_argument("--vision_lora", type=int, default=1, help="1 = also train the vision encoder (LoRA)")
ap.add_argument("--balance", type=int, default=1, help="1 = class-balanced sampling on ICM/TE")
ap.add_argument("--tag", default="v2")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval_only", action="store_true")
ap.add_argument("--eval_repeats", type=int, default=1)
ap.add_argument("--eval_temp", type=float, default=0.0)
ap.add_argument("--gold_fold", type=int, default=-1, help=">=0: train on the other 4 gold folds, test on this one")
ap.add_argument("--init_adapter", default="", help="start from an existing adapter (silver -> gold)")
ap.add_argument("--lr_vision", type=float, default=0.0, help="learning rate for vision LoRA (0 = same as --lr)")
args = ap.parse_args()
random.seed(args.seed); torch.manual_seed(args.seed)

PROMPT = ("Grade this day-5 human blastocyst with the Gardner system. "
          "Expansion 1-5; ICM and TE A, B or C; if expansion is 1 or 2, ICM and TE are ND. "
          'Answer ONLY with JSON: {"expansion": <1-5>, "icm": "A|B|C|ND", "te": "A|B|C|ND"}')
TXT = {"0": "A", "1": "B", "2": "C", "3": "ND", "ND": "ND"}
INV = {"A": "0", "B": "1", "C": "2", "ND": "ND"}

def load_img(name):
    return Image.open(IMG / name).convert("RGB").resize((args.px, args.px))

def answer(r):
    return json.dumps({"expansion": int(r.EXP) + 1, "icm": TXT[r.ICM], "te": TXT[r.TE]})

def msgs(img, ans=None):
    m = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
    if ans is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": ans}]})
    return m

def parse(txt):
    m = re.search(r"\{.*?\}", txt, re.S)
    if not m: return None
    try:
        d = json.loads(m.group(0))
        return str(int(d["expansion"]) - 1), INV.get(str(d["icm"]).upper(), "?"), INV.get(str(d["te"]).upper(), "?")
    except Exception:
        return None

split = pd.read_csv(BASE / "splits/B_seed0.csv", dtype=str, keep_default_na=False)
train, val, gold = (split[split.role == r].reset_index(drop=True) for r in ["train", "val", "test"])
if args.gold_fold >= 0:   # gold cross-validation: patient-grouped folds from gold_folds.py
    gf = pd.read_csv(BASE / "splits/gold_folds.csv", dtype=str, keep_default_na=False)
    gold["fold"] = gold.Image.map(dict(zip(gf.Image, gf.fold.astype(int))))
    train = gold[gold.fold != args.gold_fold]
    train = train[(train.EXP != "NA") & (train.ICM != "NA") & (train.TE != "NA")].reset_index(drop=True)
    gold = gold[gold.fold == args.gold_fold].reset_index(drop=True)
    val = val.iloc[:0]
    print(f"gold fold {args.gold_fold}: train {len(train)} gold images, test {len(gold)}", flush=True)
name = args.model.split("/")[-1]
out = BASE / "vlm"; out.mkdir(exist_ok=True)
adir = out / f"lora_{name}_{args.tag}"

proc = AutoProcessor.from_pretrained(args.model)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")

def encode(r, with_answer=True):
    img = load_img(r.Image)
    full = proc.apply_chat_template(msgs(img, answer(r)), tokenize=False)
    prompt = proc.apply_chat_template(msgs(img), tokenize=False, add_generation_prompt=True)
    enc = proc(text=[full], images=[img], return_tensors="pt")
    plen = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone(); labels[:, :plen] = -100
    enc["labels"] = labels
    return {k: v.to("cuda") for k, v in enc.items()}

if not args.eval_only:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    tm = r".*model\.language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|.*model\.layers.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    if args.vision_lora:
        tm += r"|.*visual\.blocks.*\.(qkv|attn\.proj|gate_proj|up_proj|down_proj)"
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print("continuing from", args.init_adapter, flush=True)
    else:
        cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=tm)
        model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    lang = [p for n, p in model.named_parameters() if p.requires_grad and "visual" not in n]
    vis = [p for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    groups = [{"params": lang, "lr": args.lr}] + ([{"params": vis, "lr": args.lr_vision or args.lr}] if vis else [])
    print("lr language", args.lr, "| lr vision", (args.lr_vision or args.lr) if vis else "frozen", flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    steps = math.ceil(len(train) * args.epochs / args.accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.05)
    best, t0, step = 1e9, time.time(), 0
    for ep in range(args.epochs):
        model.train(); run = 0
        if args.balance:
            ci, ct = train.ICM.value_counts(), train.TE.value_counts()
            w = [(1 / ci[a]) ** 0.5 * (1 / ct[b]) ** 0.5 for a, b in zip(train.ICM, train.TE)]
            order = random.choices(range(len(train)), weights=w, k=len(train))
        else:
            order = list(range(len(train))); random.shuffle(order)
        for i, j in enumerate(order):
            loss = model(**encode(train.iloc[j])).loss / args.accum
            loss.backward(); run += loss.item()
            if ep == 0 and i == 0 and args.vision_lora:
                vis = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
                got = sum(1 for _, g in vis if g is not None and g.abs().sum() > 0)
                print(f"CHECK vision LoRA tensors receiving gradient: {got}/{len(vis)}", flush=True)
            if (i + 1) % args.accum == 0 or i == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                if step < steps - 1: sched.step()
                step += 1
            if (i + 1) % 200 == 0:
                print(f"ep{ep} {i+1}/{len(order)} loss={run*args.accum/(i+1):.3f} ({time.time()-t0:.0f}s)", flush=True)
        if len(val) == 0:   # gold CV: no val set, keep the last epoch
            model.save_pretrained(adir); print(f"== epoch {ep} saved adapter ({time.time()-t0:.0f}s)", flush=True); continue
        model.eval(); vl = 0
        with torch.no_grad():
            for _, r in val.iterrows(): vl += model(**encode(r)).loss.item()
        vl /= len(val)
        print(f"== epoch {ep} val_loss={vl:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if vl < best:
            best = vl; model.save_pretrained(adir); print("   saved adapter", flush=True)
    model = model.base_model.model if hasattr(model, "base_model") else model
    del model; torch.cuda.empty_cache()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")

model = PeftModel.from_pretrained(model, adir); model.eval()

# ---------- evaluate on gold ----------
rows, t0 = [], time.time()
for k, r in gold.iterrows():
    img = load_img(r.Image)
    text = proc.apply_chat_template(msgs(img), tokenize=False, add_generation_prompt=True)
    inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
    for rep in range(args.eval_repeats):
        with torch.no_grad():
            o = model.generate(**inp, max_new_tokens=40, do_sample=args.eval_temp > 0,
                               temperature=args.eval_temp if args.eval_temp > 0 else None)
        ans = proc.batch_decode(o[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        p = parse(ans)
        rows.append(dict(Image=r.Image, repeat=rep, raw=ans.strip(), EXP_pred=p[0] if p else "", ICM_pred=p[1] if p else "",
                         TE_pred=p[2] if p else "", EXP_gold=r.EXP, ICM_gold=r.ICM, TE_gold=r.TE))
    if (k + 1) % 50 == 0: print(f"eval {k+1}/{len(gold)} ({time.time()-t0:.0f}s)", flush=True)

R = pd.DataFrame(rows)
tag = f"{args.tag}_t{args.eval_temp}_r{args.eval_repeats}"
R.to_csv(out / f"finetuned_{name}_gold_{tag}.csv", index=False)
print(f"\n== fine-tuned {name} on {len(gold)} gold images | temp {args.eval_temp} x {args.eval_repeats}")
print("unparseable:", int((R.EXP_pred == "").sum()))
for h in ["EXP", "ICM", "TE"]:
    m = R[f"{h}_gold"] != "NA"
    acc = (R.loc[m, f"{h}_pred"] == R.loc[m, f"{h}_gold"]).mean()
    same = R.groupby("Image")[f"{h}_pred"].nunique().eq(1).mean()
    print(f"{h}: accuracy vs gold = {acc:.3f} | same answer in all repeats = {same:.2f} | pred dist = {R[f'{h}_pred'].value_counts().to_dict()}")
