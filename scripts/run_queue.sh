#!/bin/bash
# Paper experiments queue (about 4 h on an H100). Start from the repo root with:
#   export PAHVP_IVF_ROOT=/workspace/pahvp-ivf   # where data/, splits/, runs/ and vlm/ live
#   nohup bash scripts/run_queue.sh > queue.txt 2>&1 &
# Progress:  cat scripts/logs/status.txt        Results at the end: scripts/logs/summary.txt
cd "$(dirname "$0")"; mkdir -p logs
export PAHVP_IVF_ROOT=${PAHVP_IVF_ROOT:-/workspace/pahvp-ivf}
S=logs/status.txt; say(){ echo "$(date '+%H:%M') $*" | tee -a $S; }
export HF_HOME=${HF_HOME:-/workspace/hf_cache}

say "installing packages"
pip install -q pandas openpyxl "transformers==4.51.3" peft accelerate
pip uninstall -y -q kernels 2>/dev/null
export HF_HUB_OFFLINE=1

python gold_folds.py
say "CNN gold CV started (background)"
( python cnn_goldcv.py > logs/cnn_goldcv.txt 2>&1; echo "$(date '+%H:%M') CNN gold CV finished" >> $S ) &

V="python finetune_vlm.py --vision_lora 0 --balance 1 --px 672"
SILVER=$PAHVP_IVF_ROOT/vlm/lora_Qwen2.5-VL-7B-Instruct_v3
for f in 0 1 2 3 4; do
  say "VLM silver->gold fold $f"; $V --gold_fold $f --init_adapter $SILVER --epochs 2 --lr 5e-5 --tag gcv_sg_f$f > logs/gcv_sg_f$f.txt 2>&1
  say "VLM gold-only fold $f";    $V --gold_fold $f --epochs 3 --tag gcv_go_f$f > logs/gcv_go_f$f.txt 2>&1
done
for s in 1 2; do
  say "VLM silver seed $s"; $V --seed $s --tag v3s$s > logs/v3s$s.txt 2>&1
done
for s in 0 1 2; do
  say "VLM vision LoRA 1e-5 seed $s"
  python finetune_vlm.py --vision_lora 1 --lr_vision 1e-5 --balance 1 --px 672 --seed $s --tag vl1e5s$s > logs/vl1e5s$s.txt 2>&1
done
wait
python goldcv_summary.py > logs/summary.txt 2>&1
say "ALL DONE - see logs/summary.txt"
