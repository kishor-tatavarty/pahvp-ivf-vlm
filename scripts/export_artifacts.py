"""Export the release artifacts from the experiment volume.

1. Writes release_extra.zip with every split file (all arms and seeds) and the
   per-run CNN metrics, for the GitHub repository.
2. If HF_REPO and HF_TOKEN are set, uploads the LoRA adapters (vlm/lora_*) and
   the CNN checkpoints (runs/*/model.pt) to that Hugging Face model repository.
   Images and label files under data/ are never uploaded.

Usage (on a pod with the volume mounted):
    export PAHVP_IVF_ROOT=/workspace/pahvp-ivf
    export HF_REPO=<hf-user>/pahvp-ivf-vlm-weights   # optional
    export HF_TOKEN=<write token>                     # optional
    python export_artifacts.py
"""
import os, zipfile
from pathlib import Path

ROOT = Path(os.environ.get("PAHVP_IVF_ROOT", "/workspace/pahvp-ivf"))
out = ROOT / "release_extra.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted((ROOT / "splits").glob("*")):
        if p.is_file():
            z.write(p, f"splits/{p.name}")
    for p in sorted((ROOT / "runs").glob("*/metrics.json")):
        z.write(p, f"results/cnn_runs/{p.parent.name}/metrics.json")
print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")

adapters = sorted(d for d in (ROOT / "vlm").glob("lora_*") if (d / "adapter_config.json").exists())
ckpts = sorted((ROOT / "runs").glob("*/model.pt"))
size = lambda ps: sum(f.stat().st_size for p in ps for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file()) / 1e9
print(f"{len(adapters)} adapters ({size(adapters):.1f} GB), {len(ckpts)} CNN checkpoints ({size(ckpts):.1f} GB)")
for d in adapters:
    print("  ", d.name)

repo, token = os.environ.get("HF_REPO"), os.environ.get("HF_TOKEN")
if not (repo and token):
    print("HF_REPO/HF_TOKEN not set: skipping upload")
    raise SystemExit
from huggingface_hub import HfApi
api = HfApi(token=token)
api.create_repo(repo, repo_type="model", exist_ok=True)
for d in adapters:
    api.upload_folder(folder_path=d, path_in_repo=f"vlm_adapters/{d.name}", repo_id=repo,
                      allow_patterns=["adapter_*", "*.json", "*.model", "*.txt"])
    print("uploaded", d.name, flush=True)
for p in ckpts:
    api.upload_file(path_or_fileobj=str(p), path_in_repo=f"cnn_checkpoints/{p.parent.name}/model.pt", repo_id=repo)
    print("uploaded", p.parent.name, flush=True)
print("done: https://huggingface.co/" + repo)
