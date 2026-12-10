# Consistency Is Not Correctness: Grading Agreement and Explanation Grounding in CNNs and Vision–Language Models for Gardner Blastocyst Grading

Code, splits, predictions and evaluation outputs for the paper:

> V. S. Kishor Tatavarty. *Consistency Is Not Correctness: Benchmarking Grading Agreement and Explanation Grounding in CNNs and Vision–Language Models for Gardner Blastocyst Grading.* arXiv preprint, 2026. (arXiv link to be added)

We compare a ConvNeXt-Tiny CNN, a re-implemented CNN–LSTM (Kodali et al., arXiv:2506.06680) and a LoRA-fine-tuned Qwen2.5-VL (7B and 32B) on per-criterion Gardner grading (expansion, ICM, TE) using the public Kromp dataset. All models learn from the same single-embryologist "silver" labels and are scored by agreement with an expert-panel consensus on the same 300 "gold" test images. "Correct" throughout means agreement with that panel consensus, not biological truth.

The paper (PDF and LaTeX source) is in [`paper/`](paper/).

## Main results

Primary benchmark: silver training, untouched gold test set. Mean over seeds; κ is quadratic-weighted.

| Model | Runs | EXP acc | ICM acc | TE acc | ICM κ | TE κ |
| --- | --- | --- | --- | --- | --- | --- |
| CNN ConvNeXt-T | 5 | 0.815 | 0.729 | 0.680 | 0.342 | 0.551 |
| VLM Qwen2.5-VL-7B | 3 | 0.699 | 0.610 | 0.523 | 0.068 | 0.110 |
| VLM Qwen2.5-VL-32B | 1 | 0.718 | 0.613 | 0.528 | 0.046 | 0.118 |
| CNN–LSTM (re-implemented) | 5 | 0.721 | 0.647 | 0.557 | 0.000 | 0.007 |

Matched comparison on the identical seed-0 training images (975 images): CNN ICM κ 0.40, VLM ICM κ −0.00.

What the experiments show:

- **Accuracy hides missing discrimination.** The VLM's ICM accuracy looks reasonable, but its κ is near zero because it grades almost every embryo "A". The CNN–VLM ICM κ difference is 0.27 (patient-clustered bootstrap 95% CI 0.19–0.37).
- **Gold fine-tuning improved the CNN, not the VLM, in an exploratory analysis.** Continued training on expert labels (5-fold cross-validation on the test cohort) raised the CNN's ICM κ from 0.34 to 0.49; the single VLM run did not improve. This step adds training on new images as well as better labels, so it does not isolate label quality.
- **A linear probe can read grade signal from the VLM's frozen vision encoder** (ICM κ 0.29, similar to a probe on an ImageNet CNN), yet the fine-tuned model's written grades do not reflect it. This motivates testing a classifier head on those features; it does not show the generative decoder can use them.
- **Consistency is not correctness.** One configuration gave the same grade to all 300 images while being perfectly repeatable under greedy decoding.
- **Second opinion.** For ICM and TE, referring VLM–CNN disagreements sent fewer CNN errors to review than a confidence threshold at the same review rate.
- **Patient overlap.** Three training arms with different train–test patient overlap gave similar CNN macro-F1 (0.612–0.616). Patient IDs were inferred from filenames and this comparison has no interval, so it does not show that overlap has no effect.

### Where the models look (explanation study)

ICM and TE were located on the gold images with a DeepLabV3 model trained on the independent Saeedi et al. (2017) masks (held-out IoU: ICM 0.81, TE 0.75). All intervals are patient-clustered and paired.

- **The CNN's ICM grade depends on the ICM.** Its Grad-CAM put 0.45 of its weight on the ICM, 0.22 above a location-matched shuffle null (95% CI 0.19–0.25; the primary test). Blurring the ICM lowered its confidence 0.17 more than blurring an equal-area region of the same embryo (0.15–0.20).
- **The VLM's ICM map was weakly grounded and not faithful.** Excess over the null was 0.04; it did not beat an embryo-centred Gaussian, and its lowest-ranked pixels mattered more than its highest-ranked ones. Its outputs were image-conditioned (a grey image changed them), but enlarging the ICM did not help.
- **TE grounding was weak for every model.** The CNN's TE Grad-CAM did not beat the null; other TE maps exceeded it by at most 0.05.
- **The CNN–LSTM's maps did not follow the ICM**, and it graded almost every expanded embryo ICM A.
- **Rationales.** The base VLM, told the grade, located the ICM correctly as often as always answering "centre" (51% vs 52%).

## Repository layout

```
paper/                 manuscript PDF, LaTeX source, bibliography, figures
scripts/               the full pipeline (see below)
config/                grading policy used by the scripts
splits/                split files (see "Splits")
results/predictions/   per-image predictions on the 300 gold images: CNN (all modes, seeds) and every VLM run
results/cnn_runs/      per-run CNN predictions and metrics for leakage arms A, B, C x 5 seeds
results/tables/        summary tables, bootstrap CIs, probe results, second-opinion results
results/explain/       explanation study: per-image anatomy, deletion, shuffle-null, VLM probe and rationale results
results/segment/       segmentation IoU on held-out Saeedi images
```

### Reproduce the paper's statistics without a GPU

```bash
pip install numpy pandas
python scripts/bootstrap_ci.py results/predictions     # CIs, matched seed-0 comparison, ND counts, second opinion
```

This overwrites `results/predictions/bootstrap_ci.csv` with the same numbers. For the explanation study:

```bash
python scripts/explain_stats.py      # anatomy, shuffle-null, deletion and rationale statistics (Tables 6-7)
```

### Splits

`splits/` holds every split used in the paper: `{A,B,C}_seed{0-4}.csv` list each image with its role (train, val, calib, test) for the three training arms (A leaky, B clean, C size-matched) and five seeds; `gold_folds.csv` gives the patient-grouped 5-fold assignment of the 300 gold images; `split_report.txt` summarises pool sizes and patient overlap. The VLM runs and the matched comparison use `B_seed0.csv` (975 training images). `scripts/make_splits.py` regenerates them from the dataset.

### Trained weights

LoRA adapters for every VLM run (19 adapters) and the 15 CNN checkpoints (arms A, B, C x 5 seeds) are on Hugging Face: **https://huggingface.co/kishor-tatavarty/pahvp-ivf-vlm-weights**

- `vlm_adapters/lora_<model>_<tag>/`: tags match the prediction files in `results/predictions/` (`v3`, `v3s1`, `v3s2` = silver, 3 seeds; `vl1e5s*` = vision LoRA 1e-5; `v3_32b` = 32B; `gcv_sg_f*` / `gcv_go_f*` = gold cross-validation folds; `v2` = the collapsed run; untagged = first pilot run).
- `cnn_checkpoints/<arm>_seed<k>/model.pt`: ConvNeXt-Tiny state dicts for `scripts/train.py`.

`scripts/export_artifacts.py` exported them from the experiment volume.

## Data

The images and labels are from Kromp et al., *Scientific Data* 10:271 (2023), [doi:10.1038/s41597-023-02182-3](https://doi.org/10.1038/s41597-023-02182-3). No images are redistributed here. The ICM/TE segmentation model was trained on the blastocyst dataset of Saeedi et al., *Automatic identification of human blastocyst components via texture*, IEEE TBME 64(12), 2017, obtained from the authors; that dataset is not redistributed and should be requested from them. The prediction files include the dataset's labels next to each prediction for convenience; those labels belong to the dataset authors and remain under the dataset's terms.

To rerun the experiments, download the dataset and set one environment variable pointing to a working folder:

```
$PAHVP_IVF_ROOT/data/kromp/Images/   # the 2,344 PNG images
$PAHVP_IVF_ROOT/data/kromp/          # silver and gold label files
```

```bash
export PAHVP_IVF_ROOT=/path/to/workdir      # default: /workspace/pahvp-ivf
pip install -r requirements.txt
```

All scripts read and write under `$PAHVP_IVF_ROOT` (`splits/`, `runs/`, `vlm/`, `goldcv/`).

We used one NVIDIA H100 (80 GB) for the VLM runs and an A40 for the CNN runs. The 7B VLM fits in 48 GB; the 32B model needs about 80 GB of GPU memory and about 65 GB of disk for its weights.

## Pipeline (`scripts/`)

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `audit.py` | Parses patient IDs, repairs Excel-mangled clinical values, measures train/test patient overlap |
| 2 | `make_splits.py` | Builds training arms A (leaky), B (clean), C (size-matched) x 5 seeds, patient-grouped 70/15/15 |
| 3 | `train.py` | ConvNeXt-Tiny with three heads (EXP, ICM, TE) for every arm and seed |
| 4 | `analyze.py`, `conf_err_detail.py` | Temperature scaling, calibration, confident errors |
| 5 | `vlm_grade.py` | Zero-shot and few-shot VLM grading |
| 6 | `finetune_vlm.py` | LoRA fine-tuning of Qwen2.5-VL on the same silver images; evaluation on gold. Options: `--vision_lora`, `--lr_vision`, `--gold_fold`, `--init_adapter`, `--seed` |
| 7 | `disagree.py` | Second-opinion test: VLM–CNN disagreement vs confidence referral |
| 8 | `gold_folds.py`, `cnn_goldcv.py` | Exploratory patient-grouped 5-fold cross-validation on the gold set (silver, silver→gold, gold only) |
| 9 | `linear_probe.py`, `quick_probe.py` | Linear probes on frozen Qwen2.5-VL and ConvNeXt features |
| 10 | `goldcv_summary.py` | Summary table: accuracy, macro-F1, quadratic-weighted κ, A-rate |
| 11 | `bootstrap_ci.py` | Patient-clustered bootstrap 95% CIs, matched seed-0 comparison, second-opinion statistics |
| 12 | `train.py --arch cnnlstm` | CNN–LSTM re-implementation, arm B x 5 seeds |
| 13 | `explain.py`, `explain_blur.py` | Grad-CAM and LIME maps, deletion curves (mean and blur fill) |
| 14 | `segment.py` | DeepLabV3 trained on Saeedi et al. masks, applied to the gold images |
| 15 | `anatomy.py`, `robust.py`, `shuffle_paired.py` | Energy, pointing, centre/embryo-centre/shuffle nulls, paired patient-clustered tests, expansion association |
| 16 | `deletion2.py` | Region vs equal-area control deletion, matched 20% pixel deletion |
| 17 | `explain_vlm.py`, `vlm_probe.py`, `diagnose.py` | VLM gradient maps, blank/zoom probes, rationale location test |
| 18 | `finalize.py` | CNN-LSTM κ per seed, heat-map figure |
| 19 | `explain_stats.py` | Recomputes every explanation-study interval in the paper from the released per-image files (CPU, under a minute) |
| — | `export_app.py`, `push_app_assets.sh` | Not used in the paper: exports the five CNN seeds for an in-browser research demo |

`run_queue.sh` runs steps 6–10 for the paper's later experiments in one unattended queue (about 4 hours on an H100):

```bash
export PAHVP_IVF_ROOT=/workspace/pahvp-ivf
nohup bash scripts/run_queue.sh > queue.txt 2>&1 &
cat scripts/logs/status.txt
```

## Key settings

- **CNN:** ConvNeXt-Tiny (ImageNet), 320 px, inverse-sqrt class weights, AdamW 1e-4, cosine schedule, up to 25 epochs, early stop on validation macro-F1.
- **VLM:** Qwen2.5-VL-7B-Instruct, 672 px, LoRA r=16 (α=32) on language attention and MLP, class-balanced sampling, 3 epochs, peak LR 1e-4, greedy decoding, JSON-only output. Vision LoRA was stable at 1e-5 and collapsed at 1e-4.
- **Environment:** `transformers==4.51.3`; uninstall the `kernels` package if you hit Hugging Face rate limits during `model.train()`.

## Citation

```bibtex
@misc{tatavarty2026consistency,
  author = {Tatavarty, V. S. Kishor},
  title  = {Consistency Is Not Correctness: Benchmarking Grading Agreement and Explanation Grounding in {CNNs} and Vision--Language Models for Gardner Blastocyst Grading},
  year   = {2026},
  note   = {arXiv preprint}
}
```

Please also cite the dataset (Kromp et al., 2023).

## License

Code: MIT. The Kromp images and labels remain under their original terms.
