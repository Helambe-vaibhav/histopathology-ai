# Quantitative Histopathology AI

**Robust Nuclei Segmentation, Stain Normalization, and Morphological Quantification for H&E Whole-Slide Images**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Helambe-vaibhav/histopathology-ai/blob/v2-clean/notebooks/histopathology_ai_colab.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end, reproducible PyTorch pipeline that takes H&E biopsy slides (`.tif`/`.png`), standardizes stain appearance (**bug-fixed Macenko SVD** or optional **unpaired Resize-Conv CycleGAN**), segments individual cell nuclei with a **U-Net**, separates touching nuclei via **distance-transform watershed**, computes morphological/spatial biomarkers, and serves an interactive **Gradio** web UI.

> **Branch note:** This is **`v2-clean`** (streamlined, zero-deadwood refactor). Historical `v1` experiment scripts and intermediate artifacts are preserved on git tag [`v1.0.0`](https://github.com/Helambe-vaibhav/histopathology-ai/releases/tag/v1.0.0).

---

## What This Project Includes
- **Zero-leakage MoNuSeg pipeline:** Strict slide-level `35 / 7 / 9` train/val/test splits (`scripts/prepare_data.py`).
- **Config-driven stain normalization (`configs/config.yaml`):** Switch seamlessly between **bug-fixed Macenko (2009)**, **Raw H&E**, and **CycleGAN** via `apply_stain_normalization()`.
- **4GB-VRAM-safe unpaired CycleGAN:** Bilinear **Resize-Conv** ResNet generator (no checkerboards), `70×70` PatchGAN discriminator, LSGAN + Cycle-L1 + Identity-L1, CPU-backed `ImagePool(50)`, and stratified **LAB Wasserstein** stain-gap evaluation.
- **U-Net nuclei segmentation:** Scratch `UNet` (`base_ch=32 / 64`) + optional pretrained `ResNet-34` encoder, Combined BCE + Soft Dice loss, and overlap-blend stitching back to full `1,000×1,000` slides.
- **Instance separation & biomarkers:** Distance-transform watershed splitting touching nuclei, plus morphological & spatial metrics (count, area, circularity, eccentricity, density, KDTree nearest-neighbor distance).
- **Statistically rigorous benchmarking:** 4-method × 3-seed stitched-slide ablation with per-model val-calibrated thresholds and paired slide-level bootstrap 95% CIs (`scripts/run_ablation.py`).
- **Interpretability, benchmarking & UI:** TP/FP/FN error maps, multi-stage H&E/watershed diagnostics, FP32 vs. AMP latency/VRAM benchmark, and an interactive **Gradio** web app (`app.py`).
- **Regression & unit tests:** 7 test suites including Macenko zero-black-pixel/collinearity guards (`tests/test_macenko.py`) and CycleGAN shape/VRAM checks (`tests/test_cyclegan.py`).

---

## Key Verified Results (MoNuSeg — 9 Held-Out Stitched Test Slides, 3 Seeds)

All methods use an identical `UNet(base_ch=32)`, full `1,000×1,000` overlap-blended stitched slides (zero double-counting), per-model val-calibrated thresholds, and paired slide-level bootstrap 95% CIs (`1,000` resamples):

| Method | Dice (mean ± std) | Dice 95% CI | PQ (mean ± std) | PQ 95% CI | SQ | DQ | Count Err | Area Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`macenko_fixed`** | **`0.7963 ± 0.0015`** | `[0.7778, 0.8138]` | **`0.5154 ± 0.0058`** | `[0.4766, 0.5567]` | **`0.7277`** | **`0.7071`** | **`14.5%`** | `19.8%` |
| `raw_hsv_jitter` | `0.7787 ± 0.0056` | `[0.7635, 0.7947]` | `0.4838 ± 0.0008` | `[0.4339, 0.5239]` | `0.7174` | `0.6731` | `20.6%` | `18.8%` |
| `raw_baseline` | `0.7743 ± 0.0103` | `[0.7537, 0.7944]` | `0.4821 ± 0.0115` | `[0.4323, 0.5250]` | `0.7180` | `0.6700` | `17.2%` | **`16.6%`** |
| `raw_cyclegan_aug` | `0.7702 ± 0.0072` | `[0.7514, 0.7904]` | `0.4695 ± 0.0048` | `[0.4202, 0.5128]` | `0.7129` | `0.6573` | `17.3%` | **`16.6%`** |

- **Bug-fixed Macenko vs. Raw Baseline:** `Δ Dice = +0.0220` (`P=0.998`), `Δ PQ = +0.0333` (`P=0.998`) — statistically significant win.
- **CycleGAN Stain Aug (Resize-Conv, `70.5%` LAB Wasserstein gap reduction: `9.60 → 2.83`):** `Δ Dice = -0.0041` (`P=0.200`), `Δ PQ = -0.0126` (`P=0.000`) — mild GAN boundary softening hurt instance PQ compared to physics-based Macenko.

---

## Key Insights Gained
1. **Debug classical preprocessing before adding complex models.** A hidden Macenko eigenvector sign-flip bug (`det = 3.65e-5`) turned 35–42% of cached tiles pure black. Fixing it jumped performance from `PQ 0.3528 → 0.5154` (`+0.163 PQ`) — far bigger than any deep-learning tweak.
2. **Single-seed wins can be pure noise.** Our initial single-seed CycleGAN run looked like `+0.0033` Dice. Moving to **3 seeds + full stitched slides + paired bootstrap 95% CIs** reversed that to `-0.0041` Dice (`P=0.200`) and `-0.0126` PQ (`P=0.000`).
3. **Distribution alignment ≠ downstream accuracy.** CycleGAN genuinely closed the LAB Wasserstein stain gap by **`70.5%`**, yet mild boundary softening (`SQ: 0.7180 → 0.7129`, `DQ: 0.6700 → 0.6573`) slightly hurt watershed-based instance PQ.
4. **Never drop a GAN zero-shot into a frozen segmenter.** Inserting CycleGAN before a frozen Macenko-trained U-Net collapsed Dice (`0.7114 → 0.3552`). Training-time augmentation adds zero test-time latency, and physics-based Macenko remains the strongest, safest baseline on MoNuSeg.
5. **Visual inspection beats metrics alone.** Inspecting generated PNGs immediately exposed both the `ConvTranspose2d` checkerboard artifact (fixed with bilinear **Resize-Conv**) and the corrupted dark cached tiles.

---

## How It Works

```mermaid
flowchart LR
    A["H&E Slide (.tif / .png)"] --> B["Stain Normalization<br/>(macenko | none | cyclegan)"]
    B --> C["256x256 Tiling<br/>(stride 128)"]
    C --> D["U-Net<br/>(BCE + Soft Dice)"]
    D --> E["Overlap-Blend Stitching<br/>(Full Slide)"]
    E --> F["Watershed<br/>Instance Split"]
    F --> G["Morphology & Spatial<br/>Biomarkers + Gradio UI"]
```

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/Helambe-vaibhav/histopathology-ai.git
cd histopathology-ai
git checkout v2-clean

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Unpack & Prepare Data (MoNuSeg)
```bash
# Unpack from a downloaded MoNuSeg zip or extracted folder
python scripts/setup_monuseg_data.py --archive /path/to/monuseg.zip --prepare

# Or run preparation directly if data/MoNuSeg/images and masks already exist
python scripts/prepare_data.py --mode all      # raw | macenko | domains | all
```

### 3. Run Training & Benchmarks
```bash
# Single U-Net training run (configured via configs/config.yaml)
python src/train.py --config configs/config.yaml

# Optional: Train 4GB-safe Resize-Conv CycleGAN + LAB Wasserstein evaluation
python src/train_cyclegan.py \
  --manifest data/MoNuSeg/cyclegan_raw_domains.json \
  --epochs 8 --decay-start 4 --max-samples 160 \
  --ngf 24 --ndf 24 --n-blocks 4

# Canonical 4-method x 3-seed stitched-slide ablation + paired bootstrap 95% CIs
python scripts/run_ablation.py --epochs 5 --batch-size 2 --seeds 42,43,44 --max-train-tiles 500
```

### 4. Verify With Tests & Launch Demo
```bash
# Run regression & unit tests
python tests/test_macenko.py
python tests/test_cyclegan.py
python tests/test_tiling.py
python tests/test_metrics.py
python tests/test_instances.py

# Launch interactive Gradio UI
python app.py
```

---

## Use With Your Own Slides

1. **Choose stain normalization** in [`configs/config.yaml`](configs/config.yaml):
   ```yaml
   data:
     stain_norm: "macenko"   # macenko (recommended) | none | cyclegan
   ```
2. **Normalize any RGB slide in Python** (single entry point):
   ```python
   import yaml
   from src.preprocessing import load_image, fit_macenko_reference, apply_stain_normalization

   cfg = yaml.safe_load(open("configs/config.yaml"))
   ref_img = load_image("path/to/reference_slide.tif")
   mac_ref = fit_macenko_reference(ref_img)

   img = load_image("path/to/query_slide.tif")
   norm_img = apply_stain_normalization(img, cfg, macenko_ref=mac_ref)
   ```
3. **Train on a custom binary segmentation dataset:** Place `256×256` RGB tiles in `train/images` and matching `0/255` binary masks in `train/masks`, update `data.root` in `configs/config.yaml`, and run `python src/train.py --config configs/config.yaml`.

---

## Repository Layout

```text
histopathology-ai/
├── app.py                        # Interactive Gradio web dashboard
├── configs/config.yaml           # All hyperparameters, stain_norm toggle, hardware caps
├── scripts/
│   ├── prepare_data.py           # Unified CLI: raw, bug-fixed Macenko & LAB domains
│   ├── run_ablation.py           # 4-method x 3-seed stitched-slide ablation + bootstrap CIs
│   └── setup_monuseg_data.py     # Portable MoNuSeg archive unpacker
├── src/
│   ├── preprocessing.py          # Bug-fixed Macenko SVD, dispatcher, tiling & stitching
│   ├── models.py                 # UNet (scratch) + optional ResNet-34 U-Net
│   ├── losses.py                 # BCE, Soft Dice, Combined loss
│   ├── train.py                  # Standard training engine
│   ├── cyclegan.py               # 4GB-safe Resize-Conv CycleGAN + PatchGAN + ImagePool
│   ├── train_cyclegan.py         # CycleGAN trainer + stratified LAB Wasserstein eval
│   ├── instances.py              # Distance-transform watershed & error classification
│   ├── features.py               # Morphology & KDTree spatial metrics
│   ├── metrics.py                # Dice, IoU, PQ/SQ/DQ, bootstrap CIs
│   ├── evaluate.py               # Evaluation & reporting
│   ├── benchmark.py              # FP32 vs. AMP latency/VRAM benchmark
│   ├── hardware.py               # 90% GPU VRAM & RAM limit manager
│   ├── visualization.py          # Error maps & plots
│   └── interpretability.py       # Multi-stage diagnostic visualizations
├── tests/                        # Unit & regression tests (incl. Macenko & CycleGAN)
├── notebooks/                    # 01_eda.ipynb, 02_results_and_error_analysis.ipynb
├── results/                      # Saved CSV tables & evaluation figures
├── PROJECT_OVERVIEW.md           # Plain-English guide, alternatives, industry stack & EDA
└── CYCLEGAN_EXPERIMENT_REPORT.md # Full experiment log, bugs fixed & statistical analysis
```

---

## Documentation
- **[`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md)** — How everything works, every component, alternatives tested vs. not tested, real-world clinical stack, and EDA summary.
- **[`CYCLEGAN_EXPERIMENT_REPORT.md`](CYCLEGAN_EXPERIMENT_REPORT.md)** — Full experiment narrative, the Macenko sign-flip bug discovery, CycleGAN ablation, and paired bootstrap CIs.

---

## Limitations & Known Cons
- **Small single-benchmark dataset:** MoNuSeg has only 51 slides (9 test slides); slide-level variance is large and external multi-center cohorts are required for clinical claims.
- **500-tile subset in the 3-seed ablation:** `scripts/run_ablation.py` trained on 500 of the 1,715 available training tiles (`5` epochs, `base_ch=32`) to fit shared-GPU compute limits — full-data training at higher capacity remains to be re-run.
- **No dedicated out-of-domain (OOD) stain test yet:** The 9 test slides are mixed across stain styles; an explicit train-on-Domain-A → test-on-Domain-B split would better stress-test cross-scanner generalization.
- **CycleGAN undertrained & softer boundaries:** The 4GB-safe CycleGAN (`ngf=24, 4 ResBlocks, 8 epochs`) reduced the LAB stain gap by `70.5%`, but was not trained long enough for razor-sharp membranes — hurting instance PQ (`-0.0126`, `P=0.000`). No explicit edge/SSIM/LPIPS loss or FID/KID metric is included yet.
- **No hallucination / centroid-drift audit on GAN outputs:** CycleGAN can introduce subtle high-frequency steganographic or texture artifacts in medical images; downstream clinical use of GANs requires strict verification.
- **Organ & density confounding:** Unsupervised `k=2` LAB stain clustering partially correlates with organ type and nuclei density (Domain B includes denser, darker lymphocyte-heavy regions).
- **Macenko assumptions:** Assumes a two-stain Beer–Lambert medium (H&E); fails on special counterstains, melanin, DAB, or heavy scanner artifacts.
- **Watershed post-processing limits:** Severely overlapping or crushed chromatin still merges/splits; instance-aware architectures (**HoVer-Net, StarDist, Cellpose, CellViT**) or pathology foundation models (**UNI, Virchow, Prov-GigaPath**) are stronger production alternatives.
- **Annotation noise:** Manual polygon ground truth carries ~5–10% inter-observer IoU disagreement.
- **Not for clinical diagnosis:** Research and educational prototype only — lacks regulatory clearance (FDA/CE-IVDR), audit-grade provenance, and pathologist concordance studies.

---

## License
Released under the **MIT License**.
