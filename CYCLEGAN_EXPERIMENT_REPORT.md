# CycleGAN Stain Normalization & Augmentation — Full Experiment Report

**Project:** Quantitative Histopathology AI (`histopathology-ai`)  
**Dataset:** MoNuSeg (51 whole-slide images, 9 tissue types, `256×256` tiles, stride `128`, strict slide-level `35 / 7 / 9` train/val/test split)  
**Hardware:** `NVIDIA T400 4GB` (shared GPU; ~`1.0 GiB` free VRAM during training)  
**Goal:** Evaluate unpaired **CycleGAN** stain translation as an alternative to classical **Macenko SVD** stain normalization for nuclei segmentation, diagnose failure modes honestly, and measure real downstream impact on Dice, IoU, Panoptic Quality (PQ), morphological error, and inference latency.

---

## 1. End-to-End Process Timeline

### Phase 0 — Motivation & Planning
- **Problem:** Classical Macenko stain normalization uses a linear SVD transform in optical density space and relies on a reference slide; it can fail under extreme stain variation, artifacts, or cross-scanner texture shifts.
- **Why CycleGAN:** In real hospitals, paired identically-scanned tissue slides do not exist. CycleGAN learns **unpaired** bidirectional translation ($G_{AB}: A \to B$, $G_{BA}: B \to A$) while **cycle-consistency** locks nuclei geometry in place and **identity loss** preserves background/stain hue.
- **Design principle:** Start with a strict 4GB-VRAM-safe plan, keep val/test strictly excluded from CycleGAN training, and measure downstream segmentation impact instead of stopping at visual plots.

### Phase 1 — Initial Unpaired Domain Split (Cached Pre-Normalized Tiles)
- Script: [`scripts/prepare_cyclegan_domains.py`](scripts/prepare_cyclegan_domains.py)
- Partitioned `data/MoNuSeg/tiles/train/images` (1,715 tiles, 35 slides) at the **slide level** using K-Means (`k=2`) in CIE LAB space over tissue pixels (`L* < 92`):
  - **Domain A (Source):** 13 slides / 637 tiles | mean LAB = `[6.48, 6.56, -3.32]`
  - **Domain B (Target):** 22 slides / 1,078 tiles | mean LAB = `[11.98, 10.65, -5.49]`
- Saved: `data/MoNuSeg/cyclegan_domains.json`, `results/figures/cyclegan_domain_samples.png`

### Phase 2 — Lightweight 4GB-Safe CycleGAN Implementation & Tests
- Files: [`src/cyclegan.py`](src/cyclegan.py), [`tests/test_cyclegan.py`](tests/test_cyclegan.py)
- Verified forward shapes, cycle/identity loss backpropagation, replay buffer, and CUDA peak memory (`320.1 MB` at `256×256, bs=1, ngf=32, 6 blocks`).

### Phase 3 — First CycleGAN Training Run (Cached Tiles, `ConvTranspose2d`)
- Script: [`src/train_cyclegan.py`](src/train_cyclegan.py)
- Config: `10 epochs`, `decay_start=5`, `max_samples=160/domain/epoch`, `ngf=24`, `ndf=24`, `n_blocks=4`, `lr=2e-4`, `batch_size=1`, `λ_cyc=10.0`, `λ_id=5.0`
- Runtime: `702.1s` (~`11m 48s`) at `2.38 it/s`
- Result: Best `SSIM(A, rec_A) = 0.7668`, `PSNR = 22.27 dB` (Ep 9)
- Checkpoint & logs: `results/checkpoints/cyclegan/cyclegan_best.pth`, `results/tables/cyclegan_metrics.csv`, `results/figures/cyclegan_samples_ep010.png`

### Phase 4 — Zero-Shot Segmentation Ablation (All 441 Cached Test Tiles)
- Script: [`scripts/evaluate_cyclegan_ablation.py`](scripts/evaluate_cyclegan_ablation.py)
- Compared the frozen Macenko-trained `unet_best.pth` on raw cached tiles vs. `G_AB`-translated tiles across all 441 test tiles.
- Result: Zero-shot CycleGAN **dropped** Dice from `0.7114 → 0.3552` and PQ from `0.3528 → 0.1086`.
- Saved: `results/tables/ablation_cyclegan.csv`, `results/figures/cyclegan_vs_macenko_comparison.png`

### Phase 5 — Root-Cause Fix & Raw Unnormalized H&E Experiment
After visually inspecting the generated PNGs, we executed three targeted engineering upgrades:
1. **Generator upgrade (eliminated checkerboards):** Replaced `ConvTranspose2d` with **bilinear Resize-Conv** (`nn.Upsample(scale_factor=2, mode="bilinear") + nn.ReflectionPad2d(1) + nn.Conv2d(k=3)`) in [`src/cyclegan.py`](src/cyclegan.py). Unit tests passed (`443.4 MB` peak VRAM at `ngf=32, 6 blocks`).
2. **Extracted real raw H&E tiles:** [`scripts/prepare_raw_tiles_and_domains.py`](scripts/prepare_raw_tiles_and_domains.py) tiled the original `data/MoNuSeg/images/*.tif` slides (RGB mean `[170.4, 83.7, 122.7]`) using the exact `35 / 7 / 9` slide split (zero leakage):
   - **Raw Domain A (warm pink / eosin-heavy):** 14 slides / 686 tiles | mean LAB = `[62.15, 27.85, -10.47]`
   - **Raw Domain B (deep purple / hematoxylin-heavy):** 21 slides / 1,029 tiles | mean LAB = `[46.12, 25.53, -20.65]`
   - Saved: `data/MoNuSeg/cyclegan_raw_domains.json`, `results/figures/cyclegan_raw_domain_samples.png`
3. **Retrained Resize-Conv CycleGAN on raw H&E:** `8 epochs`, `decay_start=4`, `max_samples=160`, `ngf=24`, `ndf=24`, `n_blocks=4`, `649.3s` (~`10m 56s`), `2.07 it/s`. Visually clean pink ↔ purple translation with **zero checkerboard artifacts** (`results/figures/cyclegan_raw/cyclegan_samples_ep008.png`).

### Phase 6 — Controlled A/B U-Net Training with Training-Time CycleGAN Augmentation
- Script: [`src/train_unet_cyclegan_aug.py`](src/train_unet_cyclegan_aug.py)
- Trained two **identical** `UNet(base_ch=32)` models (same seed, same 500 raw train tiles, 12 epochs, `batch_size=2`, CosineAnnealingLR, combined BCE+Dice loss `λ_bce=0.3`):
  1. `baseline_raw`: spatial augmentations only
  2. `cyclegan_aug_raw`: spatial + random CycleGAN `G_AB` / `G_BA` stain translation (`p_stain=0.5`, **zero test-time overhead**)
- Total runtime: `23m 52s` (both models trained + evaluated identically on all 441 raw test tiles).
- Saved: `results/checkpoints/unet_raw_baseline.pth`, `results/checkpoints/unet_raw_cyclegan_aug.pth`, `results/tables/ablation_cyclegan_raw_aug.csv`

---

## 2. Issues Faced & How We Resolved Them

| # | Issue Encountered | Root Cause | Resolution |
| :-: | :--- | :--- | :--- |
| 1 | `prepare_cyclegan_domains.py` reported `1,715 slides` instead of `35` | Slide ID parser split on `_tile`, but actual tile names are `TCGA-XX-YYYY_t0000_r0_c0.png`. | Updated `slide_id_from_tile()` to `stem.split("_")[0]` → exact 35 train slides (zero leakage). |
| 2 | `TypeError` calling `setup_hardware(preferred_device=...)` | Existing `src/hardware.py` expects `setup_hardware(gpu_fraction=0.90)` and returns a `dict` containing `["device"]`. | Patched `src/train_cyclegan.py` to use `hw_info["device"]`. |
| 3 | `CUDA OOM` on `ngf=32, 6 blocks` and on `UNet(base_ch=64)` | Another background process occupied `2.31 GiB` of the `3.63 GiB` T400 GPU, leaving ~`1.0 GiB` free. | Scaled CycleGAN cleanly to `ngf=24, ndf=24, n_blocks=4` (ran smoothly at `2.07–2.38 it/s`) and used `UNet(base_ch=32)` for the controlled A/B run. |
| 4 | `base_ch=64` with `bs=1` thrashed CUDA allocator (`100%` GPU, no checkpoint after `6m`) | Optimizer states for 31M-param U-Net constantly triggered allocator retries at `100 MiB` free VRAM. | Killed the thrashing run early and switched to `UNet(base_ch=32, bs=2)` with per-epoch logging and elapsed time — zero OOM warnings. |
| 5 | Import/API mismatches in ablation & training scripts | `instances.py` exposes `binary_to_instances` (not `extract_instances`), `build_model` takes a `dict`, and `get_loss_fn` takes positional string `"combined"`. | Fixed all three calls to match exact repo signatures. |
| 6 | **Mild checkerboard artifacts** in Run 1 generated images | Classic `ConvTranspose2d` uneven overlap artifact during upsampling. | Replaced `ConvTranspose2d` with **bilinear Resize-Conv** (`Upsample + ReflectionPad2d + Conv2d`) — eliminated checkerboards in Run 2. |
| 7 | Zero-shot CycleGAN crushed frozen U-Net (`0.7114 → 0.3552` Dice) | (a) Frozen U-Net was trained strictly on Macenko tiles; (b) cached `tiles/` were already heavily dark/high-contrast pre-normalized, not raw H&E; (c) checkerboard noise. | Extracted **raw unnormalized H&E** tiles, fixed upsampling, and shifted from zero-shot inference preprocessing to **training-time stain augmentation**. |

---

## 3. Techniques Used

- **Architecture:**
  - **ResNet Generators ($G_{AB}, G_{BA}$):** 4 residual blocks (`ngf=24`), `ReflectionPad2d`, `InstanceNorm2d` (style-invariant at `batch_size=1`), **bilinear Resize-Conv** upsampling, `Tanh` output in `[-1, 1]`.
  - **70×70 PatchGAN Discriminators ($D_A, D_B$):** Scores overlapping local patches to preserve crisp tissue texture (`ndf=24`, `InstanceNorm2d`, `LeakyReLU(0.2)`, raw LSGAN score map).
- **Loss Functions:**
  - **LSGAN Adversarial Loss (MSE):** Smoother gradients and better stability than vanilla BCE log-loss.
  - **Cycle-Consistency L1 Loss (`λ_cyc = 10.0`):** Enforces $F(G(x)) \approx x$ and $G(F(y)) \approx y$, preserving exact nuclei positions and boundaries.
  - **Identity L1 Loss (`λ_id = 5.0`):** Enforces $G(y) \approx y$ and $F(x) \approx x$ to stabilize hue and prevent color inversion.
- **Training Stability Tricks:**
  - **CPU-backed `ImagePool(50)` replay buffer** (reduces discriminator oscillation while saving GPU VRAM).
  - **Gradient norm clipping** (`max_norm = 5.0`) on generators.
  - **Adam (`β₁ = 0.5, β₂ = 0.999`, `lr = 2e-4`)** with linear learning-rate decay to `0` in the second half of training.
- **Leakage-Free Validation Design:**
  - Slide-level K-Means (`k=2`) clustering in CIE LAB space **strictly on train slides only** (val and test slides never seen by CycleGAN).
  - Exact same `35 / 7 / 9` slide split for raw and cached tiles.
- **Quantitative Metrics:**
  - Generative quality: `cycle_l1`, `identity_l1`, `SSIM(A, rec_A)`, `PSNR(A, rec_A)`.
  - Downstream segmentation: **Dice**, **IoU**, **Panoptic Quality (PQ)**, **Count Error (%)**, **Area Error (%)**, **Latency (ms/tile)**, **Throughput (tiles/s)**.

---

## 4. Complete Results

### A. CycleGAN Convergence Summary

| Run | Data | Upsampling | Epochs | Time | `loss_G` (start → end) | `loss_D` (start → end) | `cycle_l1` (start → best) | `identity_l1` (start → end) | Best `SSIM(A, rec_A)` | Best `PSNR` |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Run 1 | Cached pre-normalized tiles | `ConvTranspose2d` | 10 | `702.1s` | `3.7825 → 1.8290` | `0.6228 → 0.4819` | `0.1202 → 0.0691` (Ep 9) | `0.1764 → 0.1029` | `0.7668` (Ep 9) | `22.27 dB` |
| Run 2 | **Raw unnormalized H&E** | **Resize-Conv (bilinear)** | 8 | `649.3s` | `3.7487 → 2.2386` | `0.6156 → 0.4426` | `0.1951 → 0.1169` (Ep 7) | `0.1735 → 0.0908` | `0.7310` (Ep 8) | **`22.51 dB`** |

### B. Raw H&E CycleGAN Epoch-by-Epoch (`results/tables/cyclegan_raw_metrics.csv`)

| Epoch | `loss_G` | `loss_D` | `loss_cyc` | `cycle_l1` | `identity_l1` | `SSIM(rec_A)` | `PSNR(rec_A)` | Elapsed |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 3.7487 | 0.6156 | 0.2113 | 0.1951 | 0.1735 | 0.6602 | 19.22 dB | 78.9s |
| 2 | 3.2807 | 0.5126 | 0.1857 | 0.1971 | 0.1888 | 0.6778 | 18.81 dB | 160.7s |
| 3 | 3.0838 | 0.4964 | 0.1719 | 0.1568 | 0.1401 | 0.7045 | 20.57 dB | 242.7s |
| 4 | 2.9033 | 0.4931 | 0.1585 | 0.1616 | 0.1109 | 0.7118 | 20.29 dB | 322.4s |
| 5 | 2.7618 | 0.4743 | 0.1471 | 0.1446 | 0.1223 | 0.6776 | 20.51 dB | 404.6s |
| 6 | 2.6281 | 0.4460 | 0.1389 | 0.1540 | 0.1053 | 0.6732 | 20.21 dB | 484.3s |
| 7 | 2.3930 | 0.4519 | 0.1247 | **0.1169** | 0.1001 | 0.7215 | **22.51 dB** | 566.8s |
| 8 | 2.2386 | 0.4426 | 0.1133 | 0.1197 | **0.0908** | **0.7310** | **22.51 dB** | 646.5s |

### C. Downstream Segmentation Results (All 441 Held-Out MoNuSeg Test Tiles)

| Method | Dice | IoU | PQ | Count Error | Area Error | Latency / Tile | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Macenko Baseline (old cached tiles, `base_ch=64`) | `0.7114` | `0.5564` | `0.3528` | `19.6%` | `37.1%` | `85.9 ms` | `11.7 tiles/s` |
| CycleGAN `G_AB` (zero-shot into frozen Macenko U-Net) | `0.3552` | `0.2305` | `0.1086` | `36.2%` | `70.9%` | `106.8 ms` | `9.4 tiles/s` |
| U-Net Raw H&E Baseline (`base_ch=32`) | `0.7644` | `0.6212` | **`0.4865`** | `20.7%` | `20.2%` | `35.0 ms` | `28.6 tiles/s` |
| **U-Net Raw H&E + CycleGAN Stain Aug (`p=0.5`, `base_ch=32`)** | **`0.7677`** | **`0.6269`** | `0.4730` | **`20.1%`** | **`19.4%`** | **`34.3 ms`** | **`29.2 tiles/s`** |

**Controlled A/B Delta (CycleGAN Stain Aug vs. Raw Baseline):**
- Dice: **`+0.0033`** (`0.7644 → 0.7677`)
- IoU: **`+0.0057`** (`0.6212 → 0.6269`)
- Count Error: **`-0.6 pts`** (`20.7% → 20.1%`)
- Area Error: **`-0.8 pts`** (`20.2% → 19.4%`)
- PQ: **`-0.0135`** (`0.4865 → 0.4730`)
- Test-time latency overhead: **`0 ms`** (`34.3 ms` vs `35.0 ms`)

---

## 5. Key Insights & Engineering Lessons

1. **Always inspect the actual data visually before training.** Checking the generated PNGs immediately exposed that the cached `tiles/` directory contained dark, high-contrast pre-normalized patches rather than raw pink/purple H&E. Switching to raw H&E tiles yielded the largest jump of the entire study (`+0.053 Dice`, `+0.134 PQ`, `2.5×` faster inference vs. old cached pipeline).
2. **Never drop a CycleGAN zero-shot in front of a frozen segmenter.** Even with `SSIM=0.7668`, small texture and contrast shifts broke the frozen Macenko-trained U-Net (`0.7114 → 0.3552`).
3. **Training-time stain augmentation beats inference-time translation for production.** Using CycleGAN only during training adds **zero latency** at inference while improving Dice, IoU, count error, and area error.
4. **Resize-Conv eliminates GAN checkerboards.** Replacing `ConvTranspose2d` with bilinear `Upsample + ReflectionPad2d + Conv2d` produced visibly clean pink ↔ purple H&E translation with locked nuclei geometry.
5. **Small GAN-blur trade-off hurts instance PQ slightly.** Pixel/morphology metrics all improved, but marginally softer borders from an 8-epoch CycleGAN slightly lowered watershed-based PQ (`-0.0135`). Longer CycleGAN training (or adding edge/SSIM preservation loss) would be the natural next fix.
6. **Negative results + root-cause fixes are stronger than cherry-picked numbers.** Documenting the failed zero-shot run, the checkerboard diagnosis, the raw-data fix, and the exact trade-off reflects rigorous ML engineering.

---

> **Branch Note (`v2-clean`):** Historical `v1` experiment scripts and intermediate PNGs mentioned in Sections 1–5 are preserved on git tag **`v1.0.0`**. On `v2-clean`, they are consolidated into `scripts/prepare_data.py` and `scripts/run_ablation.py`, with regression test `tests/test_macenko.py`.

---

## 6. Saved Artifacts Index (`v2-clean`)

- **Core Code:**
  - `src/preprocessing.py` — Bug-fixed Macenko (2009) + `apply_stain_normalization()` config dispatcher
  - `src/cyclegan.py` — Resize-Conv ResNet generator, 70×70 PatchGAN discriminator, CPU `ImagePool(50)`, `CycleGANStainNormalizer`
  - `src/train_cyclegan.py` — 4GB-safe CycleGAN trainer with stratified LAB Wasserstein + SSIM/PSNR eval
  - `scripts/prepare_data.py` — Unified raw / fixed Macenko / LAB domains CLI
  - `scripts/run_ablation.py` — Canonical 4-method × 3-seed stitched-slide ablation + paired bootstrap CIs
  - `tests/test_macenko.py` — Regression test preventing Macenko collinearity / black-pixel collapse
  - `tests/test_cyclegan.py` — CycleGAN shape, loss, replay-buffer, and VRAM tests
- **Saved Results:**
  - `results/tables/cyclegan_raw_metrics.csv`
  - `results/tables/rigorous_ablation_summary.csv`
  - `results/tables/rigorous_ablation_per_slide.csv`
  - `results/tables/rigorous_ablation_ci.json`
  - `results/figures/cyclegan_raw/cyclegan_loss_curve.png`
  - `results/figures/cyclegan_raw/cyclegan_samples_ep008.png`
  - `results/figures/cyclegan_raw_domain_samples.png`


---

## 7. Rigorous Follow-Up (All 5 High-Leverage Fixes Executed)

### A. Root-Cause Bug Fix in Classical Macenko (`src/preprocessing.py`)
- **The Bug:** The original `_get_stain_matrix()` ran `arctan2(proj[:,1], proj[:,0])` without orienting the eigenvectors first, causing `v1` and `v2` to collapse onto each other (`det(HE @ HE.T) = 3.65e-5`). This blew up `np.linalg.pinv(HE)` and inflated `maxC` to `[40.19, 54.13]`, turning **35–42% of every cached tile pure black** (`mean RGB = [18.0, 7.3, 15.8]`).
- **The Fix:** Switched to Macenko (2009) covariance eigendecomposition (`np.linalg.eigh`), consistent positive-quadrant eigenvector orientation, and a collinearity guard (`|v_min · v_max| > 0.985` fallback). Also wired `apply_stain_normalization()` directly to `config.yaml`'s `stain_norm: 'none' | 'macenko' | 'cyclegan'`.
- **Verification:** Across all 51 MoNuSeg slides (`scripts/prepare_data.py --mode macenko`), `maxC = [2.21, 1.43]`, `mean RGB = [164.3, 87.1, 116.2]` (vs. raw `[170.4, 83.7, 122.7]`), and **`mean zero-pixel fraction = 0.00000`**.

### B. Stratified Multi-Slide CycleGAN Evaluation (`src/train_cyclegan.py`)
Replaced `files_A[:24]` with **42 evenly stratified tiles across all slides** and added **CIE LAB 1D Wasserstein stain-distribution distance**:
- `lab_w_before` (`Real A` vs `Real B`): **`9.5973`**
- `lab_w_after` (`Fake B` vs `Real B`): **`2.8285`** (**`70.5%` reduction** — proves genuine stain alignment, not identity collapse!)
- `cycle_l1 = 0.1172`, `identity_l1 = 0.0964`, `SSIM(A, rec_A) = 0.7353`, `PSNR = 22.65 dB`

### C. 4-Method × 3-Seed Full Stitched-Slide Ablation (`scripts/run_ablation.py`)
Protocol: Identical `UNet(base_ch=32)`, **3 seeds (`42, 43, 44`)**, **full `1,000×1,000` overlap-blended stitched slides** (zero double-counting), **per-model validation-set threshold calibration**, and **paired slide-level bootstrap 95% CIs (`1,000` resamples over the 9 test slides)**. Total runtime: `54m 49s`.

| Method | Dice (mean ± std) | Dice 95% CI | PQ (mean ± std) | PQ 95% CI | SQ | DQ | Count Err | Area Err | Slide Lat. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`macenko_fixed`** | **`0.7963 ± 0.0015`** | `[0.7778, 0.8138]` | **`0.5154 ± 0.0058`** | `[0.4766, 0.5567]` | **`0.7277`** | **`0.7071`** | **`14.5%`** | `19.8%` | `1460 ms` |
| `raw_hsv_jitter` | `0.7787 ± 0.0056` | `[0.7635, 0.7947]` | `0.4838 ± 0.0008` | `[0.4339, 0.5239]` | `0.7174` | `0.6731` | `20.6%` | `18.8%` | `1463 ms` |
| `raw_baseline` | `0.7743 ± 0.0103` | `[0.7537, 0.7944]` | `0.4821 ± 0.0115` | `[0.4323, 0.5250]` | `0.7180` | `0.6700` | `17.2%` | **`16.6%`** | `1464 ms` |
| `raw_cyclegan_aug` | `0.7702 ± 0.0072` | `[0.7514, 0.7904]` | `0.4695 ± 0.0048` | `[0.4202, 0.5128]` | `0.7129` | `0.6573` | `17.3%` | **`16.6%`** | `1462 ms` |

### D. Paired Slide-Level Bootstrap Deltas (`results/tables/rigorous_ablation_ci.json`)

| Comparison | Δ Dice `[95% CI]` | `P(Δ>0)` | Δ PQ `[95% CI]` | `P(Δ>0)` | Verdict |
| :--- | :---: | :-: | :---: | :-: | :--- |
| **`macenko_fixed` vs `raw_baseline`** | **`+0.0220 [+0.0053, +0.0442]`** | **`0.998`** | **`+0.0333 [+0.0120, +0.0584]`** | **`0.998`** | **Significant WIN** |
| `raw_hsv_jitter` vs `raw_baseline` | `+0.0045 [-0.0030, +0.0154]` | `0.824` | `+0.0016 [-0.0060, +0.0114]` | `0.612` | Not significant |
| `raw_cyclegan_aug` vs `raw_baseline` | `-0.0041 [-0.0131, +0.0061]` | `0.200` | **`-0.0126 [-0.0191, -0.0052]`** | **`0.000`** | **Significant PQ drop** |
| `raw_cyclegan_aug` vs `raw_hsv_jitter` | **`-0.0086 [-0.0153, -0.0024]`** | **`0.001`** | **`-0.0143 [-0.0212, -0.0076]`** | **`0.000`** | **Significant drop** |

### E. Final Scientific Conclusion
- Our initial single-seed gain (`+0.0033` Dice) was **statistical noise** — multi-seed stitched-slide evaluation decisively **reversed** it (`-0.0041` Dice, `P=0.200`; `-0.0126` PQ, `P=0.000`).
- Although CycleGAN genuinely aligned stain distributions (**70.5% LAB Wasserstein reduction**), its lightweight 8-epoch translation softened nuclei borders (`SQ: 0.7180 → 0.7129`, `DQ: 0.6700 → 0.6573`), hurting instance-level PQ on MoNuSeg.
- **Debugging the classical baseline produced the real breakthrough:** repairing the Macenko sign-flip collinearity bug yielded **`Dice = 0.7963 ± 0.0015`, `PQ = 0.5154 ± 0.0058`, `count error = 14.5%`** (`P = 0.998` vs. raw baseline; `+0.163 PQ` over the buggy cached Macenko tiles).
