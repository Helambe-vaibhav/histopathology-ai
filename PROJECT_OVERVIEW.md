# Project Overview — Quantitative Histopathology AI (`v2-clean`)

A clear, end-to-end guide to **what this project does**, **how it runs**, **every component**, **what alternatives exist (and which ones we actually tested)**, **what is used in the real world**, and **what data analysis happened before modeling**.

---

## 1. What Exactly Is Happening?

When a pathologist looks at a tissue biopsy under a microscope (stained with **H&E**: **Hematoxylin** turns cell nuclei dark purple/blue, **Eosin** turns cytoplasm/tissue pink), they want to count cells and measure their size, shape, and spacing to assess disease.

This project **automates that entire measurement**:
1. Takes a large `1000×1000` H&E biopsy image (`.tif`).
2. Standardizes the purple/pink colors so different hospitals/scanners look consistent (**Macenko stain normalization** — or optionally **CycleGAN**).
3. Slices the slide into overlapping `256×256` tiles (stride `128`).
4. Runs a **U-Net** deep learning model on each tile to predict which pixels belong to cell nuclei.
5. **Stitches** the overlapping predictions smoothly back into a full `1000×1000` probability map.
6. Uses **distance-transform watershed** to split touching/overlapping nuclei into separate individual cells.
7. Computes quantitative **morphological & spatial metrics** (count, area, circularity, eccentricity, density, nearest-neighbor distance).
8. Evaluates accuracy rigorously against expert annotations (**Dice, IoU, Panoptic Quality PQ/SQ/DQ, count/area error, paired bootstrap 95% CIs**) and visualizes results in an interactive **Gradio** web app.

---

## 2. How the Process Runs (Pipeline Diagram)

```mermaid
flowchart TD
    A["Raw H&E Biopsy Slide (1000x1000 .tif)"] --> B["Stain Normalization<br/>(Fixed Macenko SVD | Raw | CycleGAN)"]
    B --> C["Overlapping Tiling<br/>(256x256, stride 128, 35/7/9 slide split)"]
    C --> D["U-Net Segmentation<br/>(base_ch=32, Combined BCE+Dice loss)"]
    D --> E["Overlap-Blend Stitching<br/>(Full 1000x1000 probability map)"]
    E --> F["Val-Calibrated Thresholding<br/>(No hardcoded test tuning)"]
    F --> G["Distance-Transform Watershed<br/>(Splits touching nuclei into instances)"]
    G --> H["Morphology & Spatial Metrics<br/>(Area, eccentricity, density, KDTree NN)"]
    H --> I["Evaluation & Gradio UI<br/>(Dice, IoU, PQ/SQ/DQ, Bootstrap 95% CI)"]
```

### Exact Commands (`v2-clean`)
```bash
# 1. Prepare raw H&E, bug-fixed Macenko, and train-only LAB stain domains
python scripts/prepare_data.py --mode all

# 2. (Optional) Train 4GB-safe Resize-Conv CycleGAN + measure LAB Wasserstein alignment
python src/train_cyclegan.py --manifest data/MoNuSeg/cyclegan_raw_domains.json --epochs 8 --decay-start 4 --max-samples 160 --ngf 24 --ndf 24 --n-blocks 4

# 3. Run canonical 4-method x 3-seed stitched-slide ablation + paired bootstrap 95% CIs
python scripts/run_ablation.py --epochs 5 --batch-size 2 --seeds 42,43,44 --max-train-tiles 500

# 4. Run regression & unit tests
python tests/test_macenko.py
python tests/test_cyclegan.py

# 5. Launch interactive Gradio dashboard
python app.py
```

---

## 3. All Project Components (`v2-clean`)

### Core Modules (`src/`)
| File | Role |
| :--- | :--- |
| `src/preprocessing.py` | Image/mask loading, XML→mask parsing, tissue masking, **bug-fixed Macenko (2009)** normalization, `apply_stain_normalization()` dispatcher (`none \| macenko \| cyclegan`), tiling & overlap-blend stitching |
| `src/models.py` | `UNet` from scratch (`base_ch=32` or `64`) + optional ImageNet-pretrained `ResNet-34` U-Net |
| `src/losses.py` | `BCE`, `Soft Dice`, and `Combined (BCE + Dice)` loss functions |
| `src/train.py` | Standard single-run U-Net training engine, augmentations, validation, checkpointing |
| `src/instances.py` | Euclidean distance transform + watershed instance separation, IoU matching, error classification (TP/FP/FN/merged/split) |
| `src/features.py` | Per-nucleus morphology (area, perimeter, circularity, eccentricity) & spatial metrics (density, KDTree nearest-neighbor distance) |
| `src/metrics.py` | `Dice`, `IoU`, `Precision`, `Recall`, **Panoptic Quality (`PQ = SQ × DQ`)**, bootstrap 95% CIs |
| `src/cyclegan.py` | 4GB-safe unpaired **CycleGAN**: Resize-Conv ResNet generator (`Upsample + Conv2d`), `70×70` PatchGAN discriminator, CPU `ImagePool(50)`, `CycleGANStainNormalizer` |
| `src/train_cyclegan.py` | CycleGAN trainer with LSGAN + Cycle-L1 + Identity-L1, stratified LAB Wasserstein stain-gap evaluation, SSIM/PSNR, sample grids |
| `src/evaluate.py` | Slide-level evaluation & report generation |
| `src/benchmark.py` | FP32 vs. FP16 AMP latency, throughput, and peak VRAM benchmark |
| `src/hardware.py` | Enforces 90% GPU VRAM & RAM ceilings and multi-core CPU thread count |
| `src/visualization.py` | TP/FP/FN error maps, colored instance masks, distribution plots |
| `src/interpretability.py` | Multi-stage intermediate visualization (H/E channels, distance surface, watershed peaks, Delaunay crowding graph) |

### Scripts (`scripts/`)
| File | Role |
| :--- | :--- |
| `scripts/prepare_data.py` | Unified CLI (`--mode raw \| macenko \| domains \| all`) for zero-leakage `35/7/9` slide splits |
| `scripts/run_ablation.py` | Canonical 4-method × 3-seed stitched-slide ablation with val-calibrated thresholds & paired slide-level bootstrap 95% CIs |
| `scripts/setup_monuseg_data.py` | Portable zip/folder unpacker for fresh clones (calls `prepare_data.py`) |

### Config, UI & Tests
| Path | Role |
| :--- | :--- |
| `configs/config.yaml` | Hyperparameters, split ratios, `stain_norm` toggle (`none \| macenko \| cyclegan`), hardware limits |
| `app.py` | Interactive Gradio web demo |
| `tests/` | 7 unit/regression test suites (`test_macenko.py`, `test_cyclegan.py`, `test_tiling.py`, `test_metrics.py`, `test_instances.py`, `test_features.py`, `test_visualization.py`) |
| `notebooks/` | `01_eda.ipynb`, `02_results_and_error_analysis.ipynb` |

---

## 4. Alternatives vs. What We Actually Ran

| Pipeline Stage | Alternatives | Did We Run It? | Result / Notes |
| :--- | :--- | :-: | :--- |
| **Stain Handling** | No normalization (Raw H&E) | **Yes** | `Dice=0.7743 ± 0.0103`, `PQ=0.4821 ± 0.0115` |
| | Strong HSV / ColorJitter | **Yes** | `Dice=0.7787 ± 0.0056`, `PQ=0.4838 ± 0.0008` *(not sig. vs raw)* |
| | **Macenko (bug-fixed)** | **Yes (Winner)** | **`Dice=0.7963 ± 0.0015`, `PQ=0.5154 ± 0.0058`** *(`P=0.998` vs raw)* |
| | Macenko (original buggy v1) | **Yes** | `Dice=0.7114`, `PQ=0.3528` *(35–42% black pixels! Fixed in v2)* |
| | CycleGAN (`G_AB` zero-shot) | **Yes (v1)** | `Dice=0.3552`, `PQ=0.1086` *(distribution shift on frozen U-Net)* |
| | CycleGAN (training-time stain aug) | **Yes** | `Dice=0.7702 ± 0.0072`, `PQ=0.4695 ± 0.0048` *(`70.5%` LAB gap drop, but softer borders hurt PQ `P=0.000`)* |
| | Reinhard / Vahadane stain norm | No | Classical alternatives to Macenko |
| | StainGAN / StainNet / Diffusion aug | No | Heavier learned stain-transfer alternatives |
| **Segmentation Model** | Scratch `UNet` (`base_ch=32 / 64`) | **Yes** | Primary model across ablations |
| | Pretrained `ResNet-34` U-Net | **Yes (v1)** | Tested in v1 ablation ladder |
| | **HoVer-Net / StarDist / Cellpose** | No | Stronger instance-aware architectures (predicts distance/direction maps directly!) |
| | SAM / MedSAM / UNI / Virchow | No | Modern pathology foundation models |
| **Loss Function** | BCE / Soft Dice / Combined | **Yes** | Combined BCE (`0.3`) + Soft Dice (`0.7`) used in v2 |
| | Focal / Tversky / Boundary Loss | No | Alternative imbalance & boundary-sharpening losses |
| **Instance Separation** | Distance-transform Watershed | **Yes** | Current post-processing stage |
| | Direct star-convex polygons / HoVer vectors | No | Avoids watershed over-/under-splitting |

---

## 5. What Is Used in the Real World (Clinical & Industry Digital Pathology)

Production pathology systems (hospital labs, pharma R&D, FDA-cleared diagnostic AI) typically go beyond a single `UNet + watershed`:
- **Whole-Slide Imaging (WSI) I/O:** Gigapixel pyramid formats (`.svs`, `.ndpi`, `.mrxs`, `OpenSlide` / `tiatoolbox`) with tissue QC (blur, folds, pen-mark removal).
- **Stain Standardization:** **Macenko / Vahadane** or **strong physics-based color/stain augmentation** (HSV/HED jitter) remain the standard workhorses — *not* CycleGAN in production, because GANs risk subtle hallucinations in clinical diagnostics and add compute cost.
- **Instance Segmentation:** **HoVer-Net**, **StarDist**, **Cellpose**, or **CellViT** (Transformer + HoVer decoder) dominate because they predict explicit nuclear centroid/boundary geometry instead of relying purely on binary mask + watershed.
- **Foundation Models (2024–2026):** Self-supervised pathology encoders (**UNI, Prov-GigaPath, Virchow, Phikon, Hibou**) pretrained on millions of WSIs are used for slide/patch representation and fine-tuning.
- **Clinical Validation & Governance:** Multi-center external hospital cohorts, **bootstrapped slide-level CIs**, pathologist concordance studies, traceability/audit logs, and regulatory clearance (FDA 510(k) / CE-IVDR).

---

## 6. Data Analysis (EDA) Done Before Running the Models

### What Was Checked
1. **Dataset structure & zero-leakage split:** Confirmed **51 MoNuSeg slides** (`1000×1000` uint8 RGB `.tif`) with **exact slide-level split** (`35` train / `7` val / `9` test — no tile from the same slide appears in two splits).
2. **Existing notebook (`notebooks/01_eda.ipynb`):** Dataset stats, organ distributions, tissue fractions.
3. **Raw vs. cached tile sanity check (what caught the biggest bug!):**
   - Old cached `tiles/` had `mean RGB = [18.0, 7.3, 15.8]` and **`41.8%` pure black pixels** (`zero_frac = 0.418`).
   - Raw `images/*.tif` had healthy `mean RGB = [170.4, 83.7, 122.7]` and **`0.0%` black pixels**.
   - Tracing that anomaly revealed the Macenko eigenvector sign-flip collinearity bug (`det = 3.65e-5`, `maxC = [40.19, 54.13]`).
4. **Slide-level CIE LAB stain clustering (train split only):**
   - **Domain A (warm pink / eosin-heavy):** 14 slides / 686 tiles | `mean LAB = [62.15, 27.85, -10.47]`
   - **Domain B (deep purple / hematoxylin-heavy):** 21 slides / 1,029 tiles | `mean LAB = [46.12, 25.53, -20.65]`
   - Confirmed clear cross-slide H&E shift **and** flagged **organ/density confounding** (Domain B visually contained denser, darker lymphocyte-heavy regions).
5. **Visual inspection after every run:** Checking generated PNGs exposed `ConvTranspose2d` checkerboards in CycleGAN Run 1 (fixed via Resize-Conv in Run 2) and confirmed clean pink ↔ purple translation with zero black collapse in fixed Macenko.

### What Was *Not* Fully Analyzed (Known Gaps)
- Per-organ breakdown of the **final** `v2` 3-seed results (only aggregate 9-slide stats + `rigorous_ablation_per_slide.csv` exist).
- Dedicated **out-of-domain stain test** (train only on Domain A slides → evaluate strictly on Domain B slides).
- Quantitative **FID / KID** or nuclear-centroid shift audit on CycleGAN `Fake B` images.
