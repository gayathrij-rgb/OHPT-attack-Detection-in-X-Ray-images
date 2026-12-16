# OHPT-Net

**Detection, localization and restoration of digitally generated overhead projection transparency (OHPT)-inspired manipulations in CT images**

Code accompanying the manuscript *"OHPT-Net: A Multi-Stage Deep Learning Framework for Detection, Localization, and Restoration of Digitally Generated Overhead Projection Transparency-Inspired Attacks in Computed Tomography Images"*.

> **Scope.** All manipulations are generated **digitally** on stored, reconstructed 2D CT slices. X-ray attenuation, projection and CT reconstruction are not modelled. No physical acquisition experiment and no radiologist assessment is included.

![Block diagram of the attack model](figures/OHPT_IEEE_block_diagram.png)

---

## 1. What this repository contains

| Part | Description |
|---|---|
| Attack model | Alpha-compositing of a semi-transparent overlay: `x_attacked = (1 - alpha) * x + alpha * tau * T`, with a Gaussian-smoothed opacity map `alpha = alpha_0 * (G_sigma * M) / max(G_sigma * M)`. Two objectives: **fabrication** (bright textured overlay) and **concealment** (darkened, blurred copy of the slice). Patterns: single-spot, edge-based, occlusion. |
| Pipeline | ConvNeXt-V2 **detector** -> ConvNeXt-V2 **router** (fabrication / concealment) -> **SegFormer** (MiT-B2) localizer -> **Restormer** restorer. One SegFormer and one Restormer per objective. |
| Comparison methods | YOLOv11n-Seg, SCSE U-Net with a classical rule, Stable Diffusion v1.5 inpainting, OpenCV Telea and Navier-Stokes. They are kept only for comparison. |
| Evaluation | Scan-level splits and confidence intervals, external validation, annotated-nodule analysis, independently generated manipulations, diagnostic-preservation checks, repeated seeds and a timing protocol. |

OHPT-Net does **not** propose a new network architecture. The detector, router, localizer and restorer are established models. The contributions are the attack model, the objective-aware pipeline and the evaluation protocol.

---

## 2. Repository layout

```
OHPT-Net/
├── notebooks/
│   ├── 01_main_pipeline_SegFormer_Restormer.ipynb      # run first: data, attacks, training, evaluation
│   ├── 02_original_design_with_external_validation.ipynb
│   ├── 03_external_validation_LUNA16_subsets_1_2.ipynb
│   ├── 04_annotated_nodule_subgroup.ipynb
│   ├── 05_independent_manipulation_types.ipynb
│   ├── 06_end_to_end_SegFormer_pipeline.ipynb
│   ├── 07_diagnostic_preservation.ipynb
│   ├── 08_repeated_seeds.ipynb
│   ├── 09_timing_protocol.ipynb
│   └── 10_restorer_selection_validation.ipynb
├── cells/              # the same evaluation cells as plain .py files
├── analysis/           # pixel-variation analysis
├── figures/            # figure scripts and the block diagram
├── pipeline_legacy/    # earlier pipeline script and notebook
├── requirements.txt
├── .gitignore
└── LICENSE
```

Notebooks are stored **without outputs**.

---

## 3. Data (not included)

| Dataset | Use | Source |
|---|---|---|
| LUNA16 (888 scans from LIDC-IDRI, 10 subsets, CC BY 4.0) | Subset 0 for development; subsets 1 and 2 for external validation | https://luna16.grand-challenge.org/ |
| SARS-CoV-2 CT-scan dataset (2,481 images, 120 patients) | Second development dataset | Kaggle: `plameneduardo/sarscov2-ctscan-dataset` |

Development set: 1,000 LUNA16 axial slices (lung window, centre -600 HU, width 1500 HU) and 1,000 SARS-CoV-2 images, all converted to grayscale and resized to 512 x 512. One attacked image per source image gives 2,000 original/attacked pairs (1,000 fabrication, 1,000 concealment), split about 80:10:10 by scan for LUNA16 and by image for SARS-CoV-2.

The SARS-CoV-2 download uses `kagglehub` and needs **your own Kaggle login** (`kagglehub.login()` when asked).

> **Never commit `kaggle.json`, tokens or any credentials.** The `.gitignore` excludes them.

---

## 4. Installation

The notebooks are written for **Google Colab with a GPU runtime** (the reported timings are from a Tesla T4).

```bash
pip install -r requirements.txt
```

The first cell of notebook 01 installs: `timm`, `segmentation-models-pytorch`, `ultralytics`, `SimpleITK`, `einops`, `kagglehub`, `diffusers`, `transformers`, `accelerate`, `lpips`, `torchmetrics`, `pycocotools`, `openpyxl`.

---

## 5. How to run

1. Open `notebooks/01_main_pipeline_SegFormer_Restormer.ipynb` in Colab and select a GPU runtime.
2. Run the cells in order. Mount Google Drive when asked. Weights, per-case CSV files and restored images are written there:
   - weights and training histories: `{OUT}/weights/` (one `{tag}_history.json` per trained model)
   - restored images: `{OUT}/restored/{objective}/{method}/{predicted|ground_truth}/{id}.png`
3. Training is skipped when `{OUT}/weights/{tag}_history.json` already exists, so a run can be resumed.
4. Run notebooks `03` to `10` for the individual evaluations. They rebuild the models from the weights saved by notebook 01.

| Notebook | Evaluation |
|---|---|
| 03 | Unseen LUNA16 scans (subsets 1 and 2) |
| 04 | Concealment attacks on annotated nodules, by placement |
| 05 | Five independently generated manipulation types |
| 06 | End-to-end SegFormer + Restormer pipeline vs the original design |
| 07 | Diagnostic preservation (COVID-19 classifier, nodule contrast and size, new structures) |
| 08 | Repeated training runs, seeds 42, 7 and 123, scan-level bootstrap |
| 09 | Latency protocol (10 warm-up passes, synchronization, real test images) |
| 10 | Restorer selection on the validation split |

---

## 6. Main results reported in the manuscript

Final configuration: SegFormer localization and Restormer restoration for both objectives.

| Result | Value |
|---|---|
| Detection (ConvNeXt-V2) | 96.10% accuracy, AUC 0.991 |
| Localization Dice, mean over 3 seeds, fabrication | SegFormer 0.929, YOLOv11n-Seg 0.910 |
| Localization Dice, mean over 3 seeds, concealment | SegFormer 0.889, SCSE U-Net 0.873 |
| Restoration PSNR with predicted masks (Restormer) | 31.75 -> 46.60 dB (fabrication), 33.79 -> 45.62 dB (concealment) |
| Complete pipeline, 205 attacked test images | SegFormer + Restormer: Dice 0.862 (95% CI 0.825-0.896), PSNR 45.70 dB |
| Original design (YOLOv11n-Seg + ensemble) | Dice 0.843, PSNR 45.52 dB |
| Stable Diffusion for concealment restoration | PSNR 39.13 dB end to end; lowers fidelity and adds structures |
| Latency (Tesla T4, batch size 1, FP32) | 302.7 ms per fabrication image |

See the manuscript for confidence intervals, statistical tests and caveats.

---

## 7. Limitations

- Digital attacks on stored slices only; physical realizability is not tested.
- The SARS-CoV-2 dataset has no patient identifier, so that half is split by image and patient leakage cannot be excluded. The LUNA16 half is split by scan.
- Development used two public datasets; the external check used two further LUNA16 subsets from the same collection, which are not independent datasets.
- Models depend on the training attack generator: recall fell to 0.04-0.73 on independently generated manipulations.
- Restoration was judged by image fidelity and automatic diagnostic proxies, not by a radiologist.
- The code was developed and run in Google Colab; model weights and data are not distributed here.

---

## 8. Citation

If you use this code, please cite the manuscript:

```
[Authors]. OHPT-Net: A Multi-Stage Deep Learning Framework for Detection, Localization,
and Restoration of Digitally Generated Overhead Projection Transparency-Inspired Attacks
in Computed Tomography Images. [Journal, year, DOI to be added after publication].
```

Please also cite the LUNA16 / LIDC-IDRI and SARS-CoV-2 CT-scan dataset papers.

## 9. License

Released under the MIT License (see `LICENSE`). **Authors: confirm the licence and the copyright holder before publishing.**

## 10. Contact

[Corresponding author name and email, to be added]
