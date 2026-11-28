# BenthicComplexVision: Supplementary Materials

Code to reproduce the experiments, quantitative analyses and figures in the manuscript *"BenthicComplexVision: AI-based structural complexity estimation from single underwater images"*.

BenthicComplexVision estimates rugosity, fractal dimension and height range from a single top-down reef image, using monocular depth-estimation models. The manuscript compares it against photogrammetry (Agisoft Metashape) on five synthetic reef models with ground truth and on 17 natural reef quadrats from French Polynesia.

**Links**
- Manuscript data and code (Zenodo): https://zenodo.org/records/20519934?token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6IjQwMWVjMDZmLTk0ZTItNDAwOS1iZGRmLTI3MTk2MGYxZTk4ZCIsImRhdGEiOnt9LCJyYW5kb20iOiJiNzQ2MDZmZTVhN2FkMzAzN2RhMzY2MDNiM2Q0OTFmNiJ9.PXi_kN1xol6kbPZcQKnSj-uW-nbbOpmer5-1qRXiR6gegTmfKRyP45DRTBAFdo3nv5WEXRfQaQf-OTUrDbrFrg
- Web tool and user manual: https://benthic-complex-vision.hkustvgd.com/
- Video demo: https://youtu.be/HnpyYJRPlvg

---

## Contents

- [Repository structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Step 0: Download the dataset](#step-0-download-the-dataset)
- [Stage 1: Depth map inference](#stage-1-depth-map-inference)
- [Stage 2: Analysis pipeline](#stage-2-analysis-pipeline)
- [Outputs](#outputs)
- [Notes and troubleshooting](#notes-and-troubleshooting)

---

## Repository structure

The code is in this repository. The data is not, and must be downloaded from Zenodo (see Step 0).

```text
.
├── benthicvision/                  # Core analysis library
│   └── analysis.py                 # Rugosity, fractal dimension, colony height (class Analysis)
├── Depth-Anything-V2/              # Depth Anything V2 repository + prediction scripts
├── Marigold/                       # Marigold repository + prediction script
├── MoGe/                           # MoGe repository + prediction script
├── ml-depth-pro/                   # Depth Pro repository + prediction script
├── 1_compute_gradient_rugosity.py  ┐
├── 2_fractial_dimension.py         │
├── 3_compute_colony_height.py      │ Stage 2: metrics (1–3),
├── 4_figure_4_rugosity.py          │ Figure 4 (4–6), Figure 3 (7–9),
├── 5_figure_4_fractial_dimension.py│ supplementary Figure 1 (10–12)
├── 6_figure_4_fractial_dimension_absolute.py
├── 7_figure_3_rugosity.py
├── 8_figure_3_fracial_dimension.py
├── 9_figure_3_colony_height.py
├── 10_sup_figure_1_colony_height.py
├── 11_sup_figure_1_fractal_dimension.py
└── 12_sup_figure_1_rugosity.py
```

After the Zenodo download (Step 0), the repository root also contains the data folders: `public_dataset/`, `gt_depth_maps/`, and `output/`. Stage 1 creates `output_dataset/` and Stage 2 creates `figure/`.

---

## Prerequisites

1. **Python** 3.10 or newer.
2. **CUDA GPU** recommended. The inference scripts fall back to CPU (or MPS on Apple silicon).
3. **Model environments (Stage 1).** Each depth model is a separate sub-repository with its own dependencies. Follow the README inside `Depth-Anything-V2/`, `Marigold/`, `MoGe/` and `ml-depth-pro/` to set them up before running the prediction scripts.
4. **Analysis environment (Stage 2).** The analysis and figure scripts need only:
   ```bash
   pip install numpy pandas matplotlib scipy opencv-python openpyxl
   ```
   `openpyxl` is needed by pandas to read and write `.xlsx` files.
5. **Agisoft Metashape** is needed only to regenerate the photogrammetry results. The downloaded data already includes them (see Step 0).
6. **Model weights** must be downloaded separately (see Stage 1).

---

## Step 0: Download the dataset

All input images, ground-truth data and photogrammetry reference values are on Zenodo:

**https://zenodo.org/records/20519934?token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6IjQwMWVjMDZmLTk0ZTItNDAwOS1iZGRmLTI3MTk2MGYxZTk4ZCIsImRhdGEiOnt9LCJyYW5kb20iOiJiNzQ2MDZmZTVhN2FkMzAzN2RhMzY2MDNiM2Q0OTFmNiJ9.PXi_kN1xol6kbPZcQKnSj-uW-nbbOpmer5-1qRXiR6gegTmfKRyP45DRTBAFdo3nv5WEXRfQaQf-OTUrDbrFrg**

Download the archive and extract it into the repository root, so that these folders sit next to the scripts:

| Folder | Contents |
|---|---|
| `public_dataset/` | Input top-down images: `RealReefTopDown/` (17 natural reef quadrats) and `SyntheticReefTopDown/` (CR1–CR5) |
| `gt_depth_maps/` | Ground-truth depth maps (`.npy`) for CR1–CR5 |
| `output/` | Reference values: `photogrammetry.xlsx` (Metashape, natural reefs) and `artifical_reef_gt.xlsx` (physical measurements of the synthetic reefs). Stage 2 needs both. |

---

## Stage 1: Depth map inference

Run each prediction script from inside its model folder, so that local imports resolve. The scripts take these arguments:

- `--input_dataset`: path to `public_dataset/`
- `--output_dataset`: path to `output_dataset/`
- `--model_path`: path to the checkpoint

Depth Anything V2, MoGe and Depth Pro default `--input_dataset` to `../public_dataset` and `--output_dataset` to `../output_dataset`. Marigold requires both arguments and has no defaults.

### Depth Anything V2 (relative depth)

```bash
cd Depth-Anything-V2
python prediction_depth_anything.py \
    --input_dataset ../public_dataset \
    --output_dataset ../output_dataset \
    --model_path /path/to/depth_anything_v2_vitl.pth
```
Output: `output_dataset/DepthAnything/`

### Depth Anything V2, Hypersim (metric)

```bash
cd Depth-Anything-V2
python prediction_depth_anything_hypersim.py \
    --input_dataset ../public_dataset \
    --output_dataset ../output_dataset \
    --model_path /path/to/depth_anything_v2_metric_hypersim_vitl.pth
```
Output: `output_dataset/DepthAnything_Hypersim/`

### Depth Anything V2, VKITTI (metric)

This is the variant used by BenthicComplexVision in the manuscript (ViT-L, about 335 million parameters, Apache 2.0 weights).

```bash
cd Depth-Anything-V2
python prediction_depth_anything_vkitti.py \
    --input_dataset ../public_dataset \
    --output_dataset ../output_dataset \
    --model_path /path/to/depth_anything_v2_metric_vkitti_vitl.pth
```
Output: `output_dataset/DepthAnything_VKITTI/`

### Marigold

```bash
cd Marigold
python prediction_marigold.py \
    --input_dataset ../public_dataset \
    --output_dataset ../output_dataset \
    --model_path prs-eth/marigold-depth-v1-1
```
`--input_dataset` and `--output_dataset` are required for this script. `--model_path` defaults to the Hugging Face model shown above, and can also be a local Diffusers pipeline directory.

Output: `output_dataset/Marigold/`

### MoGe

```bash
cd MoGe
python prediction_moge.py \
    --input_dataset ../public_dataset \
    --output_dataset ../output_dataset \
    --model_path /path/to/moge_checkpoint.pt
```
Output: `output_dataset/MOGE/`

### Depth Pro

```bash
cd ml-depth-pro
python prediction_depth_pro.py \
    --input_dataset ../public_dataset \
    --output_dataset ../output_dataset \
    --model_path /path/to/depth_pro.pt
```
Output: `output_dataset/Depth_Pro/`

### Check the outputs

After all six variants have run, `output_dataset/` should contain one folder per model. Each folder has `RealReefTopDown/` and `SyntheticReefTopDown/` subfolders, each holding `.npy` depth maps with the same base names as the input images.

---

## Stage 2: Analysis pipeline

Return to the repository root and run the scripts in numerical order (1 to 12). Scripts 1–3 read `output_dataset/` and write the metric tables to `output/`. Scripts 4–12 read those tables and write the figures to `figure/`.

### Metrics (scripts 1–3)

| Script | Metric | Command | Default output |
|---|---|---|---|
| 1 | Gradient rugosity | `python 1_compute_gradient_rugosity.py` | `output/rugosity.xlsx` |
| 2 | Fractal dimension | `python 2_fractial_dimension.py` | `output/fractial_dimension.xlsx` |
| 3 | Colony height | `python 3_compute_colony_height.py` | `output/colony_height.xlsx` |

Scripts 1–3 use `benthicvision.analysis.Analysis` for the calculations. They accept `--input_dataset` and `--output_path` (script 3 also takes `--reference_folder` and `--gt_path`).

### Figure 4: natural reefs (scripts 4–6)

These compare the depth-based estimates with the photogrammetry values for the 17 natural reef quadrats.

| Script | Panel | Command | Default output |
|---|---|---|---|
| 4 | Rugosity scatter | `python 4_figure_4_rugosity.py` | `figure/figure_4_rugosity.svg` |
| 5 | Fractal dimension scatter | `python 5_figure_4_fractial_dimension.py` | `figure/figure_4_fractial_dimension.svg` |
| 6 | Fractal dimension absolute error | `python 6_figure_4_fractial_dimension_absolute.py` | `figure/figure_4_fractial_dimension_absolute.svg` |

Script 4 reads `output/rugosity.xlsx` and `output/photogrammetry.xlsx`. Scripts 5 and 6 read `output/fractial_dimension.xlsx` and `output/photogrammetry.xlsx`.

### Figure 3: synthetic reefs (scripts 7–9)

These compare the estimates with the ground-truth values for the five synthetic reefs (CR1–CR5).

| Script | Panel | Command | Default output |
|---|---|---|---|
| 7 | Rugosity error | `python 7_figure_3_rugosity.py` | `figure/figure_3_rugosity.svg` |
| 8 | Fractal dimension error | `python 8_figure_3_fracial_dimension.py` | `figure/figure_3_fracial_dimension.svg` |
| 9 | Colony height error | `python 9_figure_3_colony_height.py` | `figure/figure_3_colony_height.svg` |

Scripts 7–9 do not create `figure/`. If the folder is missing, create it first with `mkdir figure`.

### Supplementary Figure 1 (scripts 10–12)

| Script | Panel | Command | Default output |
|---|---|---|---|
| 10 | Colony height (extended) | `python 10_sup_figure_1_colony_height.py` | `figure/sub_figure_2_colony_height.svg` |
| 11 | Fractal dimension (extended) | `python 11_sup_figure_1_fractal_dimension.py` | `figure/sub_figure_2_fractal_dimension.svg` |
| 12 | Rugosity (extended) | `python 12_sup_figure_1_rugosity.py` | `figure/sub_figure_2_rugosity.svg` |

---

## Outputs

**Tables in `output/`**

| File | Created by | Description |
|---|---|---|
| `rugosity.xlsx` | Script 1 | Gradient rugosity per site and model |
| `fractial_dimension.xlsx` | Script 2 | Fractal dimension per site and model |
| `colony_height.xlsx` | Script 3 | Colony height per site and model |
| `photogrammetry.xlsx` | Supplied (Step 0) | Metashape reference values for the natural reef quadrats |
| `artifical_reef_gt.xlsx` | Supplied (Step 0) | Ground-truth values for the synthetic reefs |

**Figures in `figure/`**

| File | Script | Manuscript |
|---|---|---|
| `figure_3_rugosity.svg` | 7 | Figure 3 |
| `figure_3_fracial_dimension.svg` | 8 | Figure 3 |
| `figure_3_colony_height.svg` | 9 | Figure 3 |
| `figure_4_rugosity.svg` | 4 | Figure 4a |
| `figure_4_fractial_dimension.svg` | 5 | Figure 4b |
| `figure_4_fractial_dimension_absolute.svg` | 6 | Figure 4c |
| `sub_figure_2_colony_height.svg` | 10 | Supplementary Figure 1 |
| `sub_figure_2_fractal_dimension.svg` | 11 | Supplementary Figure 1 |
| `sub_figure_2_rugosity.svg` | 12 | Supplementary Figure 1 |

---

## Notes and troubleshooting

1. **Model weights are not included.** Download the official checkpoints for Depth Anything V2, Marigold, MoGe and Depth Pro, and check each model's licence. Links are in the README inside each sub-folder.
2. **Re-running steps.** Each script overwrites its outputs, so you can re-run any step after changing parameters.
3. **Missing reference files.** If Stage 2 fails with a "file not found" error for `photogrammetry.xlsx` or `artifical_reef_gt.xlsx`, check that Step 0 was completed and that both files are in `output/`.
