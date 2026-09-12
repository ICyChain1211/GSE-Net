<div align="center">

# GSE-Net

### Enhancing Geostationary Supercooled Water Cloud Identification<br>Using Hyperspectral Infrared Sounder Measurements

**Accepted to IEEE Transactions on Geoscience and Remote Sensing (TGRS)**

Yi Chen · Tingting Zhou · Zhixin Yang · Bin Guo · Miao Cai<br>
Mohammed A. A. Al-qaness · Fei Zhang · Artur Pedro Madal · Haoyang Fu

[![Paper status](https://img.shields.io/badge/IEEE_TGRS-Accepted-00629B)](#citation)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-3d9970)](LICENSE)

[Overview](#overview) · [Results](#results) · [Quick start](#quick-start) · [Paper figures](assets/) · [Citation](#citation)

</div>

## Overview

**Identify supercooled water clouds from space, without reanalysis inputs at inference.**

GSE-Net (Graph-based Spectral Ensemble Network) combines FY-4B/AGRI thermal infrared observations with same-platform GIIRS hyperspectral measurements for day-and-night cloud-phase identification. GIIRS supplies atmospheric-state information that complements AGRI, supporting near-real-time applications using satellite observations with hour-scale refresh characteristics.

<p align="center">
  <img src="assets/framework.png" alt="GSE-Net architecture: GIIRS spectral graph compression, AGRI scene features, bidirectional FiLM fusion, and a BatchEnsemble cloud-phase classifier." width="100%">
</p>

- **Spectral Graph Compressor (SGC):** refines selected GIIRS channels using actual-wavenumber neighborhoods and compresses 149 inputs into a 32-dimensional embedding.
- **Bidirectional FiLM:** lets spectral and scene features condition each other before fusion.
- **Efficient ensemble:** predicts clear sky, ice cloud, warm water cloud, and supercooled water cloud with a shared BatchEnsemble MLP.

## Results

Evaluated against **CALIPSO C-Pro** over China and adjacent regions, using observations from July 2022 to June 2023. Values below are the paper's **fivefold mean ± standard deviation (%)**.

| Input configuration | Overall accuracy | Macro F1 | SWC F1 |
| :--- | ---: | ---: | ---: |
| AGRI only | 87.68 ± 0.24 | 81.56 ± 1.23 | 78.92 ± 0.89 |
| AGRI + ERA5 | 91.40 ± 0.21 | 88.70 ± 0.64 | 86.33 ± 0.74 |
| **AGRI + GIIRS (GSE-Net)** | **92.31 ± 0.18** | **89.53 ± 0.84** | **89.33 ± 0.64** |

**+10.41 percentage points in SWC F1 over AGRI only**, and +3.00 over AGRI + ERA5.

<p align="center">
  <img src="assets/case-study.png" alt="23 January 2023 case study: true-color imagery, SWC margins, cloud-phase maps, and along-track comparison with CALIPSO." width="100%">
</p>

*Eastern China, 23 January 2023, 06:30 UTC. Pink denotes SWC in the phase maps. The CALIPSO track provides the reference for the along-track comparison.*

<details>
<summary>View pooled fivefold confusion matrices</summary>

![Precision- and recall-normalized confusion matrices](assets/confusion-matrix.png)

Rows are CALIPSO reference classes; columns are predictions. The left matrix is normalized by predicted-class column, and the right by reference-class row.

</details>

## Quick start

```bash
git clone https://github.com/ICyChain1211/GSE-Net.git
cd GSE-Net
pip install -r requirements.txt
```

Place five pre-built files, `fold1.feather` through `fold5.feather`, in `./data`. Each must contain:

| Columns | Contents |
| :--- | :--- |
| `AGRI_BT_09` … `AGRI_BT_15` | Seven AGRI brightness temperatures |
| `SAZ`, `lccs` | Satellite zenith angle and land-cover class |
| 149 `giirs_lw_chXXX` columns | Selected GIIRS channels listed in [constants.py](gsenet/constants.py) |
| `SWC_Label` | `1` = CS, `2` = IC, `3` = WWC, `4` = SWC |

Adjacent-channel brightness-temperature differences are computed by the loader. Normalization is fitted on training folds only.

```bash
# One rotation: three training folds, one validation fold, one test fold
python train.py --data-dir ./data --output-dir ./outputs --test-fold 1

# All five rotations
python run_five_fold.py --data-dir ./data --output-dir ./outputs
```

The five-rotation run writes aggregated metrics to `outputs/five_fold_summary.json`. **Data and pretrained weights are not included**; this release expects already collocated Feather folds.

## Citation

If you use this work, please cite the paper. The entry below reflects acceptance; final DOI and publication metadata will be added when available.

```bibtex
@article{chen2026gsenet,
  title   = {Enhancing Geostationary Supercooled Water Cloud Identification Using Hyperspectral Infrared Sounder Measurements},
  author  = {Chen, Yi and Zhou, Tingting and Yang, Zhixin and Guo, Bin and Cai, Miao and Al-qaness, Mohammed A. A. and Zhang, Fei and Madal, Artur Pedro and Fu, Haoyang},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {Accepted for publication}
}
```

Code is released under the [MIT License](LICENSE). For questions, please open an [issue](https://github.com/ICyChain1211/GSE-Net/issues).
