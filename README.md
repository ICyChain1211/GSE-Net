<div align="center">

# GSE-Net: Graph-based Spectral Ensemble Network

### Enhancing Geostationary Supercooled Water Cloud Identification<br>Using Hyperspectral Infrared Sounder Measurements

**IEEE Transactions on Geoscience and Remote Sensing (TGRS), 2026**

Yi Chen · Tingting Zhou · Zhixin Yang · Bin Guo · Miao Cai<br>
Mohammed A. A. Al-qaness · Fei Zhang · Artur Pedro Madal · Haoyang Fu

[![Paper](https://img.shields.io/badge/Paper-IEEE_TGRS_2026-00629B)](https://ieeexplore.ieee.org/document/11674252)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-3d9970)](LICENSE)

[Paper](https://ieeexplore.ieee.org/document/11674252) · [DOI](https://doi.org/10.1109/TGRS.2026.3729162) · [Overview](#overview) · [Case study](#case-study) · [Citation](#citation)

</div>

## Overview

GSE-Net combines FY-4B/AGRI imagery and GIIRS hyperspectral infrared observations for day-and-night supercooled water cloud identification. It brings together spectral graph compression and cross-modal feature fusion in a unified framework.

<p align="center">
  <img src="assets/framework.png" alt="Overview of the GSE-Net framework." width="100%">
</p>

## Case study

<p align="center">
  <img src="assets/case-study.png" alt="Example of cloud-phase identification with GSE-Net and comparison with CALIPSO observations." width="100%">
</p>

*An example over eastern China, with CALIPSO observations for along-track comparison.*

## Citation

If you use this work, please cite the [paper](https://doi.org/10.1109/TGRS.2026.3729162).

```bibtex
@article{chen2026gsenet,
  title   = {Enhancing Geostationary Supercooled Water Cloud Identification Using Hyperspectral Infrared Sounder Measurements},
  author  = {Chen, Yi and Zhou, Tingting and Yang, Zhixin and Guo, Bin and Cai, Miao and Al-qaness, Mohammed A. A. and Zhang, Fei and Madal, Artur Pedro and Fu, Haoyang},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  doi     = {10.1109/TGRS.2026.3729162},
  url     = {https://ieeexplore.ieee.org/document/11674252}
}
```

Code is released under the [MIT License](LICENSE). For questions, please open an [issue](https://github.com/ICyChain1211/GSE-Net/issues).
