# Semantic Segmentation of Polythermal Glaciers from Ground-Penetrating Radar

Code accompanying the paper: *utomatic classification of cold ice, temperate ice and bedrock from ground penetrating radar data of polythermal glaciers using deep learning techniques* (in revision).

## Overview

This repository contains the training code for a **Feature Pyramid Network (FPN)** with a ResNet-34 encoder to perform pixel-wise semantic segmentation of GPR (Ground-Penetrating Radar) radargrams from polythermal glaciers in Svalbard. The model classifies each pixel into one of three classes:

- **0 — Cold ice**: the upper cold layer of the glacier
- **1 — Temperate ice**: the lower warm layer
- **2 — Bedrock**: the glacier bed

The Cold-Temperate Transition Surface (CTS) and bedrock reflectors are identified as the boundaries between these classes.

## Repository structure

```
.
├── experiment_1.ipynb        # Exp 1: real GPR only
├── experiment_2.ipynb        # Exp 2: real + gprMax 
├── experiment_3.ipynb        # Exp 3: real data cut to ~200 m segments
├── experiment_4.ipynb        # Exp 4: cut real + gprMax 
├── utils/
│   ├── gpr_ml.py              # Dataset classes and data loading utilities
│   └── models.py              # LightningModule wrappers for FPN (3-class)
├── data/
│   └── README.md              # Data download instructions (structure + Zenodo link)
├── requirements.txt
└── LICENSE
```


## Installation

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is strongly recommended for training.

## Data

The GPR dataset from Svalbard (Grenfiordbreen, Elfenbeinbreen, Recherchebreen, Sveigbreen 2014/2022, Fridtjovbreen) and the synthetic gprMax radargrams are available at [**Zenodo – DOI: TODO**].

Download the dataset and place it under `data/` following the structure described in [data/README.md](data/README.md).

## Usage

1. Download the dataset and set up `data/` (see above).
2. Open the notebook for the experiment you want to reproduce, from the repository root:
   ```bash
   jupyter notebook experiment_1_real_data.ipynb
   ```
3. Each notebook is self-contained: run **Kernel → Restart & Run All**.
4. Training logs are saved under `logs/` (TensorBoard format):
   ```bash
   tensorboard --logdir=logs/
   ```
5. After training, update the `CHECKPOINT` variable in the evaluation cell with the best checkpoint path and run that cell.

## Model architecture

- **Architecture**: Feature Pyramid Network (FPN) — [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch)
- **Encoder**: ResNet-34, pretrained on ImageNet
- **Input**: single-channel (grayscale) radargram, resized to 256 × 256, log-compressed amplitude
- **Output**: 3-class softmax mask (cold ice / temperate ice / bedrock)
- **Loss**: Cross-Entropy
- **Optimizer**: Adam with cosine annealing LR scheduler

## Citation

If you use this code or dataset, please cite:

Work in revision.

```bibtex

```

## License

MIT — see [LICENSE](LICENSE).
