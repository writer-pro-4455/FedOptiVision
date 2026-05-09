# FedOptiVision

**Privacy-Preserving Federated Continual Learning for Multimodal Ophthalmic Diagnosis**

> This repository contains the official implementation associated with the manuscript:
>
> **Sobiyaa P.** "FedOptiVision: Privacy-Preserving Federated Continual Learning for Multimodal Ophthalmic Diagnosis." *The Visual Computer*, 2025 (under review).
>
> **If you use this code or build upon this work, please cite the manuscript above.**

---

## Overview

FedOptiVision is a privacy-preserving federated multimodal deep learning framework for multi-disease ophthalmic diagnosis across heterogeneous clinical environments. It simultaneously addresses three core barriers to real-world clinical AI deployment:

| Barrier | FedOptiVision Solution |
|---|---|
| Patient data privacy | Federated learning (FedAvg) + Differential Privacy (DP-SGD, ε=2.1) |
| Static model architecture | Elastic Weight Consolidation (EWC) continual learning |
| Inter-site distribution shift | Domain-Adaptive Normalization (DAN) layers (local, not federated) |

### Key Results

| Metric | Value |
|---|---|
| Overall Accuracy | **95.4%** |
| Macro-F1 | **92.8%** |
| AUC | **0.973** |
| Continual learning forgetting (4 rounds) | **< 1.7%** |
| Differential privacy guarantee | **ε = 2.1, δ = 10⁻⁵** |
| Inference latency (T4 GPU + Grad-CAM) | **194 ms/image** |
| ONNX export latency | **168 ms/image** |

---

## Architecture

```
FedOptiVision
├── FundusEncoder       EfficientNet-V2-S  +  DAN  →  v_f ∈ R^1280
├── OCTEncoder          ViT-Base/16        +  DAN  →  v_o ∈ R^768
├── SlitLampEncoder     ResNet-18 + BiLSTM +  DAN  →  v_s ∈ R^1024
│
├── AttentionFusion     Learned attention weights → V_fused ∈ R^512
└── MetaClassifier      512 → 256 → 128 → n_classes  (Sigmoid, multi-label)
```

DAN parameters are maintained **locally** at each federated node and are **never** transmitted to the aggregation server. All other parameters are shared via FedAvg.

---

## Installation

### Option 1: pip

```bash
git clone https://github.com/sobiyaa/FedOptiVision.git
cd FedOptiVision
pip install -r requirements.txt
```

### Option 2: conda

```bash
git clone https://github.com/sobiyaa/FedOptiVision.git
cd FedOptiVision
conda env create -f environment.yml
conda activate fedoptivision
```

### Requirements

- Python 3.9+
- PyTorch 2.1.0
- Opacus 1.3.0 (differential privacy)
- timm 0.9.7 (EfficientNet-V2, ViT backbones)
- Captum 0.6.0 (explainability)
- Albumentations 1.3.1 (augmentation)

Full dependency list: [`requirements.txt`](requirements.txt)

---

## Quick Start

### 1. Prepare Datasets

Download datasets from their official sources (see [`data/README.md`](data/README.md)):

```bash
# Generate annotation CSVs for each dataset
python scripts/prepare_eyepacs.py   --data_root data/eyepacs/
python scripts/prepare_aptos.py     --data_root data/aptos/
python scripts/prepare_oct2017.py   --data_root data/oct2017/
python scripts/prepare_rfmid.py     --data_root data/rfmid/
python scripts/prepare_rimone.py    --data_root data/rimone/
```

### 2. Create Federated Node Splits

```bash
python scripts/create_federated_split.py \
    --data_root data/ \
    --num_nodes 10 \
    --alpha 0.5 \
    --output_dir data/federated_splits/
```

### 3. Train (Federated with DP)

```bash
python train_federated.py --config config/default_config.yaml
```

**Optional overrides:**

```bash
# Disable DP for ablation
python train_federated.py --config config/default_config.yaml --no_dp

# Change noise multiplier
python train_federated.py --config config/default_config.yaml \
    --noise_multiplier 2.0
```

### 4. Evaluate

```bash
# Evaluate all nodes
python scripts/evaluate.py \
    --checkpoint checkpoints/final_model.pt \
    --config config/default_config.yaml

# Evaluate a specific node
python scripts/evaluate.py \
    --checkpoint checkpoints/final_model.pt \
    --node_id 9
```

### 5. Export to ONNX

```bash
python scripts/export_onnx.py \
    --checkpoint checkpoints/final_model.pt \
    --output checkpoints/fedoptivision.onnx \
    --benchmark
```

---

## Configuration

All hyperparameters are in [`config/default_config.yaml`](config/default_config.yaml).
Key parameters:

| Parameter | Value | Description |
|---|---|---|
| `federated.num_nodes` | 10 | Number of federated nodes (K) |
| `federated.communication_rounds` | 100 | Total rounds (T) |
| `federated.local_epochs` | 5 | Local epochs per round (E) |
| `privacy.noise_multiplier` | 1.1 | DP noise sigma (→ ε=2.1) |
| `privacy.max_grad_norm_fundus` | 1.0 | Gradient clipping for fundus encoder |
| `privacy.max_grad_norm_oct` | 0.8 | Gradient clipping for OCT encoder |
| `continual_learning.ewc_lambda` | 5000 | EWC consolidation strength |
| `training.lr_min / lr_max` | 5e-5 / 1e-3 | Cyclical LR range |
| `training.focal_gamma` | 2.0 | Focal loss focusing parameter |
| `training.label_smoothing` | 0.1 | Label smoothing epsilon |

---

## Repository Structure

```
FedOptiVision/
├── README.md
├── requirements.txt
├── environment.yml
├── CITATION.cff
├── LICENSE
│
├── config/
│   └── default_config.yaml         ← all hyperparameters
│
├── models/
│   ├── __init__.py
│   ├── fedoptivision.py            ← full model (top-level)
│   ├── encoders.py                 ← FundusEncoder, OCTEncoder, SlitLampEncoder
│   ├── fusion.py                   ← AttentionFusion, MetaClassifier
│   ├── dan.py                      ← Domain-Adaptive Normalization
│   ├── ewc.py                      ← Elastic Weight Consolidation
│   └── losses.py                   ← Focal Loss + Label Smoothing
│
├── federated/
│   ├── __init__.py
│   ├── aggregator.py               ← FedAvg aggregation server
│   └── dp_sgd.py                   ← DP-SGD gradient sanitization
│
├── data/
│   ├── README.md                   ← dataset download instructions
│   └── datasets.py                 ← PyTorch Dataset classes
│
├── scripts/
│   ├── evaluate.py                 ← evaluation pipeline
│   ├── explainability.py           ← Grad-CAM + SHAP
│   ├── export_onnx.py              ← ONNX export + benchmark
│   └── create_federated_split.py   ← non-IID data partitioning
│
├── train_federated.py              ← main training entry point
├── checkpoints/                    ← saved model checkpoints
├── logs/                           ← training logs
└── results/                        ← evaluation outputs
```

---

## Reproducibility

All experiments use fixed random seeds (`seed=42` for PyTorch, NumPy, and Python).
Hyperparameter configurations are fully documented in `config/default_config.yaml`.
Training is tracked via Weights & Biases (set `logging.use_wandb: true` in config).

Hardware used: NVIDIA Tesla T4 GPU (16 GB VRAM), mixed-precision FP16 training.

---

## Datasets

| Dataset | Modality | Source |
|---|---|---|
| EyePACS | Fundus | [Kaggle](https://www.kaggle.com/c/diabetic-retinopathy-detection) |
| APTOS 2019 | Fundus | [Kaggle](https://www.kaggle.com/c/aptos2019-blindness-detection) |
| OCT2017 | OCT | [Mendeley](https://data.mendeley.com/datasets/rscbjbr9sj/3) |
| RFMiD | Fundus | [IEEE DataPort](https://ieee-dataport.org/open-access/retinal-fundus-multi-disease-image-dataset-rfmid) |
| RIM-ONE | Fundus | [rimone.retinaanalysis.org](https://rimone.retinaanalysis.org/) |

See [`data/README.md`](data/README.md) for full download and preprocessing instructions.

---

## Citation

If you use FedOptiVision in your research, please cite:

```bibtex
@article{sobiyaa2025fedoptivision,
  title   = {FedOptiVision: Privacy-Preserving Federated Continual Learning
             for Multimodal Ophthalmic Diagnosis},
  author  = {Sobiyaa, P},
  journal = {The Visual Computer},
  year    = {2025},
  note    = {Under review}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Contact

**Sobiyaa P** — sobiyaa@bitsathy.ac.in
Bannari Amman Institute of Technology, Sathyamangalam, Tamil Nadu, India
