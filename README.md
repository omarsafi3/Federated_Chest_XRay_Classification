# 🫁 Federated Deep Learning for Multi-Class Chest X-Ray Classification

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Flower](https://img.shields.io/badge/Flower-Federated_Learning-FF4081?style=for-the-badge&logo=flower&logoColor=white)](https://flower.ai/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

A reproducible research pipeline for **privacy-preserving multi-client federated image classification** on four-class chest X-rays (COVID-19, Normal, Bacterial Pneumonia, Viral Pneumonia). Evaluates custom feature-fused **SE-ResNet50V2** under centralized, IID, and controlled non-IID label distributions with novel aggregation strategies.

---

## 🔬 Key Architectural Highlights

### 1. 🧠 SE-ResNet50V2 Model Architecture
* **Backbone**: Pre-trained ResNet50V2 initialized on ImageNet with frozen early feature extractors.
* **Squeeze-and-Excitation (SE)**: Channel-wise attention mechanisms adaptively recalibrating feature map responses.
* **Multi-Scale Feature Fusion**: Merges `conv4_block6_out` and `conv5_block3_out` with adaptive average pooling to preserve fine-grained spatial and high-level semantic pathology representations.

### 2. 🌐 4-Client Federated Learning System (Flower)
* **Privacy Compliance**: Raw medical imaging data remains strictly local on individual hospital client nodes; only model parameter deltas are transmitted.
* **Controlled Non-IID Partitioning**: Evaluates robustness under Dirichlet label-distribution skew ($\alpha = 0.5$) where each client experiences distinct class imbalances.
* **Custom Inverse Validation-Loss Aggregation**: Weights client updates dynamically based on validation error:
  $$\text{weight}_i \propto \frac{1}{\mathcal{L}_{\text{val}, i} + \varepsilon}$$
  reducing communication rounds and accelerating global model convergence compared to naive sample-weighted FedAvg.

---

## 📊 Verified Empirical Results

Evaluated across **three random seeds (42, 123, 2025)** on **1,705 held-out test images** (curated from 9,213 audited X-rays):

| Training Strategy | Distribution Setting | Mean Test Accuracy | Mean Macro-F1 | vs. Centralized Gap |
| :--- | :--- | :---: | :---: | :---: |
| **Centralized Baseline** | Centralized Pool | **90.4%** | **89.5%** | Baseline |
| **Standard FedAvg** | Non-IID ($\alpha=0.5$) | **89.4%** | **87.9%** | $-1.6\%$ Macro-F1 |
| **Inverse Val-Loss Aggregation (Ours)** | Non-IID ($\alpha=0.5$) | **90.0%** | **88.5%** | **$-0.4\%$ Accuracy / $-1.0\%$ F1** |

> **Key Finding**: Inverse validation-loss aggregation improves mean Macro-F1 by **+0.6 percentage points** over FedAvg under non-IID conditions and approaches centralized benchmark performance within **0.4 percentage points**.

---

## 📂 Project Structure

```text
├── centralized.py            # Centralized upper-bound benchmark training
├── fl_server.py              # Flower federated server with custom aggregation strategies
├── fl_client.py              # Local Flower hospital client training logic
├── common.py                 # SE-ResNet50V2 model definition, metrics, & loaders
├── prepare_partitions.py     # Deterministic IID & Dirichlet Non-IID dataset partitioner
├── validate_dataset.py       # SHA-256 duplicate audit & dataset integrity verification
├── analyze_convergence.py    # Multi-seed convergence & communication round analysis
├── summarize_results.py      # Statistical aggregation across experimental seeds
├── run_all.sh                # End-to-end multi-seed experiment runner
├── setup_runpod.sh           # Cloud GPU environment bootstrapping
└── EXPERIMENT_PROTOCOL.md    # Pre-registered experimental protocol
```

---

## 🚀 Getting Started & Reproduction

### Prerequisites
* Python 3.9+ with CUDA-enabled GPU (RTX 3090 / 4090 / A100 recommended)
* TensorFlow 2.15
* Flower Framework (`flwr >= 1.7.0`)

### 1. Installation
```bash
git clone https://github.com/omarsafi3/Federated_Chest_XRay_Classification.git
cd Federated_Chest_XRay_Classification
pip install -r requirements.txt
```

### 2. Dataset Setup & Partitioning
```bash
# Verify integrity and generate IID & Dirichlet Non-IID partitions
python prepare_partitions.py \
  --data-dir /path/to/central_curated_sourour \
  --output-dir ./partitions \
  --alpha 0.5 \
  --seed 42
```

### 3. Run Experiments
```bash
# Run Centralized Benchmark
python centralized.py --seed 42

# Run 4-Client Federated Training (Inverse Val-Loss)
bash run_federated.sh --strategy inverse_loss --partition dirichlet_a0p5_seed_42 --seed 42
```

---

## 📜 Citation & Research Context
Conducted at the **Digital Research Center of Sfax (CRNS)** as part of research into privacy-preserving distributed artificial intelligence for medical diagnostics.
