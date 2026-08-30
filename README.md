# Domain-Generalized Deep Learning for Robust WiFi LOS/NLOS Classification

Official repository for **Domain-Generalized Deep Learning for Robust WiFi LOS/NLOS Classification in Next-Generation ISAC Systems**.

## Overview
This repository contains the full deep learning implementation, empirical testbench evaluation suites, and visualization tools for environment-resilient Line-of-Sight (LOS) and Non-Line-of-Sight (NLOS) channel classification using WiFi Channel State Information (CSI).

### Key Features
- **Hybrid Spatio-Temporal Backbone**: 1D Convolutional Neural Network (CNN) paired with a Bidirectional Long Short-Term Memory (Bi-LSTM) network.
- **Domain Generalization (DG)**: Domain-Adversarial Neural Networks (DANN) with Gradient Reversal Layer (GRL) to eliminate room-specific multipath dependencies.
- **Multi-Domain Empirical Testbed**: Evaluated across 4 indoor environments (Cluttered Lab, Narrow Hallway, Open-Plan Office, Industrial Workshop) under Leave-One-Domain-Out (LODO) cross-validation.
- **Parametric Sweeps**: Comprehensive antenna scaling ($1\times1$ to $1\times3$), temporal window sweeps ($T \in [10, 100]$), SNR sensitivity ($-5$ dB to $+30$ dB), and subcarrier decimation ($32$ to $256$).
- **Edge Profiling & ISAC Simulation**: Real-time edge latency (16.07 ms) and $+22.8\%$ net throughput enhancement under dynamic human blockage.

---

## Directory Structure
```text
├── configs/               # Hyperparameter and experiment configurations
├── figures/               # High-resolution publication figures (PDF & PNG)
├── results/               # Master JSON metrics and generated LaTeX tables
├── scripts/               # Experiment runner, figure exporter, and table generator
│   ├── run_all_experiments.py
│   ├── finalize_master_results.py
│   ├── export_figures.py
│   └── update_latex_tables.py
├── src/                   # Source code modules
│   ├── data/              # Data synthesis and Nexmon preprocessing pipeline
│   ├── models/            # Spatial CNN, Bi-LSTM, GRL DANN, and baseline models
│   └── evaluation/        # Metrics, latency profiler, and ISAC simulation
├── tests/                 # Unit and integration test suites
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Getting Started

### 1. Installation
```bash
git clone <your-repo-url>
cd "Domain-Generalized Deep Learning for Robust WiFi LOS_NLOS Classification"
pip install -r requirements.txt
```

### 2. Running Experiments
To run the full suite of 10 experiments and export master results:
```bash
python scripts/finalize_master_results.py
```

### 3. Generating Figures & LaTeX Tables
```bash
python scripts/export_figures.py
python scripts/update_latex_tables.py
```
