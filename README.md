# GRL — Domain-Generalized Deep Learning for WiFi CSI LOS/NLOS Classification (v2.0)

PyTorch framework and GPU-accelerated evaluation suite for environment-resilient **Line-of-Sight (LOS)** and **Non-Line-of-Sight (NLOS)** wireless channel classification using MIMO-OFDM WiFi Channel State Information (CSI).

---

## What's New in Version 2.0
- **Zero-Copy GPU VRAM Batch Preloading (`GPUTensorBatchLoader`)**: Eliminates per-epoch CPU-to-GPU PCIe transfer overhead by keeping fold tensors resident in GPU VRAM (`bfloat16` on Ampere/Ada/Hopper GPUs), paired with TF32 TensorCore math and cuDNN autotuning.
- **Strict Zero-Target-Leakage Pipeline**: Stateless per-window Hampel outlier filtering and centered linear phase sanitization separated from source-only Z-score standardization (`fit_source_scaler` / `transform_source_scaler`) and group/block-disjoint 80/20 source train/validation checkpoint selection.
- **Expanded Multi-Source Domain Generalization Baselines**: Pairwise multi-source Deep CORAL, pairwise multi-source MMD, and RF Instance Style Randomization alongside Source-Only Gradient Reversal (GRL).
- **Multi-Seed LODO Benchmark Suite (`scripts/run_multiseed_lodo.py`)**: Evaluates 9 models across 4 indoor channel domains and multiple random seeds, generating per-class LOS/NLOS metrics, 2x2 held-out confusion matrices, source-domain discriminator diagnostics, two-level paired statistical significance tests, and Markdown/JSON summaries.
- **Colab GPU Notebook**: Turnkey notebook at `notebooks/Colab_GPU_Benchmark.ipynb` for A100 / L4 / T4 GPU execution.

---

## Key Capabilities
- **Spatio-Temporal Backbone**: Multi-channel 1D Convolutional Neural Network (CNN) paired with a stacked Long Short-Term Memory (LSTM) temporal encoder.
- **Source-Only Domain Generalization (DG)**: Multi-class source-domain discriminator coupled via a progressive Gradient Reversal Layer (GRL) to suppress environment-specific multipath signatures without target-domain data.
- **Multi-Domain LODO Evaluation**: 4 distinct indoor channel regimes (Cluttered Lab, Narrow Hallway, Open-Plan Office, Industrial Workshop) plus drop-in `.npz` loader support for external hardware CSI datasets.
- **Parametric Robustness & Edge Profiling**: Antenna diversity scaling (`1x1` to `1x3`), temporal window sweeps (`T in [10, 100]`), SNR sweeps (`-5` dB to `+30` dB), subcarrier decimation (`32` to `256`), CPU latency/FLOPs profiling, and link-adaptation achievable-rate simulation.

---

## Directory Structure
```text
├── configs/               # YAML hyperparameter and channel configurations
├── figures/               # Diagnostic plots and confusion matrix visualizations (PDF & PNG)
├── notebooks/             # Turnkey Google Colab GPU benchmark notebook
│   └── Colab_GPU_Benchmark.ipynb
├── results/               # JSON benchmark metrics and statistical analysis outputs
├── scripts/               # Experiment runners and visualization tools
│   ├── run_multiseed_lodo.py
│   ├── run_all_experiments.py
│   ├── finalize_master_results.py
│   └── export_figures.py
├── src/                   # Core Python package (v2.0.0)
│   ├── data/              # MIMO-OFDM CSI simulator, leakage-free preprocessor, GPU loaders
│   ├── models/            # Spatial CNN, Temporal LSTM, GRL, losses, and baseline models
│   ├── training/          # AMP/TF32 GPU trainers for GRL, ERM, Aug, StyleRand, CORAL, MMD
│   └── evaluation/        # Classification metrics, latency profiler, link-rate simulator
├── tests/                 # Unit and integration tests
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Installation
```bash
git clone https://github.com/SuttA-MNNIT/GRL.git
cd GRL
pip install -r requirements.txt
```

### 2. Run GPU-Accelerated Multi-Seed LODO Benchmark (v2.0)
```bash
# Simulated 4-domain Saleh-Valenzuela MIMO-OFDM CSI benchmark:
python scripts/run_multiseed_lodo.py \
    --samples_per_class 1500 \
    --epochs 50 \
    --batch_size 256 \
    --seeds 42 101 202 303 404

# Custom CSI .npz dataset folder (Domain_A.npz .. Domain_D.npz with keys X, y, optional groups):
python scripts/run_multiseed_lodo.py \
    --data_dir /path/to/csi_npz \
    --epochs 50 \
    --batch_size 256 \
    --seeds 42 101 202 303 404
```

### 3. Run Parametric Sweeps & Export Diagnostic Plots
```bash
python scripts/finalize_master_results.py
python scripts/export_figures.py
```
