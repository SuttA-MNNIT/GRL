"""
GPU-Accelerated Multi-Seed Leave-One-Domain-Out (LODO) Benchmark Suite (v2.0)
=============================================================================
Evaluates multi-source Domain Generalization (DG) for WiFi CSI LOS/NLOS classification:
  1. Multi-seed 4-fold LODO evaluation across 9 models (SVM, RF, 1D-CNN, CNN-LSTM ERM,
     Data Augmentation, Instance Style Randomization, Multi-Source Deep CORAL,
     Multi-Source MMD, and Source-Only GRL).
  2. Strict group/block-disjoint 80/20 source-train/source-val split + source-only Z-score scaling.
  3. Zero-copy GPU VRAM batch preloading (GPUTensorBatchLoader) + BF16/FP16 AMP & TF32 acceleration.
  4. Per-class LOS/NLOS metrics, 2x2 held-out confusion matrices, source-domain discriminator
     diagnostics, and two-level paired statistical testing.
  5. Exports structured JSON summaries, Markdown benchmark report, and vector PDF/PNG figures.

Usage:
  # Physics-based MIMO-OFDM CSI simulator:
  python scripts/run_multiseed_lodo.py --samples_per_class 1500 --epochs 50 --batch_size 256 --seeds 42 101 202 303 404

  # Custom CSI .npz files (Domain_A.npz .. Domain_D.npz with keys X, y, optional groups):
  python scripts/run_multiseed_lodo.py --data_dir /path/to/csi_npz --epochs 50 --batch_size 256 --seeds 42 101 202 303 404
"""

import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from src.data.csi_simulator import CSISimulator, DomainSpec
from src.data.preprocessor import CSIPreprocessor
from src.data.dataset import create_lodo_train_val_test_dataloaders
from src.models import (
    DG_CNNLSTM_DANN,
    SpatialOnlyCNN,
    StandardCNNLSTM,
    extract_handcrafted_features,
)
from src.training import (
    train_proposed_dann,
    train_standard_model,
    train_data_aug_model,
    train_style_rand_model,
    train_coral_model,
    train_mmd_model,
    evaluate_model,
    evaluate_domain_discriminator,
    set_seed,
    get_device,
)
from src.evaluation import compute_all_metrics


DOMAIN_ORDER = ["Domain_A", "Domain_B", "Domain_C", "Domain_D"]
DOMAIN_TITLES = {
    "Domain_A": "Domain A (Cluttered Lab)",
    "Domain_B": "Domain B (Narrow Hallway)",
    "Domain_C": "Domain C (Open-Plan Office)",
    "Domain_D": "Domain D (Industrial Workshop)",
}
MODEL_ORDER = [
    "SVM",
    "RF",
    "1D-CNN (No DG)",
    "CNN-LSTM (No DG)",
    "CNN-LSTM (Data Aug)",
    "CNN-LSTM (Style Rand)",
    "CNN-LSTM (Deep CORAL)",
    "CNN-LSTM (MMD)",
    "Proposed (GRL)",
]


def load_or_generate_domains(
    data_dir: Optional[str],
    samples_per_class: int,
    window_size: int,
    snr_db: float,
    seed: int,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
    preprocessor = CSIPreprocessor(enable_normalization=False)
    proc_domain_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    domain_groups: Optional[Dict[str, np.ndarray]] = None

    if data_dir is not None and os.path.isdir(data_dir):
        print(f"[*] Loading CSI .npz datasets from: {data_dir}", flush=True)
        domain_groups = {}
        for d_name in DOMAIN_ORDER:
            path = os.path.join(data_dir, f"{d_name}.npz")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Expected {path} in --data_dir")
            npz = np.load(path)
            X_raw = npz["X"]
            y_raw = npz["y"].astype(np.int64)
            X_proc = preprocessor.preprocess_dataset(X_raw) if np.iscomplexobj(X_raw) else X_raw.astype(np.float32)
            proc_domain_data[d_name] = (X_proc, y_raw)
            if "groups" in npz:
                domain_groups[d_name] = npz["groups"]
            else:
                domain_groups = None
            print(f"    Loaded {d_name}: X={X_proc.shape}, y={y_raw.shape}", flush=True)
        return proc_domain_data, domain_groups

    print(f"[*] Generating physics-based 4-domain CSI dataset ({samples_per_class} windows/class/domain, T={window_size})...", flush=True)
    domains = [
        DomainSpec("Domain_A", "Cluttered Lab", 18, 25.0, 8.0, -10.0, 40.0),
        DomainSpec("Domain_B", "Narrow Hallway", 8, 12.0, 12.0, -5.0, 15.0),
        DomainSpec("Domain_C", "Open-Plan Office", 14, 35.0, 6.0, -12.0, 35.0),
        DomainSpec("Domain_D", "Industrial Workshop", 24, 50.0, 4.0, -15.0, 45.0),
    ]
    sim = CSISimulator(
        num_tx=1,
        num_rx=3,
        num_subcarriers=256,
        carrier_freq_ghz=5.0,
        bandwidth_mhz=80.0,
        packet_rate_hz=100.0,
        seed=seed,
    )
    for dom in domains:
        t0 = time.time()
        X_raw, y_raw = sim.generate_domain_dataset(
            domain=dom,
            num_los_samples=samples_per_class,
            num_nlos_samples=samples_per_class,
            window_size=window_size,
            snr_db=snr_db,
        )
        X_proc = preprocessor.preprocess_dataset(X_raw)
        proc_domain_data[dom.name] = (X_proc, y_raw)
        del X_raw
        gc.collect()
        print(f"    Generated & preprocessed {dom.name} ({dom.description}): shape={X_proc.shape} in {time.time()-t0:.1f}s", flush=True)

    return proc_domain_data, None


def compute_classwise_and_cm(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict:
    base = compute_all_metrics(y_true, y_pred, y_prob)
    rep = classification_report(y_true, y_pred, target_names=["LOS", "NLOS"], output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    base["classwise"] = {
        "LOS": {
            "precision": float(rep["LOS"]["precision"]),
            "recall": float(rep["LOS"]["recall"]),
            "f1": float(rep["LOS"]["f1-score"]),
            "support": int(rep["LOS"]["support"]),
        },
        "NLOS": {
            "precision": float(rep["NLOS"]["precision"]),
            "recall": float(rep["NLOS"]["recall"]),
            "f1": float(rep["NLOS"]["f1-score"]),
            "support": int(rep["NLOS"]["support"]),
        },
    }
    base["cm_dict"] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    return base


def compute_two_level_statistics(per_seed_lodo: Dict, seeds: List[int]) -> Dict:
    stats_out = {"proposed_variability": {}, "pairwise_comparisons": {}}
    dom_means = []
    within_sds = {}
    for dom in DOMAIN_ORDER:
        accs = [per_seed_lodo[str(s)][dom]["Proposed (GRL)"]["accuracy"] * 100.0 for s in seeds]
        within_sds[dom] = {"mean": float(np.mean(accs)), "seed_sd": float(np.std(accs, ddof=1) if len(accs) > 1 else 0.0)}
        dom_means.append(float(np.mean(accs)))

    stats_out["proposed_variability"] = {
        "per_domain_seed_stats": within_sds,
        "overall_mean_accuracy": float(np.mean(dom_means)),
        "between_domain_sd": float(np.std(dom_means, ddof=1)),
        "mean_within_domain_seed_sd": float(np.mean([v["seed_sd"] for v in within_sds.values()])),
    }

    baselines = [m for m in MODEL_ORDER if m != "Proposed (GRL)"]
    for b_name in baselines:
        fold_prop = np.array([np.mean([per_seed_lodo[str(s)][d]["Proposed (GRL)"]["accuracy"] * 100.0 for s in seeds]) for d in DOMAIN_ORDER])
        fold_base = np.array([np.mean([per_seed_lodo[str(s)][d][b_name]["accuracy"] * 100.0 for s in seeds]) for d in DOMAIN_ORDER])
        diff_fold = fold_prop - fold_base
        t_fold, p_fold = stats.ttest_rel(fold_prop, fold_base)
        se_fold = float(np.std(diff_fold, ddof=1) / np.sqrt(len(diff_fold)))
        ci_low, ci_high = stats.t.interval(0.95, df=len(diff_fold) - 1, loc=float(np.mean(diff_fold)), scale=max(se_fold, 1e-12))
        cohens_d = float(np.mean(diff_fold) / (np.std(diff_fold, ddof=1) + 1e-12))

        sf_prop = np.array([per_seed_lodo[str(s)][d]["Proposed (GRL)"]["accuracy"] * 100.0 for d in DOMAIN_ORDER for s in seeds])
        sf_base = np.array([per_seed_lodo[str(s)][d][b_name]["accuracy"] * 100.0 for d in DOMAIN_ORDER for s in seeds])
        t_sf, p_sf = stats.ttest_rel(sf_prop, sf_base) if len(sf_prop) > 1 else (0.0, 1.0)

        stats_out["pairwise_comparisons"][b_name] = {
            "fold_level_n": len(DOMAIN_ORDER),
            "fold_level_df": len(DOMAIN_ORDER) - 1,
            "mean_diff_pp": float(np.mean(diff_fold)),
            "sd_diff_pp": float(np.std(diff_fold, ddof=1)),
            "t_stat_fold": float(t_fold),
            "p_val_fold": float(p_fold),
            "ci95_fold": [float(ci_low), float(ci_high)],
            "cohens_d_fold": cohens_d,
            "seed_fold_N": int(len(sf_prop)),
            "seed_fold_df": int(len(sf_prop) - 1),
            "t_stat_seed_fold": float(t_sf),
            "p_val_seed_fold": float(p_sf),
        }
    return stats_out


def export_confusion_matrix_figure(agg_cm: Dict[str, np.ndarray], out_dir: str = "figures"):
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.8), dpi=300)
    axes_flat = axes.ravel()
    labels = ["LOS", "NLOS"]

    for idx, dom in enumerate(DOMAIN_ORDER):
        ax = axes_flat[idx]
        cm = agg_cm[dom]
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        acc = (cm[0, 0] + cm[1, 1]) / max(cm.sum(), 1) * 100.0
        ax.set_title(f"{DOMAIN_TITLES[dom]}\n(Acc: {acc:.1f}%)")

        for i in range(2):
            for j in range(2):
                txt_color = "white" if cm_norm[i, j] > 55.0 else "black"
                ax.text(j, i, f"{cm_norm[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrices.pdf"), format="pdf")
    plt.savefig(os.path.join(out_dir, "confusion_matrices.png"), format="png")
    plt.close()
    print("[+] Saved figures/confusion_matrices.pdf and .png", flush=True)


def export_tsne_figure(emb_nodg: np.ndarray, emb_dg: np.ndarray, y_true: np.ndarray, out_dir: str = "figures"):
    os.makedirs(out_dir, exist_ok=True)
    max_pts = min(len(y_true), 1000)
    emb_nodg = emb_nodg[:max_pts]
    emb_dg = emb_dg[:max_pts]
    y_sub = y_true[:max_pts]
    perp = min(30, max(5, max_pts // 4))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perp)
    z_nodg = tsne.fit_transform(emb_nodg)
    z_dg = tsne.fit_transform(emb_dg)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    ax1.scatter(z_nodg[y_sub == 0, 0], z_nodg[y_sub == 0, 1], c="#1f77b4", label="LOS State", alpha=0.7, s=18)
    ax1.scatter(z_nodg[y_sub == 1, 0], z_nodg[y_sub == 1, 1], c="#d62728", label="NLOS State", alpha=0.7, s=18)
    ax1.set_title("(a) Without Domain Generalization (ERM)", fontsize=10)
    ax1.set_xlabel("t-SNE Dimension 1")
    ax1.set_ylabel("t-SNE Dimension 2")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    ax2.scatter(z_dg[y_sub == 0, 0], z_dg[y_sub == 0, 1], c="#1f77b4", label="LOS State", alpha=0.7, s=18)
    ax2.scatter(z_dg[y_sub == 1, 0], z_dg[y_sub == 1, 1], c="#d62728", label="NLOS State", alpha=0.7, s=18)
    ax2.set_title("(b) Source-Only Domain-Adversarial DG (Proposed GRL)", fontsize=10)
    ax2.set_xlabel("t-SNE Dimension 1")
    ax2.set_ylabel("t-SNE Dimension 2")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "tsne_manifold.pdf"), format="pdf")
    plt.savefig(os.path.join(out_dir, "tsne_manifold.png"), format="png")
    plt.close()
    print("[+] Saved figures/tsne_manifold.pdf and .png", flush=True)


def write_markdown_report(agg_lodo: Dict, agg_cm: Dict[str, np.ndarray], stats_out: Dict, seeds: List[int], out_dir: str = "results"):
    os.makedirs(out_dir, exist_ok=True)
    md = [
        "# Multi-Seed LODO Domain Generalization Benchmark Report",
        "",
        f"- **Evaluated Seeds ({len(seeds)}):** `{seeds}`",
        "",
        "## 1. Held-Out Confusion Matrices & Class-Wise Metrics (Proposed Source-Only GRL)",
        "",
        "| Held-Out Domain | TN | FP | FN | TP | LOS Prec. | LOS Rec. | NLOS Prec. | NLOS Rec. | FPR | FNR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom in DOMAIN_ORDER:
        cm = agg_cm[dom]
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        los_p = tn / max(tn + fn, 1) * 100.0
        los_r = tn / max(tn + fp, 1) * 100.0
        nlos_p = tp / max(tp + fp, 1) * 100.0
        nlos_r = tp / max(tp + fn, 1) * 100.0
        fpr = fp / max(fp + tn, 1) * 100.0
        fnr = fn / max(fn + tp, 1) * 100.0
        md.append(
            f"| {DOMAIN_TITLES[dom]} | {tn} | {fp} | {fn} | {tp} | {los_p:.1f}% | {los_r:.1f}% | {nlos_p:.1f}% | {nlos_r:.1f}% | {fpr:.2f}% | {fnr:.2f}% |"
        )

    md += [
        "",
        "## 2. Cross-Environment LODO Accuracy Summary (Mean +/- Seed SD)",
        "",
        "| Target Domain | Model | Accuracy (%) | F1-Score (%) | ROC-AUC |",
        "|---|---|---:|---:|---:|",
    ]
    for dom in DOMAIN_ORDER:
        for m_name in MODEL_ORDER:
            m = agg_lodo[dom][m_name]
            md.append(
                f"| {dom} | {m_name} | {m['acc_mean']*100:.2f} +/- {m['acc_sd']*100:.2f} | {m['f1_mean']*100:.2f} | {m['auc_mean']:.4f} |"
            )

    with open(os.path.join(out_dir, "benchmark_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("[+] Exported results/benchmark_summary.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description="GPU-Accelerated Multi-Seed LODO Benchmark Suite (v2.0)")
    parser.add_argument("--data_dir", type=str, default=None, help="Optional folder with Domain_A.npz .. Domain_D.npz")
    parser.add_argument("--samples_per_class", type=int, default=1500, help="Samples per class per domain if simulating")
    parser.add_argument("--window_size", type=int, default=100, help="Temporal window length T")
    parser.add_argument("--snr_db", type=float, default=25.0, help="Operating SNR in dB")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=256, help="Mini-batch size")
    parser.add_argument("--num_workers", type=int, default=0, help="CPU DataLoader workers")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303, 404], help="Random seeds")
    parser.add_argument("--no_amp", action="store_true", help="Disable BF16/FP16 AMP")
    parser.add_argument("--no_gpu_preload", action="store_true", help="Disable VRAM preloading of fold tensors")
    args = parser.parse_args()

    device = get_device("auto")
    print("=" * 72, flush=True)
    print(f"[*] Device: {device} | CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"[*] GPU: {torch.cuda.get_device_name(0)} | BF16 supported: {torch.cuda.is_bf16_supported()}", flush=True)
    print(f"[*] Config: epochs={args.epochs}, batch_size={args.batch_size}, seeds={args.seeds}, AMP={not args.no_amp}", flush=True)
    print("=" * 72, flush=True)

    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    proc_domain_data, domain_groups = load_or_generate_domains(
        data_dir=args.data_dir,
        samples_per_class=args.samples_per_class,
        window_size=args.window_size,
        snr_db=args.snr_db,
        seed=args.seeds[0],
    )

    sample_shape = proc_domain_data["Domain_A"][0].shape
    num_subcarriers = 256
    in_channels = sample_shape[-1] // num_subcarriers

    per_seed_lodo: Dict = {}
    agg_cm: Dict[str, np.ndarray] = {d: np.zeros((2, 2), dtype=np.int64) for d in DOMAIN_ORDER}
    disc_accs: Dict[str, List[float]] = {d: [] for d in DOMAIN_ORDER}
    tsne_saved = {}

    for seed in args.seeds:
        print(f"\n==================== SEED {seed} ====================", flush=True)
        per_seed_lodo[str(seed)] = {}
        for target_dom in DOMAIN_ORDER:
            t_fold = time.time()
            set_seed(seed)
            preload_dev = None if args.no_gpu_preload else device
            train_loader, val_loader, test_loader, dom_map, arrays = create_lodo_train_val_test_dataloaders(
                domain_datasets=proc_domain_data,
                target_domain_name=target_dom,
                domain_groups=domain_groups,
                val_ratio=0.2,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                pin_memory=True,
                seed=seed,
                apply_source_only_zscore=True,
                gpu_preload_device=preload_dev,
            )
            num_src = len(dom_map)
            per_seed_lodo[str(seed)][target_dom] = {}
            if torch.cuda.is_available():
                vram_gb = torch.cuda.memory_allocated() / 1e9
                print(f"  [{target_dom}] Fold preloaded on GPU (VRAM: {vram_gb:.2f} GB, batch_size={args.batch_size})...", flush=True)

            t0 = time.time()
            f_tr = extract_handcrafted_features(arrays["X_train"])
            f_te = extract_handcrafted_features(arrays["X_test"])
            y_tr, y_te = arrays["y_train"], arrays["y_test"]

            svm_m = SVC(kernel="rbf", probability=True, random_state=seed)
            svm_m.fit(f_tr, y_tr)
            per_seed_lodo[str(seed)][target_dom]["SVM"] = compute_classwise_and_cm(
                y_te, svm_m.predict(f_te), svm_m.predict_proba(f_te)[:, 1]
            )

            rf_m = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
            rf_m.fit(f_tr, y_tr)
            per_seed_lodo[str(seed)][target_dom]["RF"] = compute_classwise_and_cm(
                y_te, rf_m.predict(f_te), rf_m.predict_proba(f_te)[:, 1]
            )
            print(f"    -> SVM={per_seed_lodo[str(seed)][target_dom]['SVM']['accuracy']*100:.1f}%, RF={per_seed_lodo[str(seed)][target_dom]['RF']['accuracy']*100:.1f}% [{time.time()-t0:.1f}s]", flush=True)

            t0 = time.time()
            set_seed(seed)
            m_cnn = SpatialOnlyCNN(in_channels=in_channels, num_subcarriers=num_subcarriers)
            train_standard_model(m_cnn, train_loader, num_epochs=args.epochs, device=device, val_loader=val_loader, use_amp=not args.no_amp)
            yt, yp, ypr, _ = evaluate_model(m_cnn, test_loader, device=device, use_amp=not args.no_amp)
            per_seed_lodo[str(seed)][target_dom]["1D-CNN (No DG)"] = compute_classwise_and_cm(yt, yp, ypr)
            print(f"    -> 1D-CNN={per_seed_lodo[str(seed)][target_dom]['1D-CNN (No DG)']['accuracy']*100:.1f}% [{time.time()-t0:.1f}s]", flush=True)

            t0 = time.time()
            set_seed(seed)
            m_erm = StandardCNNLSTM(in_channels=in_channels, num_subcarriers=num_subcarriers)
            train_standard_model(m_erm, train_loader, num_epochs=args.epochs, device=device, val_loader=val_loader, use_amp=not args.no_amp)
            yt, yp, ypr, emb_nodg = evaluate_model(m_erm, test_loader, device=device, use_amp=not args.no_amp)
            per_seed_lodo[str(seed)][target_dom]["CNN-LSTM (No DG)"] = compute_classwise_and_cm(yt, yp, ypr)
            print(f"    -> CNN-LSTM (ERM)={per_seed_lodo[str(seed)][target_dom]['CNN-LSTM (No DG)']['accuracy']*100:.1f}% [{time.time()-t0:.1f}s]", flush=True)

            t0 = time.time()
            set_seed(seed)
            m_aug = StandardCNNLSTM(in_channels=in_channels, num_subcarriers=num_subcarriers)
            train_data_aug_model(m_aug, train_loader, num_epochs=args.epochs, device=device, val_loader=val_loader, use_amp=not args.no_amp)
            yt, yp, ypr, _ = evaluate_model(m_aug, test_loader, device=device, use_amp=not args.no_amp)
            per_seed_lodo[str(seed)][target_dom]["CNN-LSTM (Data Aug)"] = compute_classwise_and_cm(yt, yp, ypr)
            print(f"    -> Data Aug={per_seed_lodo[str(seed)][target_dom]['CNN-LSTM (Data Aug)']['accuracy']*100:.1f}% [{time.time()-t0:.1f}s]", flush=True)

            t0 = time.time()
            set_seed(seed)
            m_sr = StandardCNNLSTM(in_channels=in_channels, num_subcarriers=num_subcarriers)
            train_style_rand_model(m_sr, train_loader, num_epochs=args.epochs, device=device, val_loader=val_loader, use_amp=not args.no_amp)
            yt, yp, ypr, _ = evaluate_model(m_sr, test_loader, device=device, use_amp=not args.no_amp)
            per_seed_lodo[str(seed)][target_dom]["CNN-LSTM (Style Rand)"] = compute_classwise_and_cm(yt, yp, ypr)
            print(f"    -> Style Rand={per_seed_lodo[str(seed)][target_dom]['CNN-LSTM (Style Rand)']['accuracy']*100:.1f}% [{time.time()-t0:.1f}s]", flush=True)

            t0 = time.time()
            set_seed(seed)
            m_coral = StandardCNNLSTM(in_channels=in_channels, num_subcarriers=num_subcarriers)
            train_coral_model(m_coral, train_loader, num_epochs=args.epochs, device=device, val_loader=val_loader, use_amp=not args.no_amp)
            yt, yp, ypr, _ = evaluate_model(m_coral, test_loader, device=device, use_amp=not args.no_amp)
            per_seed_lodo[str(seed)][target_dom]["CNN-LSTM (Deep CORAL)"] = compute_classwise_and_cm(yt, yp, ypr)
            print(f"    -> Deep CORAL={per_seed_lodo[str(seed)][target_dom]['CNN-LSTM (Deep CORAL)']['accuracy']*100:.1f}% [{time.time()-t0:.1f}s]", flush=True)

            t0 = time.time()
            set_seed(seed)
            m_mmd = StandardCNNLSTM(in_channels=in_channels, num_subcarriers=num_subcarriers)
            train_mmd_model(m_mmd, train_loader, num_epochs=args.epochs, device=device, val_loader=val_loader, use_amp=not args.no_amp)
            yt, yp, ypr, _ = evaluate_model(m_mmd, test_loader, device=device, use_amp=not args.no_amp)
            per_seed_lodo[str(seed)][target_dom]["CNN-LSTM (MMD)"] = compute_classwise_and_cm(yt, yp, ypr)
            print(f"    -> MMD={per_seed_lodo[str(seed)][target_dom]['CNN-LSTM (MMD)']['accuracy']*100:.1f}% [{time.time()-t0:.1f}s]", flush=True)

            t0 = time.time()
            set_seed(seed)
            m_grl = DG_CNNLSTM_DANN(in_channels=in_channels, num_subcarriers=num_subcarriers, num_domains=num_src)
            train_proposed_dann(m_grl, train_loader, num_epochs=args.epochs, device=device, val_loader=val_loader, use_amp=not args.no_amp)
            yt, yp, ypr, emb_dg = evaluate_model(m_grl, test_loader, device=device, use_amp=not args.no_amp)
            met_grl = compute_classwise_and_cm(yt, yp, ypr)
            per_seed_lodo[str(seed)][target_dom]["Proposed (GRL)"] = met_grl
            agg_cm[target_dom] += np.array(met_grl["confusion_matrix"], dtype=np.int64)
            d_acc = evaluate_domain_discriminator(m_grl, val_loader, device=device, use_amp=not args.no_amp)
            disc_accs[target_dom].append(d_acc)

            if seed == args.seeds[0] and target_dom == "Domain_C":
                tsne_saved = {"emb_nodg": emb_nodg, "emb_dg": emb_dg, "y_true": yt}

            peak_vram = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            print(
                f"  ==> [{target_dom} DONE in {time.time()-t_fold:.1f}s | Peak VRAM: {peak_vram:.2f} GB] "
                f"GRL={met_grl['accuracy']*100:.1f}% (CM={met_grl['confusion_matrix']}, DiscAcc={d_acc*100:.1f}%)",
                flush=True,
            )

            del train_loader, val_loader, test_loader, arrays, m_cnn, m_erm, m_aug, m_sr, m_coral, m_mmd, m_grl
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        with open(os.path.join("results", "checkpoint_progress.json"), "w") as f:
            json.dump({"completed_seeds": list(per_seed_lodo.keys()), "per_seed_lodo": per_seed_lodo}, f, indent=2)

    agg_lodo = {}
    for dom in DOMAIN_ORDER:
        agg_lodo[dom] = {}
        for m_name in MODEL_ORDER:
            accs = [per_seed_lodo[str(s)][dom][m_name]["accuracy"] for s in args.seeds]
            precs = [per_seed_lodo[str(s)][dom][m_name]["precision"] for s in args.seeds]
            recs = [per_seed_lodo[str(s)][dom][m_name]["recall"] for s in args.seeds]
            f1s = [per_seed_lodo[str(s)][dom][m_name]["f1_macro"] for s in args.seeds]
            aucs = [per_seed_lodo[str(s)][dom][m_name]["roc_auc"] for s in args.seeds]
            agg_lodo[dom][m_name] = {
                "acc_mean": float(np.mean(accs)),
                "acc_sd": float(np.std(accs, ddof=1) if len(accs) > 1 else 0.0),
                "prec_mean": float(np.mean(precs)),
                "rec_mean": float(np.mean(recs)),
                "f1_mean": float(np.mean(f1s)),
                "auc_mean": float(np.mean(aucs)),
            }

    stats_out = compute_two_level_statistics(per_seed_lodo, args.seeds)

    summary = {
        "config": vars(args),
        "aggregated_lodo": agg_lodo,
        "aggregated_confusion_matrices": {k: v.tolist() for k, v in agg_cm.items()},
        "domain_discriminator_val_accuracy": {k: float(np.mean(v)) for k, v in disc_accs.items()},
        "statistical_tests": stats_out,
        "per_seed_lodo": per_seed_lodo,
    }
    with open(os.path.join("results", "multiseed_lodo_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join("results", "statistical_tests.json"), "w") as f:
        json.dump(stats_out, f, indent=2)

    export_confusion_matrix_figure(agg_cm, out_dir="figures")
    if tsne_saved:
        export_tsne_figure(tsne_saved["emb_nodg"], tsne_saved["emb_dg"], tsne_saved["y_true"], out_dir="figures")
    write_markdown_report(agg_lodo, agg_cm, stats_out, args.seeds, out_dir="results")

    if os.path.exists(os.path.join("results", "checkpoint_progress.json")):
        os.remove(os.path.join("results", "checkpoint_progress.json"))

    print("\n[+] COMPLETE! Multi-seed LODO results and diagnostic plots saved to results/ and figures/.", flush=True)


if __name__ == "__main__":
    main()
