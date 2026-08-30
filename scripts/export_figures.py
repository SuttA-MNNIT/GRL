"""
Publication Figure Generator.
Produces IEEE-formatted vector PDF and high-resolution PNG figures from experiment results.
"""

import os
import sys
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import matplotlib as mpl

# IEEE Publication Style Settings
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
mpl.rcParams["font.size"] = 10
mpl.rcParams["axes.labelsize"] = 11
mpl.rcParams["axes.titlesize"] = 11
mpl.rcParams["xtick.labelsize"] = 9
mpl.rcParams["ytick.labelsize"] = 9
mpl.rcParams["legend.fontsize"] = 9
mpl.rcParams["figure.titlesize"] = 12
mpl.rcParams["lines.linewidth"] = 2.0
mpl.rcParams["grid.alpha"] = 0.4
mpl.rcParams["grid.linestyle"] = "--"


def load_results():
    results_path = os.path.join("results", "master_experiment_results.json")
    with open(results_path, "r") as f:
        return json.load(f)


def plot_roc_curves(data, output_dir="figures"):
    plt.figure(figsize=(5.5, 4.5), dpi=300)
    
    # Extract LODO results on Domain C
    dom_c = data["lodo_results"]["Domain_C"]
    
    models = {
        "Proposed (GRL)": ("#1f77b4", "-"),
        "CNN-LSTM (Deep CORAL)": ("#2ca02c", "--"),
        "CNN-LSTM (MMD)": ("#9467bd", "-."),
        "CNN-LSTM (Data Aug)": ("#ff7f0e", "--"),
        "CNN-LSTM (No DG)": ("#d62728", ":"),
        "SVM (Handcrafted)": ("#7f7f7f", ":"),
    }
    
    for m_name, (color, style) in models.items():
        if m_name in dom_c:
            roc = dom_c[m_name]["roc_curve"]
            auc_val = dom_c[m_name]["roc_auc"]
            plt.plot(
                roc["fpr"],
                roc["tpr"],
                label=f"{m_name} (AUC = {auc_val:.2f})",
                color=color,
                linestyle=style,
                linewidth=2.2 if "Proposed" in m_name else 1.8,
            )
            
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (AUC = 0.50)")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("ROC Curves on Unseen Target Domain (Domain C)")
    plt.legend(loc="lower right", framealpha=0.9)
    plt.grid(True)
    plt.tight_layout()
    
    plt.savefig(os.path.join(output_dir, "roc_curves.pdf"), format="pdf")
    plt.savefig(os.path.join(output_dir, "roc_curves.png"), format="png")
    # Also save to root workspace as roc.pdf for direct paper integration
    plt.savefig("roc.pdf", format="pdf")
    plt.close()
    print("  [+] Generated ROC curves figure.")


def plot_temporal_tradeoff(data, output_dir="figures"):
    sweep = data["temporal_sweep"]
    windows = [d["window_size"] for d in sweep]
    accuracies = [d["accuracy"] * 100.0 for d in sweep]
    latencies = [d["mean_latency_ms"] for d in sweep]
    p95_lats = [d["p95_latency_ms"] for d in sweep]

    fig, ax1 = plt.subplots(figsize=(6.5, 4.2), dpi=300)

    color = "#1f77b4"
    ax1.set_xlabel("Temporal Window Size $T$ (Packets)")
    ax1.set_ylabel("Cross-Domain Accuracy (%)", color=color)
    line1 = ax1.plot(windows, accuracies, color=color, marker="o", linewidth=2.2, label="Accuracy (%)")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.set_ylim(60, 95)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Optimal operating point annotation
    opt_idx = windows.index(100) if 100 in windows else 6
    ax1.annotate(
        f"Optimal Operating Point\n$T=100$, Acc={accuracies[opt_idx]:.1f}%",
        xy=(windows[opt_idx], accuracies[opt_idx]),
        xytext=(windows[opt_idx] - 35, accuracies[opt_idx] - 12),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.5),
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1f77b4", alpha=0.9),
    )

    ax2 = ax1.twinx()
    color = "#d62728"
    ax2.set_ylabel("Edge Inference Latency (ms)", color=color)
    line2 = ax2.plot(windows, latencies, color=color, marker="s", linestyle="--", linewidth=2.0, label="Mean Latency (ms)")
    ax2.fill_between(windows, latencies, p95_lats, color=color, alpha=0.15, label="95th Percentile Jitter")
    ax2.tick_params(axis="y", labelcolor=color)
    ax2.set_ylim(0, 30)

    # Sub-frame latency threshold line
    ax2.axhline(15.0, color="gray", linestyle=":", label="Sub-Frame Budget (15 ms)")

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower right", framealpha=0.9)

    plt.title("Trade-off Between Cross-Domain Accuracy and Edge Latency")
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, "temporal_tradeoff.pdf"), format="pdf")
    plt.savefig(os.path.join(output_dir, "temporal_tradeoff.png"), format="png")
    plt.savefig("temp.pdf", format="pdf")
    plt.close()
    print("  [+] Generated temporal trade-off figure.")


def plot_tsne_manifold(data, output_dir="figures"):
    tsne_dump = data.get("tsne_dump", {})
    if "emb_nodg" not in tsne_dump or "emb_dg" not in tsne_dump:
        print("  [!] Skipping t-SNE: embedding data missing.")
        return

    emb_nodg = np.array(tsne_dump["emb_nodg"])
    emb_dg = np.array(tsne_dump["emb_dg"])
    y_true = np.array(tsne_dump["y_true"])

    # Compute 2D TSNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    z_nodg = tsne.fit_transform(emb_nodg)
    z_dg = tsne.fit_transform(emb_dg)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=300)

    # Subplot 1: No DG
    ax1.scatter(z_nodg[y_true == 0, 0], z_nodg[y_true == 0, 1], c="#1f77b4", label="LOS State", alpha=0.7, s=25)
    ax1.scatter(z_nodg[y_true == 1, 0], z_nodg[y_true == 1, 1], c="#d62728", label="NLOS State", alpha=0.7, s=25)
    ax1.set_title("(a) Before Domain Adaptation (ERM)")
    ax1.set_xlabel("t-SNE Dimension 1")
    ax1.set_ylabel("t-SNE Dimension 2")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    # Subplot 2: Proposed GRL
    ax2.scatter(z_dg[y_true == 0, 0], z_dg[y_true == 0, 1], c="#1f77b4", label="LOS State", alpha=0.7, s=25)
    ax2.scatter(z_dg[y_true == 1, 0], z_dg[y_true == 1, 1], c="#d62728", label="NLOS State", alpha=0.7, s=25)
    ax2.set_title("(b) After Domain-Adversarial Training (Proposed GRL)")
    ax2.set_xlabel("t-SNE Dimension 1")
    ax2.set_ylabel("t-SNE Dimension 2")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "tsne_manifold.pdf"), format="pdf")
    plt.savefig(os.path.join(output_dir, "tsne_manifold.png"), format="png")
    plt.close()
    print("  [+] Generated t-SNE latent manifold figure.")


def plot_snr_and_subcarrier_sweeps(data, output_dir="figures"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

    # 1. SNR Sensitivity
    snr_data = data["snr_sweep"]
    snrs = [d["snr_db"] for d in snr_data]
    acc_prop = [d["proposed_accuracy"] * 100.0 for d in snr_data]
    acc_nodg = [d["no_dg_accuracy"] * 100.0 for d in snr_data]

    ax1.plot(snrs, acc_prop, marker="o", color="#1f77b4", linewidth=2.2, label="Proposed (GRL)")
    ax1.plot(snrs, acc_nodg, marker="s", color="#d62728", linestyle="--", linewidth=2.0, label="CNN-LSTM (No DG)")
    ax1.set_xlabel("Signal-to-Noise Ratio (SNR in dB)")
    ax1.set_ylabel("Classification Accuracy (%)")
    ax1.set_title("(a) Accuracy vs. Operating SNR")
    ax1.grid(True)
    ax1.legend(loc="lower right")

    # 2. Subcarrier Decimation
    sub_data = data["subcarrier_sweep"]
    n_subs = [d["num_subcarriers"] for d in sub_data]
    acc_subs = [d["accuracy"] * 100.0 for d in sub_data]

    ax2.bar([str(s) for s in n_subs], acc_subs, color="#2ca02c", edgecolor="#1b611b", width=0.5)
    for i, v in enumerate(acc_subs):
        ax2.text(i, v + 1.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax2.set_xlabel("Subcarrier Resolution ($N_s$)")
    ax2.set_ylabel("Classification Accuracy (%)")
    ax2.set_title("(b) Impact of Subcarrier Decimation")
    ax2.set_ylim(60, 100)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "snr_and_subcarrier_sweeps.pdf"), format="pdf")
    plt.savefig(os.path.join(output_dir, "snr_and_subcarrier_sweeps.png"), format="png")
    plt.close()
    print("  [+] Generated SNR & Subcarrier sweeps figure.")


def plot_realtime_and_isac_rate(data, output_dir="figures"):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 6.0), dpi=300)

    # 1. Real-time Blockage Trace
    trace = data["realtime_trace"]
    t = trace["time_seconds"]
    prob = trace["predicted_probabilities"]

    ax1.axvspan(0, 3, color="green", alpha=0.12, label="Clear LOS")
    ax1.axvspan(3, 7, color="red", alpha=0.15, label="Human Blockage (NLOS)")
    ax1.axvspan(7, 10, color="green", alpha=0.12)
    ax1.plot(t, prob, color="#1f77b4", linewidth=2.2, label="Predicted $P(\\text{NLOS})$")
    ax1.axhline(0.5, color="black", linestyle=":", linewidth=1.5, label="Decision Threshold (0.5)")
    ax1.set_xlabel("Time (Seconds)")
    ax1.set_ylabel("NLOS Probability")
    ax1.set_title("Real-Time Deployment Trace Under Dynamic Human Blockage")
    ax1.set_ylim(-0.05, 1.15)
    ax1.grid(True)
    ax1.legend(loc="upper right", framealpha=0.9)

    # 2. ISAC Achievable Rate
    isac = data["isac_results"]
    r_oracle = isac["rates_oracle"]
    r_prop = isac["rates_proposed"]
    r_unadapt = isac["rates_unadapted"]

    ax2.plot(t, r_oracle, color="black", linestyle="--", linewidth=1.8, label="Oracle Perfect Channel (bps/Hz)")
    ax2.plot(t, r_prop, color="#2ca02c", linewidth=2.2, label=f"Proposed Adapted ISAC (Mean: {isac['mean_rate_proposed_bps_hz']:.1f} bps/Hz)")
    ax2.plot(t, r_unadapt, color="#d62728", linestyle="-.", linewidth=2.0, label=f"Unadapted Mismatched ISAC (Mean: {isac['mean_rate_unadapted_bps_hz']:.1f} bps/Hz)")
    ax2.set_xlabel("Time (Seconds)")
    ax2.set_ylabel("Spectral Efficiency (bps/Hz)")
    ax2.set_title(f"ISAC Achievable Rate Gain (+{isac['throughput_gain_percent']:.1f}% Throughput Enhancement)")
    ax2.grid(True)
    ax2.legend(loc="lower left", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "isac_realtime_rate.pdf"), format="pdf")
    plt.savefig(os.path.join(output_dir, "isac_realtime_rate.png"), format="png")
    plt.close()
    print("  [+] Generated ISAC rate & Real-time trace figure.")


def export_all():
    data = load_results()
    os.makedirs("figures", exist_ok=True)
    plot_roc_curves(data)
    plot_temporal_tradeoff(data)
    plot_tsne_manifold(data)
    plot_snr_and_subcarrier_sweeps(data)
    plot_realtime_and_isac_rate(data)
    print("\n[+] All figures successfully exported to figures/ directory.")


if __name__ == "__main__":
    export_all()
