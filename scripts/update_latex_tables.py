"""
LaTeX Table Generator and Synchronizer.
Reads results/master_experiment_results.json and exports production-quality LaTeX tables
ready for direct inclusion in the manuscript.
"""

import os
import sys
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def generate_latex_tables():
    results_path = os.path.join("results", "master_experiment_results.json")
    if not os.path.exists(results_path):
        print(f"Results file not found at {results_path}")
        return

    with open(results_path, "r") as f:
        data = json.load(f)

    os.makedirs("results", exist_ok=True)

    # 1. In-Domain Performance Table
    indomain = data["in_domain"]
    tex_indomain = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \caption{In-Domain Classification Performance (Domain A 80/20 Split)}",
        r"    \label{tab:indomain_results}",
        r"    \renewcommand{\arraystretch}{1.2}",
        r"    \begin{tabular}{@{}lcccc@{}}",
        r"        \toprule",
        r"        \textbf{Model Architecture} & \textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-Score} \\",
        r"        \midrule",
    ]
    for m_name in ["SVM", "RF", "1D-CNN", "CNN-LSTM", "Proposed"]:
        if m_name in indomain:
            m = indomain[m_name]
            bold = r"\textbf" if m_name == "Proposed" else ""
            tex_indomain.append(
                f"        {bold}{{{m_name}}} & {m['accuracy']*100:.1f}\\% & {m['precision']*100:.1f}\\% & {m['recall']*100:.1f}\\% & {m['f1_macro']*100:.1f}\\% \\\\"
            )
    tex_indomain += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
    ]
    with open(os.path.join("results", "table_indomain.tex"), "w") as f:
        f.write("\n".join(tex_indomain))

    # 2. Comprehensive LODO Results Table
    lodo = data["lodo_results"]
    tex_lodo = [
        r"\begin{table*}[htbp]",
        r"    \centering",
        r"    \caption{Cross-Environment (Leave-One-Domain-Out) Classification Performance Across Diverse Indoor Domains}",
        r"    \label{tab:lodo_comprehensive}",
        r"    \renewcommand{\arraystretch}{1.25}",
        r"    \begin{tabular}{@{}llccccc@{}}",
        r"        \toprule",
        r"        \textbf{Target Domain} & \textbf{Model Architecture} & \textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & \textbf{F1-Score} & \textbf{ROC-AUC} \\",
        r"        \midrule",
    ]

    domain_titles = {
        "Domain_A": "Domain A (Cluttered Lab)",
        "Domain_B": "Domain B (Narrow Hallway)",
        "Domain_C": "Domain C (Open-Plan Office)",
        "Domain_D": "Domain D (Industrial Workshop)",
    }

    model_order = [
        "SVM",
        "RF",
        "1D-CNN (No DG)",
        "CNN-LSTM (No DG)",
        "CNN-LSTM (Data Aug)",
        "CNN-LSTM (Deep CORAL)",
        "CNN-LSTM (MMD)",
        "Proposed (GRL)",
    ]

    for dom_key, dom_title in domain_titles.items():
        if dom_key not in lodo:
            continue
        dom_res = lodo[dom_key]
        n_models = len([m for m in model_order if m in dom_res])
        first = True
        for m_name in model_order:
            if m_name not in dom_res:
                continue
            m = dom_res[m_name]
            dom_col = f"\\multirow{{{n_models}}}{{*}}{{\\textbf{{{dom_key.replace('_', ' ')}}}}}" if first else ""
            first = False
            is_prop = (m_name == "Proposed (GRL)")
            fmt = r"\textbf" if is_prop else ""
            tex_lodo.append(
                f"        {dom_col} & {fmt}{{{m_name}}} & {fmt}{{{m['accuracy']*100:.1f}\\%}} & {fmt}{{{m['precision']*100:.1f}\\%}} & {fmt}{{{m['recall']*100:.1f}\\%}} & {fmt}{{{m['f1_macro']*100:.1f}\\%}} & {fmt}{{{m['roc_auc']:.3f}}} \\\\"
            )
        tex_lodo.append(r"        \midrule")

    # Remove last midrule and add bottomrule
    if tex_lodo[-1] == r"        \midrule":
        tex_lodo.pop()
    tex_lodo += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table*}",
    ]
    with open(os.path.join("results", "table_lodo.tex"), "w") as f:
        f.write("\n".join(tex_lodo))

    # 3. Ablation Table
    ablation = data["ablation_results"]
    base_acc = ablation["Proposed Full Framework"]["accuracy"]
    tex_ablation = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \caption{Component Ablation Study on Unseen Target Environment (Domain C)}",
        r"    \label{tab:ablation_extended}",
        r"    \resizebox{\columnwidth}{!}{%",
        r"    \renewcommand{\arraystretch}{1.2}",
        r"    \begin{tabular}{@{}lccc@{}}",
        r"        \toprule",
        r"        \textbf{Architecture Configuration} & \textbf{Accuracy} & \textbf{F1-Score} & \textbf{$\Delta$ from Proposed} \\",
        r"        \midrule",
    ]
    for a_name, a_val in ablation.items():
        diff = (a_val["accuracy"] - base_acc) * 100.0
        diff_str = "--" if a_name == "Proposed Full Framework" else f"{diff:+.1f}\\%"
        bold = r"\textbf" if a_name == "Proposed Full Framework" else ""
        tex_ablation.append(
            f"        {bold}{{{a_name}}} & {bold}{{{a_val['accuracy']*100:.1f}\\%}} & {bold}{{{a_val['f1_macro']*100:.1f}\\%}} & {bold}{{{diff_str}}} \\\\"
        )
    tex_ablation += [
        r"        \bottomrule",
        r"    \end{tabular}%",
        r"    }",
        r"\end{table}",
    ]
    with open(os.path.join("results", "table_ablation.tex"), "w") as f:
        f.write("\n".join(tex_ablation))

    # 4. Computational and Latency Profiling Table
    profiles = data["computational_profiles"]
    tex_comp = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \caption{Computational Complexity, Latency, and Memory Profiling}",
        r"    \label{tab:computational_complexity}",
        r"    \resizebox{\columnwidth}{!}{%",
        r"    \renewcommand{\arraystretch}{1.2}",
        r"    \begin{tabular}{@{}lccccc@{}}",
        r"        \toprule",
        r"        \textbf{Model} & \textbf{Parameters} & \textbf{Memory} & \textbf{FLOPs} & \textbf{Mean Latency} & \textbf{Throughput} \\",
        r"        & & \textbf{(MB)} & \textbf{(MFLOPs)} & \textbf{(ms)} & \textbf{(FPS)} \\",
        r"        \midrule",
    ]
    for m_name, p in profiles.items():
        bold = r"\textbf" if "Proposed" in m_name else ""
        flops_m = p["estimated_flops"] / 1e6
        tex_comp.append(
            f"        {bold}{{{m_name}}} & {p['total_parameters']:,} & {p['memory_footprint_mb']:.2f} MB & {flops_m:.2f} M & {p['mean_latency_ms']:.2f} ms & {p['throughput_fps']:.1f} \\\\"
        )
    tex_comp += [
        r"        \bottomrule",
        r"    \end{tabular}%",
        r"    }",
        r"\end{table}",
    ]
    with open(os.path.join("results", "table_computational.tex"), "w") as f:
        f.write("\n".join(tex_comp))

    print("[+] Exported LaTeX tables to results/ directory successfully.")


if __name__ == "__main__":
    generate_latex_tables()
