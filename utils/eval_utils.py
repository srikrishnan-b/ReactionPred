import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
sys.path.append("../src/")
from metrics import *


def monofunctional_rxn_accuracy(true_col, pred_col, metric="levenshtein", threshold=1):
    correct = 0
    count = 0
    no_error = 0
    sims = []
    for true, pred in zip(true_col, pred_col):
        if len(true) == 1:
            count += 1
            if metric == "tanimoto":
                sim = reaction_similarity(list(true)[0], pred)
                if sim is not False:
                    sims.append(sim)
                    no_error += 1
                    if sim >= threshold:
                        correct += 1
                else:
                    print("No valid similarity found for ", pred, list(true)[0])
            elif metric == "levenshtein":
                true = list(true)[0]
                if true is not None:
                    no_error += 1
                    sim = levenshtein_sim(pred, true)
                    sims.append(sim)
                    if sim >= threshold:
                        correct += 1
            elif metric == "rxnfp":
                sim = rxnpfp_similarity(list(true)[0], pred)
                if sim is not False:
                    sims.append(sim)
                    no_error += 1
                    if sim >= threshold:
                        correct += 1
                else:
                    print("No valid similarity found for ", pred, list(true)[0])
    accuracy = correct / no_error if no_error > 0 else 0

    return {
        "Accuracy": accuracy,
        "average similarity": np.mean(sims),
        "Count": count,
        "No eror": no_error,
    }


def multifunctional_rxn_accuracy(
    true_col, pred_col, metric="levenshtein", threshold=1, atleast_one=True
):
    "Only considers single predictions per sequence"

    correct = 0
    count = 0
    no_error = 0
    max_sims = []
    for true, pred in zip(true_col, pred_col):
        # if isinstance(pred, list):
        #    pass
        if metric == "tanimoto":
            if len(true) >= 1:
                count += 1
                sims = [reaction_similarity(t, pred) for t in true]
                sims = [s for s in sims if s is not False]
                if sims != []:
                    no_error += 1
                    max_sims.append(max(sims))
                    if any(s >= threshold for s in sims):
                        correct += 1
                else:
                    print("No valid similarity found for ", pred, list(true))
        elif metric == "levenshtein":
            if len(true) >= 1:
                count += 1
                sims = []
                for t in true:
                    if t is not None:
                        sims.append(levenshtein_sim(pred, t))
                if sims != []:
                    no_error += 1
                    max_sims.append(max(sims))
                    if any(s >= threshold for s in sims):
                        correct += 1

        elif metric == "rxnfp":
            if len(true) >= 1:
                count += 1
                sims = [rxnpfp_similarity(t, pred) for t in true]
                sims = [s for s in sims if s is not False]
                if sims != []:
                    no_error += 1
                    max_sims.append(max(sims))
                    if any(s >= threshold for s in sims):
                        correct += 1
                else:
                    print("No valid similarity found for ", pred, list(true))

    accuracy = correct / no_error if no_error > 0 else 0

    return {
        "Accuracy": accuracy,
        "average max similariy": np.mean(max_sims),
        "Count": count,
        "No error": no_error,
    }


def get_rxnsim4dataset(
    preds, function="mono", thresholds=[1, 0.9, 0.8, 0.7, 0.6, 0.5], atleast_one=True
):
    preds = preds.copy()
    true = preds["Sorted truesmiles"].tolist()
    pred = preds["Sorted predsmiles"].tolist()
    laccs = []
    taccs = []
    raccs = []
    metric_func = (
        monofunctional_rxn_accuracy
        if function == "mono"
        else multifunctional_rxn_accuracy
    )
    for threshold in thresholds:
        laccuracy, lavg, lcount, l_noerror = metric_func(
            true, pred, metric="levenshtein", threshold=threshold
        ).values()
        taccuracy, tavg, tcount, t_noerror = metric_func(
            true, pred, metric="tanimoto", threshold=threshold
        ).values()
        raccuracy, ravg, rcount, r_noerror = metric_func(
            true, pred, metric="rxnfp", threshold=threshold
        ).values()

        laccs.append(laccuracy)
        taccs.append(taccuracy)
        raccs.append(raccuracy)

    return (
        (laccs, lavg, lcount, l_noerror),
        (taccs, tavg, tcount, t_noerror),
        (raccs, ravg, rcount, r_noerror),
    )


def plot_rxnmetrics4data(preds, output_path, dataset, function="mono"):

    (
        (laccs, lavg, lcount, l_noerror),
        (taccs, tavg, tcount, t_noerror),
        (raccs, ravg, rcount, r_noerror),
    ) = get_rxnsim4dataset(preds, function=function)
    thresholds = [1, 0.9, 0.8, 0.7, 0.6, 0.5]

    x = np.arange(len(thresholds))
    width = 0.25

    # Use Seaborn Set2 palette for consistency
    colors = sns.color_palette("Set2", n_colors=3)

    plt.figure(figsize=(10, 6))

    # Bar plots for accuracy
    bars1 = plt.bar(
        x - width,
        laccs,
        width,
        label=f"Levenshtein Accuracy",
        color=colors[0],
        edgecolor="k",
    )
    bars2 = plt.bar(
        x, taccs, width, label=f"Tanimoto Accuracy", color=colors[1], edgecolor="k"
    )

    bars3 = plt.bar(
        x + width, raccs, width, label=f"Rxnfp Accuracy", color=colors[2], edgecolor="k"
    )

    # Add value labels above bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.01,
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    textstr = (
        f"Test size - {lcount} ({l_noerror},{t_noerror}, {r_noerror})\n"
        f"Average Levenshtein: {lavg:.2f} \n"
        f"Average Tanimoto: {tavg:.2f} \n"
        f"Average Rxnfp: {ravg:.2f}"
    )

    plt.text(
        0.02,
        0.95,
        textstr,
        transform=plt.gca().transAxes,
        fontsize=10,
        ha="left",
        va="top",
    )

    # Formatting
    plt.xticks(x, thresholds)
    plt.xlabel("Similarity Threshold", fontsize=12, fontweight="bold")
    plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
    plt.ylim(0, 1.1)
    plt.legend(
        title="Metric",
        fontsize=6,
        title_fontsize=8,
        loc="upper right",
        bbox_to_anchor=(1, 1),
    )

    plt.tight_layout()
    if function == "mono":
        save_dir = os.path.join(output_path, f"{dataset}_monoRxn.png")
    else:
        save_dir = os.path.join(output_path, f"{dataset}_multiRxn.png")

    plt.savefig(save_dir, dpi=300, bbox_inches="tight")
    plt.show()
    return textstr, (laccs, taccs, raccs)


def combine_beam_preds(df, group_by="Entry", train=False, evals=False):
    combined_rows = []
    grouped = df.groupby(group_by)
    for seq_id, group in grouped:
        if evals:
            combined_row = {
                "Entry": seq_id,
                "Predicted smiles": group["Sorted predsmiles"].tolist(),
                "Sorted predsmiles": group["Sorted predsmiles"].tolist(),
                "Beam rank": group["Beam rank"].tolist(),
                "Score": group["Score"].tolist(),
                "Sorted truesmiles": group["Sorted truesmiles"].tolist()[0],
                "True EC": group["True EC"].tolist()[0],
                "True Rhea": group["True Rhea"].tolist()[0],
                "EC 3digit pred": group["EC 3digit pred"].tolist(),
            }
        elif train:
            combined_row = {
                "Entry": seq_id,
                "Sequence": list(set(group["Sequence"].tolist()))[0],
                "Rhea ID": group["Rhea ID"].tolist(),
                "rxnsmiles": group["rxnsmiles"].tolist(),
                "rxnsmiles_ordered": group["rxnsmiles_ordered"].tolist(),
                "sorted_smiles": group["sorted_smiles"].tolist(),
            }

        else:
            combined_row = {
                "Entry": seq_id,
                "Sorted predsmiles": group["Sorted predsmiles"].tolist(),
                "Beam rank": group["Beam rank"].tolist(),
                "Score": group["Score"].tolist(),
                "EC 3digit pred": group["EC 3digit pred"].tolist()
            }

        combined_rows.append(combined_row)
    combined_df = pd.DataFrame(combined_rows)
    return combined_df


def clean_swissprot_ec(ec, incomplete=False):
    if pd.isna(ec):
        return None
    ec = ec.split(";")
    if not incomplete:
        ec = [e.strip() for e in ec if "-" not in e]
    else:
        ec = [e.strip() for e in ec]

    return list(set(ec))


def clean_smiles_string(smiles):
    if pd.isna(smiles):
        return []
    smiles = smiles.split(";")

    return list(set(smiles))


def clean_swissprot_rhea(rhea):
    if pd.isna(rhea):
        return None

    rhea = rhea.split(" ")
    rhea = [r.strip().split(":")[1] for r in rhea]
    return list(set(rhea))


def plot_ec_levels_from_dicts(
    result_dicts, level_labels=None, title=None, savepath=None
):
    """
    result_dicts: list of evaluate_all(...) results (dicts)
    level_labels: optional list of labels for legend (same length as result_dicts)
    """
    metrics_order = [
        ("Accuracy", "subset_accuracy"),
        ("Micro F1", ("micro", "F1")),
        ("Macro F1", ("macro", "F1")),
        ("Weighted F1", ("weighted", "F1")),
        ("Micro Precision", ("micro", "Precision")),
        ("Macro Precision", ("macro", "Precision")),
        ("Weighted Precision", ("weighted", "Precision")),
        ("Micro Recall", ("micro", "Recall")),
        ("Macro Recall", ("macro", "Recall")),
        ("Weighted Recall", ("weighted", "Recall")),
    ]

    n_levels = len(result_dicts)
    n_metrics = len(metrics_order)

    if level_labels is None:
        level_labels = [f"Level {i+1}" for i in range(n_levels)]

    # Extract values
    metrics_vals = np.zeros((n_levels, n_metrics), dtype=float)
    counts = []
    for i, res in enumerate(result_dicts):
        counts.append(res.get("n_after_filter", res.get("n_samples_evaluated", None)))
        for j, metric in enumerate(metrics_order):
            label, spec = metric
            if isinstance(spec, tuple):
                sec, key = spec
                metrics_vals[i, j] = float(res[sec][key])
            else:
                metrics_vals[i, j] = float(res[spec])

    # Plot
    x = np.arange(n_metrics)
    bar_width = 0.18
    offsets = (np.arange(n_levels) - (n_levels - 1) / 2.0) * bar_width
    colors = ["#2ca02c", "#ff7f0e", "#1f77b4", "#d62728"][:n_levels]

    fig, ax = plt.subplots(figsize=(14, 6))
    for i in range(n_levels):
        ax.bar(
            x + offsets[i],
            metrics_vals[i],
            width=bar_width,
            color=colors[i],
            edgecolor="black",
            label=f"{level_labels[i]} (n={counts[i]})",
        )

    # Annotate
    for i in range(n_levels):
        for j in range(n_metrics):
            val = metrics_vals[i, j]
            ax.text(
                x[j] + offsets[i],
                val + 0.01,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics_order], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=150)
    plt.show()


def plot_label_metrics(result_dict, title=None, savepath=None):
    """
    Plot metrics for a single evaluate(...) result where ec_mode=False.
    Same style as your EC-level plots, but only 1 group of bars.
    """

    metrics_order = [
        ("Accuracy", "subset_accuracy"),
        ("Micro F1", ("micro", "F1")),
        ("Macro F1", ("macro", "F1")),
        ("Weighted F1", ("weighted", "F1")),
        ("Micro Precision", ("micro", "Precision")),
        ("Macro Precision", ("macro", "Precision")),
        ("Weighted Precision", ("weighted", "Precision")),
        ("Micro Recall", ("micro", "Recall")),
        ("Macro Recall", ("macro", "Recall")),
        ("Weighted Recall", ("weighted", "Recall")),
    ]

    # Extract values
    values = []
    for label, spec in metrics_order:
        if isinstance(spec, tuple):
            sec, key = spec
            values.append(float(result_dict[sec][key]))
        else:
            values.append(float(result_dict[spec]))

    x = np.arange(len(metrics_order))

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(x, values, color="#1f77b4", edgecolor="black")

    # Annotate bars
    for rect, val in zip(bars, values):
        ax.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 0.01,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics_order], rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)

    n_total = result_dict["n_total"]
    n_eval = result_dict["n_after_filter"]

    final_title = f"Label Metrics (n_total={n_total}, evaluated={n_eval})"
    ax.set_title(final_title, fontsize=12)

    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    if savepath:
        plt.savefig(savepath, dpi=150)
        print("Saved plot to:", savepath)

    plt.show()