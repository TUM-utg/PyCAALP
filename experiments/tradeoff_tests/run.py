"""Main run file for lambda sensitivity
(engineering weights vs time balancing tradeoff)

Basic usage:
    $ python -m experiments.tradeoff_tests.run

"""

import os
import json
import statistics
from loguru import logger
import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless / cluster-safe
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

from pycaalp.gapp.file_formats import save_all_res_to_json
from pycaalp.gapp.assembly_digraph import AssemblyDigraph
from pycaalp.time_balancing.model import run_mip

FORMAT = "svg"
FONT = "Liberation Serif"

# TUM colour palette (grey, blue, black, green, orange, purple), as RGB 0-255 —
# matches strategy_comparison / bl_union_convergence.
MFCS_RGB = [
    (153, 153, 153),
    (0, 101, 189),
    (0, 0, 0),
    (159, 186, 54),
    (227, 114, 34),
    (101, 55, 142),
]
TUM = [tuple(c / 255 for c in rgb) for rgb in MFCS_RGB]

# λ is a continuous sweep: gradient grey → TUM blue → TUM green.
_TUM_CMAP = mcolors.LinearSegmentedColormap.from_list("tum", [TUM[0], TUM[1], TUM[3]])


def minmax_norm(attr_vals: list, add=0.0) -> list:
    """Calculate the minmax norm of a vector

    Args:
        vec_2_norm: Unnormalized values of a vector.

    Returns:
        Normalized vector.
    """
    norm_vals = []
    minx = min(attr_vals)
    maxx = max(attr_vals)
    for value in attr_vals:
        if abs(maxx - minx) < 1e-4:
            norm_vals.append(0.0 + add)
        else:
            norm_vals.append((value - minx) / (maxx - minx) + add)
    return norm_vals


def full_run(parts_filename, w_balanced):
    # MIP options
    num_phases = 3
    alphas = []
    digraph_weights = []
    plp_val = []
    w_tech_all = [1, 0, 0, 0.3333]
    w_tol_all = [0, 1, 0, 0.3333]
    w_hand_all = [0, 0, 1, 0.3333]

    for w_tech, w_tol, w_hand in zip(w_tech_all, w_tol_all, w_hand_all):
        # 1st create the assembly graph
        assembly_digraph = AssemblyDigraph(
            file_name=parts_filename,
            w_tech=w_tech,
            w_hand=w_hand,
            w_tol=w_tol,
            w_mass=0,
        )
        assembly_digraph.compute_assembly_digraph_complete()

        # 2nd run MIP
        result, _ = run_mip(
            assembly_digraph=assembly_digraph,
            num_phases=num_phases,
            w_balanced=w_balanced,
            full_result_output=True,
        )

        # Add alphas
        alphas.append(result["alpha"] * result["equal_effect_factor"])
        digraph_weights.append(sum(result["digraph_weights"].values()))

    mean_digraph_weight = statistics.mean(digraph_weights)
    # std_digraph_weight = statistics.stdev(digraph_weights)

    mean_alpha = statistics.mean(alphas)

    # Use the plp's c factor to normalize plp/asp near to 1
    ratio_di_w_al = np.array(digraph_weights) / np.array(alphas)

    mean_ratio_di_w_al = np.mean(ratio_di_w_al)
    std_ratio_di_w_al = np.std(ratio_di_w_al)

    return mean_digraph_weight, mean_alpha, mean_ratio_di_w_al, std_ratio_di_w_al


def run_tradeoff_test(parts_filename, results_filename, lambdas):
    multi_lambda_res = {}
    for l in lambdas:
        sum_w_edges, alpha, ratios, std_ratio = full_run(parts_filename, l)
        multi_lambda_res[f"{l}"] = {
            "s_w_e": sum_w_edges,
            "alpha": alpha,
            "mean_ration_di_w_al": ratios,
            "std_ratio_di_w_al": std_ratio,
        }

    save_all_res_to_json(multi_lambda_res, results_filename)
    return multi_lambda_res


def plot_terms(results_filename):

    with open(results_filename, "r", encoding="utf-8") as file:
        results = json.load(file)

    lambdas = [float(k) for k in results.keys()]
    alphas = [res["alpha"] for res in results.values()]
    mean_ratio = [res["mean_ration_di_w_al"] for res in results.values()]
    std_ratio = [res["std_ratio_di_w_al"] for res in results.values()]
    s_w_e = [res["s_w_e"] for res in results.values()]

    # calculate norms for vals
    normal_alphas = minmax_norm(alphas)
    normal_s_w_e = minmax_norm(s_w_e)
    norms = np.sqrt(np.array(normal_alphas) ** 2 + np.array(normal_s_w_e) ** 2)
    # print(norms)
    id_knee = np.argmin(norms)
    knee_point = lambdas[id_knee]
    # print(knee_point)
    knee_x = normal_alphas[id_knee]
    knee_y = normal_s_w_e[id_knee]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4))

    # 1. Pareto plot
    sc = ax0.scatter(normal_alphas, normal_s_w_e, c=lambdas, s=12, cmap=_TUM_CMAP)
    ax0.scatter(
        knee_x,
        knee_y,
        color=TUM[4],
        marker="*",
        s=120,
        edgecolors="black",
        linewidths=0.6,
        label=rf"Knee point ($\lambda={knee_point:.2f}$)",
    )
    fig.colorbar(sc, ax=ax0).set_label(
        r"Time balancing weight ($\lambda$)", fontname=FONT, fontsize=11
    )
    ax0.set_xlabel(r"Normalized objective 1 ($C_{eng}$)", fontname=FONT, fontsize=11)
    ax0.set_ylabel(r"Normalized objective 2 ($C_{time}$)", fontname=FONT, fontsize=11)
    ax0.set_title(
        "Pareto front in normalized objective space", fontname=FONT, fontsize=13
    )
    ax0.grid(True, linewidth=0.3, color="gray", alpha=0.4)
    ax0.legend(fontsize=8)

    # 2. Ratio plot
    inv_mean_ratio = 1 / np.array(mean_ratio)
    ax1.plot(
        lambdas,
        inv_mean_ratio,
        ".-",
        color=TUM[1],
        markersize=3,
        linewidth=1.0,
    )
    ax1.fill_between(
        lambdas,
        [yi - ei for yi, ei in zip(inv_mean_ratio, std_ratio)],
        [yi + ei for yi, ei in zip(inv_mean_ratio, std_ratio)],
        color=TUM[1],
        alpha=0.2,
    )
    ax1.axhline(
        y=1.0,
        color=TUM[2],
        linestyle="--",
        linewidth=1.0,
        label=r"Baseline ($C_{eng} = C_{time}$)",
    )
    ax1.set_xlabel(r"Time balancing weight ($\lambda$)", fontname=FONT, fontsize=11)
    ax1.set_ylabel(r"Ratio $C_{eng}$ / $C_{time}$", fontname=FONT, fontsize=11)
    ax1.set_title("Trade-off sensitivity analysis", fontname=FONT, fontsize=13)
    ax1.grid(True, linewidth=0.3, color="gray", alpha=0.4)
    ax1.legend(fontsize=8)

    fig.tight_layout()
    fname = os.path.join(os.path.dirname(results_filename), f"pareto_plot.{FORMAT}")
    fig.savefig(fname, format=FORMAT, dpi=1200)
    logger.info(f"Saved {fname}")
    plt.close(fig)


if __name__ == "__main__":

    logger.info(f"Running {__file__}")
    LAMBDA_VALUES = np.arange(0.01, 1.01, 0.02)
    # LAMBDA_VALUES = np.arange(0.05, 1.1, 0.3)
    PART_FNAME = "data/assembly_1/assembly_1_parts.json"
    RES_FNAME = os.path.join(os.path.dirname(__file__), "results.json")

    # run_tradeoff_test(PART_FNAME, RES_FNAME, LAMBDA_VALUES)
    plot_terms(RES_FNAME)
