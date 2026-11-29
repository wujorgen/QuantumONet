import argparse
from itertools import product
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterSciNotation, NullLocator, FuncFormatter
import numpy as np
import os
import pandas as pd
from pathlib import Path
import re
import scipy
from scipy import stats
import statsmodels.api as sm
import sys

parser = argparse.ArgumentParser(prog="python surface_plot.py", usage="%(prog)s [options]")
parser.add_argument("-p", "--path", type=str, default="results/", help="Path to base result folder")
parser.add_argument("-f", "--folders", nargs='+', default=["AD", "HEAT", "DR", "BURGERS"], type=str, help="List of result folders to fetch")
parser.add_argument("-l", "--logy", action="store_true")

args = parser.parse_args()

RESULTROOT = Path("results")
FOLDERDESCRIPTIONS = {
    "AD": "Antiderivative",
    "HEAT": "Heat Equation",
    "DR": "Diffusion-Reaction",
    "BURGERS": "Burgers' Equation",
}
FOLDERPATHS = [
    RESULTROOT / Path(x) for x in FOLDERDESCRIPTIONS.keys()
]


# ================
# Helper functions
# ================


def read_loss_history(fpath:str="loss_history.txt"):
    file_contents = np.loadtxt(fpath, skiprows=1, delimiter=",")
    return file_contents[:,0]


def read_test_report(fpath:str="test_report.txt"):
    with open(fpath) as f:
        file = f.readlines()
    return {
        "mean": float(file[0].split(":")[1].strip()),
        "std": float(file[1].split(":")[1].strip()),
    }


# =============================================
# Read experiment data and store into DataFrame
# =============================================
dfs = dict.fromkeys(FOLDERDESCRIPTIONS)

for folder, folderpath in zip(FOLDERDESCRIPTIONS, FOLDERPATHS):
    resultdirs = [x for x in os.listdir(folderpath) if os.path.isdir(folderpath / Path(x))]

    results = []

    for drip in resultdirs:
        try:
            history = read_loss_history(os.path.join(folderpath, drip, "loss_history.txt"))
            report = read_test_report(os.path.join(folderpath, drip, "test_report.txt"))
            Q = int(re.findall("([0-9]*)G", drip)[0])
            R = int(re.findall("([0-9]*)R", drip)[0])
            S = int(re.findall("([0-9]*)S", drip)[0])
            results.append(
                {
                    "Q": Q,
                    "R": R,
                    "S": S,
                    "history": history,
                    "report": report,
                }
            )
        except FileNotFoundError as e:
            print(e)

    dfs[folder] = pd.DataFrame(results)

# ===========================================
# Process training histories and test reports
# ===========================================

unique_qs = dict.fromkeys(dfs.keys())
for key in dfs.keys():
    unique_qs[key] = dfs[key].Q.unique().astype(int).tolist()
unique_rs = dict.fromkeys(dfs.keys())
for key in dfs.keys():
    unique_rs[key] = dfs[key].R.unique().astype(int).tolist()

history = {}
report = {}
print("| Circuit Configuration | Last Train Loss (avg) | Test Set Error (avg) |")
for key in dfs.keys():
    history[key] = {}
    report[key] = {}
    print(f"======={key:^10}=======================================================")
    for q, r in product(unique_qs[key], unique_rs[key]):
        # allocate if needed
        combo = (q, r)
        if combo not in history.keys():
            history[combo] = {}
        if combo not in report.keys():
            report[combo] = None
        # filter
        filter = (dfs[key].Q==q) & (dfs[key].R==r)
        dfs[key][filter]
        # collect training history
        histories = np.stack(dfs[key][filter].history)
        history[key][combo] = {
            "mean": histories.mean(axis=0),
            "std": histories.std(axis=0),
        }
        history[key][combo]["m_minus_s"] = history[key][combo]["mean"] - history[key][combo]["std"]
        history[key][combo]["m_plus_s"] = history[key][combo]["mean"] + history[key][combo]["std"]
        # collect test report
        errordf = pd.DataFrame(dfs[key][filter].report.values.tolist())
        report[key][combo] = errordf
        #
        print(f"|{str(combo):^23}|{history[key][combo]["mean"][-1]:^23.2E}|{report[key][combo]["mean"].mean():^22.2E}|")
        print("+-----------------------+-----------------------+----------------------+")

# ==========================
# Make big test report panel
# ==========================
fig, axes = plt.subplots(2, 2, figsize=(9, 9))
for kdx, key in enumerate(list(dfs.keys())):
    row = kdx // 2
    col = kdx % 2

    n_groups = len(unique_qs[key])
    box_width = 0.8 / n_groups

    all_xs = []
    all_ys = []

    for qdx, q in enumerate(unique_qs[key]):
        xs = []
        ys = []

        for reportkey in report[key].keys():
            if reportkey[0] != q:
                continue
            r = reportkey[1]
            vals = report[key][reportkey]["mean"].values.tolist()
            xs.extend([r] * len(vals))
            ys.extend(vals)
        
        xs = np.array(xs)
        ys = np.array(ys)
        all_xs.extend(xs)
        all_ys.extend(ys)

        # Group y-values by integer x-value
        x_unique = sorted(np.unique(xs))
        grouped_ys = [ys[xs == x] for x in x_unique]

        # Offset boxes so different qubit counts appear side by side
        offset = (qdx - (n_groups - 1) / 2) * box_width
        positions = np.array(x_unique) + offset

        # Box-and-whisker plot
        bp = axes[row, col].boxplot(
            grouped_ys,
            positions=positions,
            widths=box_width * 0.85,
            patch_artist=True,
            manage_ticks=False,
            showfliers=False
        )

        # Match colors to qubit count
        color = f"C{qdx}"

        for box in bp["boxes"]:
            box.set_facecolor(color)
            box.set_alpha(0.35)
            box.set_edgecolor(color)

        for element in ["whiskers", "caps", "medians"]:
            for artist in bp[element]:
                artist.set_color(color)

        # Add legend entry
        axes[row, col].plot([], [], color=color, linewidth=6, alpha=0.5,
                label=f"{q} qubits")

    axes[row, col].legend()
    axes[row, col].set_xticks(sorted(set(all_xs)))
    axes[row, col].set_xlabel("Number of Trainable Blocks")
    axes[row, col].set_ylabel("RMSE over Test Set")
    axes[row, col].set_title(FOLDERDESCRIPTIONS[key])

    ax = axes[row, col]
    ax.set_yscale("log")
    ymin = min(all_ys)
    ymax = max(all_ys)
    # Choose a nice tick interval based on the data range
    if row == 0 and col == 0:
        step = 0.01
    elif row == 0 and col == 1:
        step = 0.02
    else:
        step = 0.02
    ticks = np.arange(
        np.ceil(ymin / step) * step,
        ymax + step / 2,
        step
    )
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda y, pos: f"{y:.3f}")
    )
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(ymin * 0.9, ymax * 1.1)

fig.suptitle("QONet Test Results")
plt.tight_layout()
plt.savefig(RESULTROOT / Path("panel.png"))

# ==============================================================
# TODO: Report multivariate OLS fit w/ uncertainty for each test
# ==============================================================

for kdx, key in enumerate(list(dfs.keys())):
    print(f"======={key:^10}=======================================================")
    xs = []
    ys = []
    zs = []

    for reportkey in report[key].keys():
        q, r = reportkey
        xs.extend([q for _ in report[key][reportkey]["mean"].values.tolist()])
        ys.extend([r for _ in report[key][reportkey]["mean"].values.tolist()])
        zs.extend(report[key][reportkey]["mean"].values.tolist())

    # Convert to numpy arrays
    xs = np.array(xs)
    ys = np.array(ys)
    zs = np.array(zs)

    # Perform multiple linear regression

    X = np.column_stack((xs, ys))
    X = sm.add_constant(X)

    res = sm.OLS(zs, X).fit()

    # Extract coefficients and uncertainties
    intercept, slope_q, slope_r = res.params
    intercept_se, slope_q_se, slope_r_se = res.bse

    print(f"Calculated Qubit Slope: {slope_q:.4E}")
    print(f"     Standard Error of: {slope_q_se:.4E}")
    print(f"Calculated Block Slope: {slope_r:.4E}")
    print(f"        Standard Error: {slope_r_se:.4E}")
    print(f"  Calculated Intercept: {intercept:.4E}")
    print(f"        Standard Error: {intercept_se:.4E}")
    print(f"             R-squared: {res.rsquared:.4f}")
    print(f"    Adjusted R-squared: {res.rsquared_adj:.4f}")

    # 95% confidence intervals for coefficients
    ci = res.conf_int(alpha=0.05)
    print(f"95% CI for Qubit Slope: [{ci[1,0]:.4E}, {ci[1,1]:.4E}]")
    print(f"95% CI for Block Slope: [{ci[2,0]:.4E}, {ci[2,1]:.4E}]")
