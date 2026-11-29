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


# ==============
# Path Constants
# ==============

QMLROOT = Path("QMLruns/results")
CMLROOT = Path("CMLruns/results")
FOLDERDESCRIPTIONS = {
    # "AD": "Antiderivative",
    # "HEAT": "Heat Equation",
    # "DR": "Diffusion-Reaction",
    "BURGERS": "Burgers' Equation",
}
QMLPATHS = [QMLROOT / Path(x) for x in FOLDERDESCRIPTIONS.keys()]
CMLPATHS = [CMLROOT / Path(x) for x in FOLDERDESCRIPTIONS.keys()]

# ===========================================================================
# Read experimental data, calculate parameter count, and store into DataFrame
# ===========================================================================

## QML data
qmldfs = dict.fromkeys(FOLDERDESCRIPTIONS)

for folder, folderpath in zip(FOLDERDESCRIPTIONS, QMLPATHS):
    resultdirs = [x for x in os.listdir(folderpath) if os.path.isdir(folderpath / Path(x))]

    results = []

    for drip in resultdirs:
        try:
            history = read_loss_history(os.path.join(folderpath, drip, "loss_history.txt"))
            report = read_test_report(os.path.join(folderpath, drip, "test_report.txt"))
            Q = int(re.findall("([0-9]+)Q", drip)[0])
            R = int(re.findall("([0-9]+)R", drip)[0])
            S = int(re.findall("([0-9]+)S", drip)[0])
            if folder in ["AD", "HEAT"]:
                P = 4 * Q * R + 1
            elif folder == "DR":
                P = 4 * Q * R + 1 * (Q**2 + Q) + 1
            elif folder == "BURGERS":
                P = 4 * Q * R + R * (Q**2 + Q) + 1
            else:
                raise FileNotFoundError("Well darn how did you fuck that up...")
            results.append(
                {
                    "Q": Q,
                    "R": R,
                    "S": S,
                    "P": P,
                    "history": history,
                    "report": report,
                }
            )
        except FileNotFoundError as e:
            print(e)

    qmldfs[folder] = pd.DataFrame(results)

## CML now
cmldfs = dict.fromkeys(FOLDERDESCRIPTIONS)

for folder, folderpath in zip(FOLDERDESCRIPTIONS, CMLPATHS):
    resultdirs = [x for x in os.listdir(folderpath) if os.path.isdir(folderpath / Path(x))]

    results = []

    for drip in resultdirs:
        try:
            history = read_loss_history(os.path.join(folderpath, drip, "loss_history.txt"))
            report = read_test_report(os.path.join(folderpath, drip, "test_report.txt"))
            G = int(re.findall("([0-9]+)G", drip)[0])
            R = int(re.findall("([0-9]+)R", drip)[0])
            S = int(re.findall("([0-9]+)S", drip)[0])
            P = (2 * R - 1) * (G**2 + G) + 2 * G + 1. 
            results.append(
                {
                    "G": G,
                    "R": R,
                    "S": S,
                    "P": P,
                    "history": history,
                    "report": report,
                }
            )
        except FileNotFoundError as e:
            print(e)

    cmldfs[folder] = pd.DataFrame(results)

# ===========================================
# Process training histories and test reports
# ===========================================

qml_unique_qs = dict.fromkeys(qmldfs.keys())
for key in qmldfs.keys():
    qml_unique_qs[key] = qmldfs[key].Q.unique().astype(int).tolist()
qml_unique_rs = dict.fromkeys(qmldfs.keys())
for key in qmldfs.keys():
    qml_unique_rs[key] = qmldfs[key].R.unique().astype(int).tolist()

qmlhistory = {}
qmlreport = {}
qmlparams = {}
print(f"======={'QML':^10}=======================================================")
print("| Circuit Configuration | Last Train Loss (avg) | Test Set Error (avg) |")
for key in qmldfs.keys():
    qmlhistory[key] = {}
    qmlreport[key] = {}
    qmlparams[key] = {}
    print(f"======={key:^10}=======================================================")
    for q, r in product(qml_unique_qs[key], qml_unique_rs[key]):
        # allocate if needed
        combo = (q, r)
        if combo not in qmlhistory.keys():
            qmlhistory[key][combo] = {}
        if combo not in qmlreport.keys():
            qmlreport[key][combo] = None
        # filter
        filter = (qmldfs[key].Q==q) & (qmldfs[key].R==r)
        qmldfs[key][filter]
        # collect training history
        histories = np.stack(qmldfs[key][filter].history)
        qmlhistory[key][combo] = {
            "mean": histories.mean(axis=0),
            "std": histories.std(axis=0),
        }
        qmlhistory[key][combo]["m_minus_s"] = qmlhistory[key][combo]["mean"] - qmlhistory[key][combo]["std"]
        qmlhistory[key][combo]["m_plus_s"] = qmlhistory[key][combo]["mean"] + qmlhistory[key][combo]["std"]
        # collect test report
        errordf = pd.DataFrame(qmldfs[key][filter].report.values.tolist())
        qmlreport[key][combo] = errordf
        #
        qmlparams[key][combo] = qmldfs[key][filter].P
        #
        print(f"|{str(combo)+' P='+str(qmlparams[key][combo].mean().astype(int)):^23}|{qmlhistory[key][combo]["mean"][-1]:^23.2E}|{qmlreport[key][combo]["mean"].mean():^22.2E}|")
        print("+-----------------------+-----------------------+----------------------+")

cml_unique_gs = dict.fromkeys(cmldfs.keys())
for key in cmldfs.keys():
    cml_unique_gs[key] = cmldfs[key].G.unique().astype(int).tolist()
cml_unique_rs = dict.fromkeys(cmldfs.keys())
for key in cmldfs.keys():
    cml_unique_rs[key] = cmldfs[key].R.unique().astype(int).tolist()

cmlhistory = {}
cmlreport = {}
cmlparams = {}
print(f"======={'CML':^10}=======================================================")
print("| Circuit Configuration | Last Train Loss (avg) | Test Set Error (avg) |")
for key in cmldfs.keys():
    cmlhistory[key] = {}
    cmlreport[key] = {}
    cmlparams[key] = {}
    print(f"======={key:^10}=======================================================")
    for g, r in product(cml_unique_gs[key], cml_unique_rs[key]):
        # allocate if needed
        combo = (g, r)
        if combo not in cmlhistory.keys():
            cmlhistory[key][combo] = {}
        if combo not in cmlreport.keys():
            cmlreport[key][combo] = None
        # filter
        filter = (cmldfs[key].G==g) & (cmldfs[key].R==r)
        cmldfs[key][filter]
        # collect training history
        histories = np.stack(cmldfs[key][filter].history)
        cmlhistory[key][combo] = {
            "mean": histories.mean(axis=0),
            "std": histories.std(axis=0),
        }
        cmlhistory[key][combo]["m_minus_s"] = cmlhistory[key][combo]["mean"] - cmlhistory[key][combo]["std"]
        cmlhistory[key][combo]["m_plus_s"] = cmlhistory[key][combo]["mean"] + cmlhistory[key][combo]["std"]
        # collect test report
        errordf = pd.DataFrame(cmldfs[key][filter].report.values.tolist())
        cmlreport[key][combo] = errordf
        #
        cmlparams[key][combo] = cmldfs[key][filter].P
        #
        print(f"|{str(combo)+' P='+str(cmlparams[key][combo].mean().astype(int)):^23}|{cmlhistory[key][combo]["mean"][-1]:^23.2E}|{cmlreport[key][combo]["mean"].mean():^22.2E}|")
        print("+-----------------------+-----------------------+----------------------+")

# ===============================================
# Generate panel of test error vs parameter count
# ===============================================

fig, axes = plt.subplots(1, 1, figsize=(7,5), dpi=400)
for kdx, key in enumerate(list(FOLDERDESCRIPTIONS.keys())):
    row = kdx #// 2
    #col = kdx % 2

    all_xs = []
    all_ys = []

    # plot QML info
    grouped_xs = []
    grouped_ys = []
    for combo in qmlparams[key].keys():
        grouped_xs.append(qmlparams[key][combo].mean().astype(int))
        grouped_ys.append(qmlreport[key][combo]["mean"])

    all_xs.extend(grouped_xs)
    for y in grouped_ys:
        all_ys.extend(y.values)

    bp = axes.boxplot(
        grouped_ys,
        positions=grouped_xs,
        widths=[x * 0.08 for x in grouped_xs],
        patch_artist=True,
        manage_ticks=False,
        showfliers=False
    )

    for box in bp["boxes"]:
        box.set_facecolor("C0")
        box.set_alpha(0.25)
        box.set_edgecolor("C0")
    for element in ["whiskers", "caps", "medians"]:
        for artist in bp[element]:
            artist.set_color("C0")
    axes.plot([], [], color="C0", linewidth=6, alpha=0.5,
            label=f"QONet")

    # plot CML info
    grouped_xs = []
    grouped_ys = []
    for combo in cmlparams[key].keys():
        grouped_xs.append(cmlparams[key][combo].mean().astype(int))
        grouped_ys.append(cmlreport[key][combo]["mean"])

    all_xs.extend(grouped_xs)
    for y in grouped_ys:
        all_ys.extend(y.values)

    bp = axes.boxplot(
        grouped_ys,
        positions=grouped_xs,
        widths=[x * 0.08 for x in grouped_xs],
        patch_artist=True,
        manage_ticks=False,
        showfliers=False
    )

    for box in bp["boxes"]:
        box.set_facecolor("C1")
        box.set_alpha(0.25)
        box.set_edgecolor("C1")
    for element in ["whiskers", "caps", "medians"]:
        for artist in bp[element]:
            artist.set_color("C1")
    axes.plot([], [], color="C1", linewidth=6, alpha=0.5,
            label=f"DeepONet")

    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.legend()
    axes.set_title(FOLDERDESCRIPTIONS[key])
    axes.set_xlabel("Parameter Count")
    axes.set_ylabel("RMSE over Test Set")

    if False:
        ax = axes
        ymin = min(all_ys)
        ymax = max(all_ys)
        # Choose a nice tick interval based on the data range
        step = 0.02  # 0.001 if ymax < 0.01 else 0.01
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
        ax.set_ylim(ymin * 0.95, ymax * 1.1)

fig.suptitle("Comparison between DeepONet and QONet")
plt.tight_layout()
plt.savefig("compare_panel_small.png")
plt.close()
breakpoint()
