import argparse
from itertools import product
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import re
import scipy
from scipy import stats
import statsmodels.api as sm
import sys

parser = argparse.ArgumentParser(prog="python surface_plot.py", usage="%(prog)s [options]")
parser.add_argument("-f", "--folder", type=str, default="results/AD", help="result folder to read from")
parser.add_argument("-l", "--logy", action="store_true")

args = parser.parse_args()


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

resultdirs = [x for x in os.listdir(args.folder) if os.path.isdir(os.path.join(args.folder,x))]

results = []

for drip in resultdirs:
    try:
        history = read_loss_history(os.path.join(args.folder, drip, "loss_history.txt"))
        report = read_test_report(os.path.join(args.folder, drip, "test_report.txt"))
        G = int(re.findall("([0-9]*)G", drip)[0])
        R = int(re.findall("([0-9]*)R", drip)[0])
        S = int(re.findall("([0-9]*)S", drip)[0])
        results.append(
            {
                "G": G,
                "R": R,
                "S": S,
                "history": history,
                "report": report,
            }
        )
    except FileNotFoundError as e:
        print(e)

df = pd.DataFrame(results)

# ===========================================
# Process training histories and test reports
# ===========================================

unique_g = df.G.unique().astype(int).tolist()
unique_r = df.R.unique().astype(int).tolist()

history = {}
report = {}
for g, r in product(unique_g, unique_r):
    # allocate if needed
    combo = (g, r)
    if combo not in history.keys():
        history[combo] = {}
    if combo not in report.keys():
        report[combo] = None
    # filter
    filter = (df.G==g) & (df.R==r)
    df[filter]
    # collect training history
    histories = np.stack(df[filter].history)
    history[combo] = {
        "mean": histories.mean(axis=0),
        "std": histories.std(axis=0),
        "max": histories.max(axis=0),
        "min": histories.min(axis=0),
    }
    history[combo]["m_minus_s"] = history[combo]["mean"] - history[combo]["std"]
    history[combo]["m_plus_s"] = history[combo]["mean"] + history[combo]["std"]
    # collect test report
    errordf = pd.DataFrame(df[filter].report.values.tolist())
    report[combo] = errordf
    #
    print(f"=== {combo} ===")
    print(f"Last training loss, mean: {history[combo]["mean"][-1]:.2E}")
    print(f"Test set, error (mean): {report[combo]["mean"].mean():.2E}")

# ===========================================
# Plot training histories, group by qubits
# ===========================================

for gdx, g in enumerate(unique_g):

    plt.figure(figsize=(6,4))
    plt.yscale("log")

    for key in history.keys():
        if key[0] != g:
            continue
        colour = unique_r.index(key[1])
        plt.plot(history[key]["mean"], color=f"C{colour}", linewidth=1)
        plt.fill_between(
            range(history[key]["mean"].shape[0]),
            #history[key].get("mean") - history[key].get("std"),
            #history[key].get("mean") + history[key].get("std"),
            history[key].get("min"),
            history[key].get("max"),
            color=f"C{colour}", alpha=0.10, label=key
        )

    plt.legend(loc="upper right")
    plt.title(f"Training Losses (DeepONet on {g} Grid Points)")
    plt.xlabel("Epoch")
    plt.ylabel("Root Mean Square Error")
    plt.savefig(f"{args.folder}/training_{g}G.png")
    plt.close()

# ===========================================
# Plot test reports, grouping by qubits
# ===========================================

for gdx, g in enumerate(unique_g):
    xs = []
    ys = []

    for key in report.keys():
        if key[0] != g:
            continue
        r = key[1]
        xs.extend([r for _ in report[key]["mean"].values.tolist()])
        ys.extend(report[key]["mean"].values.tolist())

    plt.figure(figsize=(6,5))
    plt.scatter(xs, ys)

    res = stats.linregress(xs, ys)

    axpt0 = (min(xs), min(xs) * res.slope + res.intercept)
    axpt1 = (max(xs), max(xs) * res.slope + res.intercept)
    plt.axline(axpt0, axpt1, linestyle="--", color="red", label="OLS Fit")

    t_crit = scipy.stats.t.ppf(1-0.05/2, df=len(xs)-2)

    # Account for slope/intercept covariance
    cov_mb = -np.mean(xs) * res.stderr**2

    # Standard error of fitted values
    x_fit = np.linspace(min(xs), max(xs), 200)
    y_fit = x_fit * res.slope + res.intercept

    se_fit = np.sqrt(
        (x_fit * res.stderr)**2
        + res.intercept_stderr**2
        + 2 * x_fit * cov_mb
    )

    # 95% confidence bounds
    y_lo = y_fit - t_crit * se_fit
    y_hi = y_fit + t_crit * se_fit

    plt.plot(x_fit, y_lo, linestyle=":", color="red", label="95% Confidence Interval")
    plt.plot(x_fit, y_hi, linestyle=":", color="red")

    x_ticks = range(np.floor(np.min(xs)), np.ceil(np.max(xs))+1)
    plt.xticks(x_ticks)

    plt.legend()
    plt.title(f"Test Error vs Number of Trainable Blocks (DeepONet on {g} Grid Points)")
    plt.xlabel("Number of Trainable Blocks")
    plt.ylabel("Root Mean Square Error over Test Set")
    plt.tight_layout()
    plt.savefig(f"{args.folder}/test_{g}G.png")
    plt.close()


# ======================================================
# Plot test reports all on one plot, color code by qubit
# ======================================================

fig, ax = plt.subplots(figsize=(8, 5))

markerstyle = ['o', 's', '^', 'D']

n_groups = len(unique_g)
box_width = 0.8 / n_groups

all_xs = []

for qdx, q in enumerate(unique_g):
    xs = []
    ys = []

    for key in report.keys():
        if key[0] != q:
            continue
        r = key[1]
        vals = report[key]["mean"].values.tolist()
        xs.extend([r] * len(vals))
        ys.extend(vals)

    xs = np.array(xs)
    ys = np.array(ys)
    all_xs.extend(xs)

    # Group y-values by integer x-value
    x_unique = sorted(np.unique(xs))
    grouped_ys = [ys[xs == x] for x in x_unique]

    # Offset boxes so different qubit counts appear side by side
    offset = (qdx - (n_groups - 1) / 2) * box_width
    positions = np.array(x_unique) + offset

    # Box-and-whisker plot
    bp = ax.boxplot(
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
    ax.plot([], [], color=color, linewidth=6, alpha=0.5,
            label=f"{q} qubits")

    if not args.logy:
        # Linear regression
        res = stats.linregress(xs, ys)
    
        x_fit = np.linspace(min(xs), max(xs), 200)
        y_fit = res.slope * x_fit + res.intercept
    
        ax.plot(
            x_fit, y_fit,
            linestyle="--", linewidth=1,
            color=color
        )
    
        # 95% confidence interval
        t_crit = scipy.stats.t.ppf(0.975, df=len(xs)-2)
        cov_mb = -np.mean(xs) * res.stderr**2
    
        se_fit = np.sqrt(
            (x_fit * res.stderr)**2
            + res.intercept_stderr**2
            + 2 * x_fit * cov_mb
        )
    
        ax.fill_between(
            x_fit,
            y_fit - t_crit * se_fit,
            y_fit + t_crit * se_fit,
            color=color,
            alpha=0.05
        )

# Integer x-axis ticks
ax.set_xticks(sorted(set(all_xs)))

ax.legend()
ax.set_title("Test Error vs Number of Trainable Blocks")
ax.set_xlabel("Number of Trainable Blocks")
ax.set_ylabel("Root Mean Square Error over Test Set")

plt.tight_layout()
if args.logy:
    plt.yscale("log")
    plt.savefig(f"{args.folder}/test_all_log.png", dpi=300)
else:
    plt.savefig(f"{args.folder}/test_all.png", dpi=300)
plt.close()

# =============================================================================================
# Plot test reports as surface / 3D scatter, with qubits and number of trainable blocks as axes
# =============================================================================================

xs = []
ys = []
zs = []

for key in report.keys():
    q, r = key
    xs.extend([q for _ in report[key]["mean"].values.tolist()])
    ys.extend([r for _ in report[key]["mean"].values.tolist()])
    zs.extend(report[key]["mean"].values.tolist())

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
print(f"Standard Error of Qubit Slope: {slope_q_se:.4E}")
print(f"Calculated Block Slope: {slope_r:.4E}")
print(f"Standard Error of Block Slope: {slope_r_se:.4E}")
print(f"Calculated Intercept: {intercept:.4E}")
print(f"Standard Error of Intercept: {intercept_se:.4E}")
print(f"R-squared: {res.rsquared:.4f}")
print(f"Adjusted R-squared: {res.rsquared_adj:.4f}")

# 95% confidence intervals for coefficients
ci = res.conf_int(alpha=0.05)
print(f"95% CI for Qubit Slope: [{ci[1,0]:.4E}, {ci[1,1]:.4E}]")
print(f"95% CI for Block Slope: [{ci[2,0]:.4E}, {ci[2,1]:.4E}]")

# Generate fitted surface
x_fit = np.linspace(min(xs), max(xs), 30)
y_fit = np.linspace(min(ys), max(ys), 30)
X_fit, Y_fit = np.meshgrid(x_fit, y_fit)

Z_fit = intercept + slope_q * X_fit + slope_r * Y_fit

# Plot observations and fitted plane
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

ax.scatter(xs, ys, zs, color="blue", label="Test Results")
ax.plot_surface(X_fit, Y_fit, Z_fit,
                color="red", alpha=0.3)

ax.set_xlabel("Number of Qubits")
ax.set_ylabel("Number of Trainable Blocks")
ax.set_zlabel("Root Mean Square Error")
ax.set_title("Test Error vs Qubits and Trainable Blocks")

ax.legend()
plt.tight_layout()
plt.savefig(f"{args.folder}/test_surface.png", dpi=300)
plt.close()

breakpoint()
