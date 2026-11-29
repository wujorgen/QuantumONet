import matplotlib.pyplot as plt
import numpy as np
import os
import re
import scipy
from scipy import stats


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


resultroot = f"results/AD"
resultdirs = [x for x in os.listdir(resultroot) if os.path.isdir(os.path.join(resultroot,x))]

results = {}

for drip in resultdirs:
    try:
        history = read_loss_history(os.path.join(resultroot, drip, "loss_history.txt"))
        report = read_test_report(os.path.join(resultroot, drip, "test_report.txt"))
        Q = re.findall("([0-9]*)Q", drip)[0]
        R = re.findall("([0-9]*)R", drip)[0]
        S = re.findall("([0-9]*)S", drip)[0]
        combo = f"{Q}Q_{R}R"
        if combo not in results.keys():
            results[combo] = []
        results[combo].append(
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

histories = dict.fromkeys(results.keys())
reports = dict.fromkeys(results.keys())

for key, collection in results.items():
    histories[key] = {
        "all": np.stack([item["history"] for item in collection]),
    }
    reports[key] = {
        "all": np.stack([item["report"] for item in collection]),
    }
    histories[key]["mean"] = histories[key].get("all").mean(axis=0)
    histories[key]["std"] = histories[key].get("all").std(axis=0)
    histories[key]["min"] = histories[key].get("all").min(axis=0)
    histories[key]["max"] = histories[key].get("all").max(axis=0)

    reports[key]["means"] = [x["mean"] for x in reports[key]["all"]]
    reports[key]["mean"] = np.mean([x["mean"] for x in reports[key]["all"]])

    print(f"=== {key} ===")
    print(f"Final loss, mean: {histories.get(key).get('mean')[-1]:.3E}")
    print(f"Final loss,  std: {histories.get(key).get('std')[-1]:.3E}")
    print(f"Final loss,  min: {histories.get(key).get('min')[-1]:.3E}")
    print(f"Final loss,  max: {histories.get(key).get('max')[-1]:.3E}")

    print(f"Test loss, mean: {reports[key]['mean']:.3E}")

plt.figure(figsize=(6,4))
plt.yscale("log")

for i, key in enumerate(histories.keys()):
    plt.plot(range(histories[key]["mean"].shape[0]), histories[key].get("mean"), color=f"C{i}")
    # plt.plot(range(histories[key]["min"].shape[0]), histories[key].get("min"), color=f"C{i}", linestyle="--")
    # plt.plot(range(histories[key]["max"].shape[0]), histories[key].get("max"), color=f"C{i}", linestyle="--")
    plt.fill_between(range(histories[key]["mean"].shape[0]), histories[key].get("mean") - histories[key].get("std"), histories[key].get("mean") + histories[key].get("std"), color=f"C{i}", alpha=0.20, label=key)

plt.legend(loc="upper right")
plt.suptitle("suptitle")
plt.title("title", fontsize=8)
plt.xlabel("Epoch")
plt.ylabel("Root Mean Square Error")
plt.savefig(f"{resultroot}/training.png")
plt.close()


xs = []
ys = []

plt.figure(figsize=(6,4))

for key in reports.keys():
    Q = int(re.findall("([0-9]*)Q", key)[0])
    R = int(re.findall("([0-9]*)R", key)[0])
    xs.extend([R for _ in reports[key]["means"]])
    ys.extend(reports[key]["means"])
    plt.scatter([R for _ in reports[key]["means"]], reports[key]["means"])

res = stats.linregress(xs, ys)

axpt0 = (min(xs), min(xs) * res.slope + res.intercept)
axpt1 = (max(xs), max(xs) * res.slope + res.intercept)
plt.axline(axpt0, axpt1, linestyle="--", color="red")
plt.axline(axpt0, axpt1, linestyle="--", color="red")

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

plt.plot(x_fit, y_lo, linestyle="-.", color="red")
plt.plot(x_fit, y_hi, linestyle="-.", color="red")


print(f"Calculated Slope: {res.slope:.4E}")
print(f"Standard Error of Slope (s_m): {res.stderr:.4E}")

plt.savefig(f"{resultroot}/testing.png")
plt.close()
