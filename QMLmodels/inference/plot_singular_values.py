import matplotlib.pyplot as plt


def plot_singular_values_ad():
    csvfilenames = {
            "8Q_2R": "singularvalues_ad_8Q_2R.csv",
            "8Q_3R": "singularvalues_ad_8Q_3R.csv",
            "8Q_4R": "singularvalues_ad_8Q_4R.csv",
            "8Q_5R": "singularvalues_ad_8Q_5R.csv",
            "8Q_6R": "singularvalues_ad_8Q_6R.csv",
        }
    csvfiles = dict.fromkeys(csvfilenames.keys())
    for trial, filename in csvfilenames.items():
        with open(filename, "r") as f:
            csvfiles[trial] = [float(x) for x in f.readline().strip().strip(",").split(",")]

    plt.figure()
    for trial in csvfiles.keys():
        plt.plot(csvfiles[trial], marker="o", label=trial)
    plt.legend()
    plt.title("Singular Values of Trunk Basis Functions, Anti-Derivative Operator")
    plt.xlabel("Singular Value")
    plt.ylabel("Value")
    plt.savefig("singularvalues_ad.png")
    plt.close()

    return csvfiles


def plot_singular_values_heat():
    csvfilenames = {
            "11Q_2R": "singularvalues_heat_11Q_2R.csv",
            "11Q_3R": "singularvalues_heat_11Q_3R.csv",
            "11Q_4R": "singularvalues_heat_11Q_4R.csv",
            "11Q_5R": "singularvalues_heat_11Q_5R.csv",
            "11Q_6R": "singularvalues_heat_11Q_6R.csv",
            "11Q_6R": "singularvalues_heat_11Q_7R.csv",
        }
    csvfiles = dict.fromkeys(csvfilenames.keys())
    for trial, filename in csvfilenames.items():
        with open(filename, "r") as f:
            csvfiles[trial] = [float(x) for x in f.readline().strip().strip(",").split(",")]

    plt.figure()
    for trial in csvfiles.keys():
        plt.plot(csvfiles[trial], marker="o", label=trial)
    plt.legend()
    plt.title("Singular Values of Trunk Basis Functions, Diffusion Operator")
    plt.xlabel("Singular Value")
    plt.ylabel("Value")
    plt.savefig("singularvalues_heat.png")
    plt.close()

    return csvfiles


def plot_singular_values_dr():
    csvfilenames = {
            "11Q_2R": "singularvalues_dr_11Q_2R.csv",
            "11Q_3R": "singularvalues_dr_11Q_3R.csv",
            "11Q_4R": "singularvalues_dr_11Q_4R.csv",
            "11Q_5R": "singularvalues_dr_11Q_5R.csv",
            "11Q_6R": "singularvalues_dr_11Q_6R.csv",
            "11Q_6R": "singularvalues_dr_11Q_7R.csv",
        }
    csvfiles = dict.fromkeys(csvfilenames.keys())
    for trial, filename in csvfilenames.items():
        with open(filename, "r") as f:
            csvfiles[trial] = [float(x) for x in f.readline().strip().strip(",").split(",")]

    plt.figure()
    for trial in csvfiles.keys():
        plt.plot(csvfiles[trial], marker="o", label=trial)
    plt.legend()
    plt.title("Singular Values of Trunk Basis Functions, Diffusion-Reaction Operator")
    plt.xlabel("Singular Value")
    plt.ylabel("Value")
    plt.savefig("singularvalues_dr.png")
    plt.close()

    return csvfiles


def plot_singular_values_burgers():
    csvfilenames = {
            "9Q_5R": "singularvalues_burgers_9.csv",
            "11Q_6R": "singularvalues_burgers_11.csv",
            "13Q_7R": "singularvalues_burgers_13.csv",
            "15Q_8R": "singularvalues_burgers_15.csv",
        }
    csvfiles = dict.fromkeys(csvfilenames.keys())
    for trial, filename in csvfilenames.items():
        with open(filename, "r") as f:
            csvfiles[trial] = [float(x) for x in f.readline().strip().strip(",").split(",")]

    plt.figure()
    for trial in csvfiles.keys():
        plt.plot(csvfiles[trial], marker="o", label=trial)
    plt.legend()
    plt.title("Singular Values of Trunk Basis Functions, Non-Linear Convection-Diffusion Operator")
    plt.xlabel("Singular Value")
    plt.ylabel("Value")
    plt.savefig("singularvalues_burgers.png")
    plt.close()

    return csvfiles


def make_big_plot(adcsvs, heatcsvs, drcsvs, burgerscsvs):
    fig, axes = plt.subplots(2, 2, figsize=(9,7))

    for trial in adcsvs.keys():
        axes[0, 0].plot(adcsvs[trial], marker="o", label=trial)
    axes[0, 0].set_title("Anti-Derivative Operator", fontsize=9)
    axes[0, 0].legend()
    for trial in heatcsvs.keys():
        axes[0, 1].plot(heatcsvs[trial], marker="o", label=trial)
    axes[0, 1].set_title("Diffusion Operator", fontsize=9)
    axes[0, 1].legend()
    for trial in drcsvs.keys():
        axes[1, 0].plot(drcsvs[trial], marker="o", label=trial)
    axes[1, 0].set_title("Diffusion-Reaction Operator", fontsize=9)
    axes[1, 0].legend()
    for trial in burgerscsvs.keys():
        axes[1, 1].plot(burgerscsvs[trial], marker="o", label=trial)
    axes[1, 1].set_title("Non-Linear Convection-Diffusion Operator", fontsize=9)
    axes[1, 1].legend()
    
    fig.suptitle("Singular Values of Trunk Basis Functions")
    plt.tight_layout()
    plt.savefig("big_plot_singular_values.png")
    plt.close()


if __name__ == "__main__":
    make_big_plot(
        plot_singular_values_ad(),
        plot_singular_values_heat(),
        plot_singular_values_dr(),
        plot_singular_values_burgers()
        )

