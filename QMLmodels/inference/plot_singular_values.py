import matplotlib.pyplot as plt


def plot_singular_values_ad():
    csvfilenames = {
            # "8Q, 2R": "singular_value_plots/singularvalues_ad_8Q_2R.csv",
            "8Q, 3R": "singular_value_plots/singularvalues_ad_8Q_3R.csv",
            "8Q, 4R": "singular_value_plots/singularvalues_ad_8Q_4R.csv",
            "8Q, 5R": "singular_value_plots/singularvalues_ad_8Q_5R.csv",
            "8Q, 6R": "singular_value_plots/singularvalues_ad_8Q_6R.csv",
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
    plt.savefig("singular_value_plots/singularvalues_ad.png")
    plt.close()

    return csvfiles


def plot_singular_values_heat():
    csvfilenames = {
            # "11Q, 2R": "singular_value_plots/singularvalues_heat_11Q_2R.csv",
            # "11Q, 3R": "singular_value_plots/singularvalues_heat_11Q_3R.csv",
            "11Q, 4R": "singular_value_plots/singularvalues_heat_11Q_4R.csv",
            "11Q, 5R": "singular_value_plots/singularvalues_heat_11Q_5R.csv",
            "11Q, 6R": "singular_value_plots/singularvalues_heat_11Q_6R.csv",
            "11Q, 7R": "singular_value_plots/singularvalues_heat_11Q_7R.csv",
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
    plt.savefig("singular_value_plots/singularvalues_heat.png")
    plt.close()

    return csvfiles


def plot_singular_values_dr():
    csvfilenames = {
            # "11Q, 2R": "singular_value_plots/singularvalues_dr_11Q_2R.csv",
            # "11Q, 3R": "singular_value_plots/singularvalues_dr_11Q_3R.csv",
            "11Q, 4R": "singular_value_plots/singularvalues_dr_11Q_4R.csv",
            "11Q, 5R": "singular_value_plots/singularvalues_dr_11Q_5R.csv",
            "11Q, 6R": "singular_value_plots/singularvalues_dr_11Q_6R.csv",
            "11Q, 7R": "singular_value_plots/singularvalues_dr_11Q_7R.csv",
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
    plt.savefig("singular_value_plots/singularvalues_dr.png")
    plt.close()

    return csvfiles


def plot_singular_values_burgers():
    csvfilenames = {
            "9Q, 5R": "singular_value_plots/singularvalues_burgers_9.csv",
            "11Q, 6R": "singular_value_plots/singularvalues_burgers_11.csv",
            "13Q, 7R": "singular_value_plots/singularvalues_burgers_13.csv",
            "15Q, 8R": "singular_value_plots/singularvalues_burgers_15.csv",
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
    plt.savefig("singular_value_plots/singularvalues_burgers.png")
    plt.close()

    return csvfiles


def make_big_plot(adcsvs, heatcsvs, drcsvs, burgerscsvs):
    fig, axes = plt.subplots(2, 2, figsize=(8,8))

    for trial in adcsvs.keys():
        axes[0, 0].plot(adcsvs[trial], marker="o", markersize=3, label=trial)
    axes[0, 0].set_title("Anti-Derivative Operator", fontsize=9)
    #axes[0, 0].set_xlabel(r"$\kappa$")
    axes[0, 0].set_ylabel(r"$\sigma_{\kappa}$")
    axes[0, 0].legend(fontsize=8)
    for trial in heatcsvs.keys():
        axes[0, 1].plot(heatcsvs[trial], marker="o", markersize=3, label=trial)
    axes[0, 1].set_title("Diffusion Operator", fontsize=9)
    #axes[0, 1].set_xlabel(r"$\kappa$")
    #axes[0, 1].set_ylabel(r"$\sigma_{\kappa}$")
    axes[0, 1].legend(fontsize=8)
    for trial in drcsvs.keys():
        axes[1, 0].plot(drcsvs[trial], marker="o", markersize=3, label=trial)
    axes[1, 0].set_title("Diffusion-Reaction Operator", fontsize=9)
    axes[1, 0].set_xlabel(r"$\kappa$")
    axes[1, 0].set_ylabel(r"$\sigma_{\kappa}$")
    axes[1, 0].legend(fontsize=8)
    for trial in burgerscsvs.keys():
        axes[1, 1].plot(burgerscsvs[trial], marker="o", markersize=3, label=trial)
    axes[1, 1].set_title("Non-Linear Convection-Diffusion Operator", fontsize=9)
    axes[1, 1].set_xlabel(r"$\kappa$")
    #axes[1, 1].set_ylabel(r"$\sigma_{\kappa}$")
    axes[1, 1].legend(fontsize=8)
    
    fig.suptitle("Singular Values of Trunk Basis Functions")
    plt.tight_layout()
    plt.savefig("singular_value_plots/big_plot_singular_values.png")
    plt.close()


def make_big_plot_semilogy(adcsvs, heatcsvs, drcsvs, burgerscsvs):
    fig, axes = plt.subplots(2, 2, figsize=(8,8))

    for trial in adcsvs.keys():
        axes[0, 0].semilogy(adcsvs[trial], marker="o", markersize=3, label=trial)
    axes[0, 0].set_title("Anti-Derivative Operator", fontsize=9)
    #axes[0, 0].set_xlabel(r"$\kappa$")
    axes[0, 0].set_ylabel(r"$\sigma_{\kappa}$")
    axes[0, 0].legend(fontsize=8)
    for trial in heatcsvs.keys():
        axes[0, 1].semilogy(heatcsvs[trial], marker="o", markersize=3, label=trial)
    axes[0, 1].set_title("Diffusion Operator", fontsize=9)
    #axes[0, 1].set_xlabel(r"$\kappa$")
    #axes[0, 1].set_ylabel(r"$\sigma_{\kappa}$")
    axes[0, 1].legend(fontsize=8)
    for trial in drcsvs.keys():
        axes[1, 0].semilogy(drcsvs[trial], marker="o", markersize=3, label=trial)
    axes[1, 0].set_title("Diffusion-Reaction Operator", fontsize=9)
    axes[1, 0].set_xlabel(r"$\kappa$")
    axes[1, 0].set_ylabel(r"$\sigma_{\kappa}$")
    axes[1, 0].legend(fontsize=8)
    for trial in burgerscsvs.keys():
        axes[1, 1].semilogy(burgerscsvs[trial], marker="o", markersize=3, label=trial)
    axes[1, 1].set_title("Non-Linear Convection-Diffusion Operator", fontsize=9)
    #axes[1, 1].set_xlabel(r"$\kappa$")
    axes[1, 1].set_ylabel(r"$\sigma_{\kappa}$")
    axes[1, 1].legend(fontsize=8)
    
    fig.suptitle("Singular Values of Trunk Basis Functions")
    plt.tight_layout()
    plt.savefig("singular_value_plots/big_plot_singular_values_semilogy.png")
    plt.close()


if __name__ == "__main__":
    make_big_plot(
        plot_singular_values_ad(),
        plot_singular_values_heat(),
        plot_singular_values_dr(),
        plot_singular_values_burgers()
        )

    make_big_plot_semilogy(
        plot_singular_values_ad(),
        plot_singular_values_heat(),
        plot_singular_values_dr(),
        plot_singular_values_burgers()
        )
