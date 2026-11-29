import matplotlib.pyplot as plt
import numpy as np
import os
import re


def read_loss_history(fpath:str="loss_history.txt"):
    file_contents = np.loadtxt(fpath, skiprows=1, delimiter=",")
    return file_contents[:,0]


def plot_err_vs_depth_ad():
    target_dirs = [
        # "AD_8_1_results",
        # "AD_8_2_results",
        "AD_8_3_results",
        "AD_8_4_results",
        "AD_8_5_results",
        "AD_8_6_results",
    ]

    target_dirs_quantum = [
        # "../QMLmodels/QNNNET_AD_8Q_2R_results",
        "../QMLmodels/QNNNET_AD_8Q_3R_results",
        "../QMLmodels/QNNNET_AD_8Q_4R_results",
        "../QMLmodels/QNNNET_AD_8Q_5R_results",
        "../QMLmodels/QNNNET_AD_8Q_6R_results",
    ]

    labels = [re.findall(r"[0-9]+_[0-9]", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))

    labels_quantum = [re.findall(r"[0-9]+Q_[0-9]R", x)[0] for x in target_dirs_quantum]
    labels_quantum = [", ".join(x.split("_")) for x in labels_quantum]
    losses_quantum = dict.fromkeys(labels_quantum)
    for dir, label in zip(target_dirs_quantum, labels_quantum):
        losses_quantum[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    all_losses_quantum = 0
    for label in losses_quantum.keys():
        if isinstance(all_losses_quantum, int):
            all_losses_quantum = losses_quantum[label]
        else:
            all_losses_quantum = np.vstack((all_losses_quantum, losses_quantum[label]))
    max_loss_quantum = all_losses_quantum.max(axis=0)
    min_loss_quantum = all_losses_quantum.min(axis=0)

    plt.figure(figsize=(6,4))
    for label in losses.keys():
        plt.semilogy(losses[label], label=label)
    plt.fill_between(range(all_losses_quantum.shape[-1]), max_loss_quantum, min_loss_quantum, color="cyan", alpha=0.25, label="QONet")
    plt.legend(loc="upper right")
    plt.suptitle("Training Loss, Anti-Derivative Operator (Classical DeepONet)")
    plt.title("Neural Network (N, D) has N grid points and D network depth", fontsize=8)
    plt.xlabel("Epoch")
    plt.ylabel("Root Mean Square Error")
    plt.savefig("loss_vs_depth_ad.png")
    plt.close()


def plot_err_vs_depth_heat():
    target_dirs = [
        # "HEAT_11_2_results",
        # "HEAT_11_3_results",
        "HEAT_11_4_results",
        "HEAT_11_5_results",
        "HEAT_11_6_results",
        "HEAT_11_7_results",
    ]
    target_dirs_quantum = [
        # "../QMLmodels/QNNNET_HEAT_11Q_2R_results",
        # "../QMLmodels/QNNNET_HEAT_11Q_3R_results",
        "../QMLmodels/QNNNET_HEAT_11Q_4R_results",
        "../QMLmodels/QNNNET_HEAT_11Q_5R_results",
        "../QMLmodels/QNNNET_HEAT_11Q_6R_results",
        "../QMLmodels/QNNNET_HEAT_11Q_7R_results",
    ]

    labels = [re.findall(r"[0-9]+_[0-9]", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))

    labels_quantum = [re.findall(r"[0-9]+Q_[0-9]R", x)[0] for x in target_dirs_quantum]
    labels_quantum = [", ".join(x.split("_")) for x in labels_quantum]
    losses_quantum = dict.fromkeys(labels_quantum)
    for dir, label in zip(target_dirs_quantum, labels_quantum):
        losses_quantum[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    all_losses_quantum = 0
    for label in losses_quantum.keys():
        if isinstance(all_losses_quantum, int):
            all_losses_quantum = losses_quantum[label]
        else:
            all_losses_quantum = np.vstack((all_losses_quantum, losses_quantum[label]))
    max_loss_quantum = all_losses_quantum.max(axis=0)
    min_loss_quantum = all_losses_quantum.min(axis=0)

    plt.figure(figsize=(6,4))
    for label in losses.keys():
        plt.semilogy(losses[label], label=label)
    plt.fill_between(range(all_losses_quantum.shape[-1]), max_loss_quantum, min_loss_quantum, color="cyan", alpha=0.25, label="QONet")
    plt.legend(loc="upper right")
    plt.suptitle("Training Loss, Diffusion Operator (Classical DeepONet)")
    plt.title("Neural Network (N, D) has N grid points and D network depth", fontsize=8)
    plt.xlabel("Epoch")
    plt.ylabel("Root Mean Square Error")
    plt.savefig("loss_vs_depth_heat.png")
    plt.close()


def plot_err_vs_depth_dr():
    target_dirs = [
        # "DIFFUSIONREACTION_11_2_results",
        # "DIFFUSIONREACTION_11_3_results",
        "DIFFUSIONREACTION_11_4_results",
        "DIFFUSIONREACTION_11_5_results",
        "DIFFUSIONREACTION_11_6_results",
        "DIFFUSIONREACTION_11_7_results",
    ]
    target_dirs_quantum = [
        # "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_2R_results",
        # "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_3R_results",
        "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_4R_results",
        "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_5R_results",
        "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_6R_results",
        "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_7R_results",
    ]

    labels = [re.findall(r"[0-9]+_[0-9]", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))

    labels_quantum = [re.findall(r"[0-9]+Q_[0-9]R", x)[0] for x in target_dirs_quantum]
    labels_quantum = [", ".join(x.split("_")) for x in labels_quantum]
    losses_quantum = dict.fromkeys(labels_quantum)
    for dir, label in zip(target_dirs_quantum, labels_quantum):
        losses_quantum[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    all_losses_quantum = 0
    for label in losses_quantum.keys():
        if isinstance(all_losses_quantum, int):
            all_losses_quantum = losses_quantum[label]
        else:
            all_losses_quantum = np.vstack((all_losses_quantum, losses_quantum[label]))
    max_loss_quantum = all_losses_quantum.max(axis=0)
    min_loss_quantum = all_losses_quantum.min(axis=0)

    plt.figure(figsize=(6,4))
    for label in losses.keys():
        plt.semilogy(losses[label], label=label)
    plt.fill_between(range(all_losses_quantum.shape[-1]), max_loss_quantum, min_loss_quantum, color="cyan", alpha=0.25, label="QONet")
    plt.legend(loc="upper right")
    plt.suptitle("Training Loss, Diffusion-Reaction Operator (Classical DeepONet)")
    plt.title("Neural Network (N, D) has N grid points and D network depth", fontsize=8)
    plt.xlabel("Epoch")
    plt.ylabel("Root Mean Square Error")
    plt.savefig("loss_vs_depth_dr.png")
    plt.close()


def plot_err_vs_depth_burgers():
    target_dirs = [
        # "BURGERS_9_3_results",
        # "BURGERS_9_4_results",
        "BURGERS_9_5_results",
        # "BURGERS_11_3_results",
        # "BURGERS_11_5_results",
        "BURGERS_11_6_results",
        # "BURGERS_13_3_results",
        # "BURGERS_13_6_results",
        "BURGERS_13_7_results",
        # "BURGERS_15_3_results",
        # "BURGERS_15_7_results",
        "BURGERS_15_8_results",
    ]
    target_dirs_quantum = [
        "../QMLmodels/QNNNET_BURGERS_9_results",
        "../QMLmodels/QNNNET_BURGERS_11_results",
        "../QMLmodels/QNNNET_BURGERS_13_results",
        "../QMLmodels/QNNNET_BURGERS_15_results",
    ]

    labels = [re.findall(r"[0-9]+_[0-9]", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))

    labels_quantum = [re.findall(r"[0-9]+", x)[0] for x in target_dirs_quantum]
    #labels_quantum = [", ".join(x.split("_")) for x in labels_quantum]
    losses_quantum = dict.fromkeys(labels_quantum)
    for dir, label in zip(target_dirs_quantum, labels_quantum):
        losses_quantum[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    all_losses_quantum = 0
    for label in losses_quantum.keys():
        if isinstance(all_losses_quantum, int):
            all_losses_quantum = losses_quantum[label]
        else:
            all_losses_quantum = np.vstack((all_losses_quantum, losses_quantum[label]))
    max_loss_quantum = all_losses_quantum.max(axis=0)
    min_loss_quantum = all_losses_quantum.min(axis=0)

    plt.figure(figsize=(6,4))
    for label in losses.keys():
        plt.semilogy(losses[label], label=label)
    plt.fill_between(range(all_losses_quantum.shape[-1]), max_loss_quantum, min_loss_quantum, color="cyan", alpha=0.25, label="QONet")
    plt.legend(loc="upper right")
    plt.suptitle("Training Loss, Burgers' Equation Operator (Classical DeepONet)")
    plt.title("Neural Network (N, D) has N grid points and D network depth", fontsize=8)
    plt.savefig("loss_vs_depth_burger.png")
    plt.close()


def plot_panel():
    fig, axes = plt.subplots(2,2,figsize=(8,8))
    fig.suptitle("Classical DeepONet vs QONet")
    fig.text(0.5, 0.96, "Neural Network (N, D) has N grid points and D network depth",
         ha='center', va='top', fontsize=8)

    # Anti-Derivative
    target_dirs = [
        # "AD_8_1_results",
        # "AD_8_2_results",
        "AD_8_3_results",
        "AD_8_4_results",
        "AD_8_5_results",
        "AD_8_6_results",
    ]

    target_dirs_quantum = [
        # "../QMLmodels/QNNNET_AD_8Q_2R_results",
        "../QMLmodels/QNNNET_AD_8Q_3R_results",
        "../QMLmodels/QNNNET_AD_8Q_4R_results",
        "../QMLmodels/QNNNET_AD_8Q_5R_results",
        "../QMLmodels/QNNNET_AD_8Q_6R_results",
    ]

    labels = [re.findall(r"[0-9]+_[0-9]", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))

    labels_quantum = [re.findall(r"[0-9]+Q_[0-9]R", x)[0] for x in target_dirs_quantum]
    labels_quantum = [", ".join(x.split("_")) for x in labels_quantum]
    losses_quantum = dict.fromkeys(labels_quantum)
    for dir, label in zip(target_dirs_quantum, labels_quantum):
        losses_quantum[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    all_losses_quantum = 0
    for label in losses_quantum.keys():
        if isinstance(all_losses_quantum, int):
            all_losses_quantum = losses_quantum[label]
        else:
            all_losses_quantum = np.vstack((all_losses_quantum, losses_quantum[label]))
    max_loss_quantum = all_losses_quantum.max(axis=0)
    min_loss_quantum = all_losses_quantum.min(axis=0)

    for label in losses.keys():
        axes[0,0].semilogy(losses[label], label=label)
    axes[0,0].fill_between(range(all_losses_quantum.shape[-1]), max_loss_quantum, min_loss_quantum, color="cyan", alpha=0.25, label="QONet")
    axes[0,0].legend(loc="upper right", fontsize=8)
    axes[0,0].set_title("Anti-Derivative", fontsize=9)
    #axes[0,0].set_xlabel("Epoch", fontsize=9)
    axes[0,0].set_ylabel("Root Mean Square Error", fontsize=9)


    target_dirs = [
        # "HEAT_11_2_results",
        # "HEAT_11_3_results",
        "HEAT_11_4_results",
        "HEAT_11_5_results",
        "HEAT_11_6_results",
        "HEAT_11_7_results",
    ]
    target_dirs_quantum = [
        # "../QMLmodels/QNNNET_HEAT_11Q_2R_results",
        # "../QMLmodels/QNNNET_HEAT_11Q_3R_results",
        "../QMLmodels/QNNNET_HEAT_11Q_4R_results",
        "../QMLmodels/QNNNET_HEAT_11Q_5R_results",
        "../QMLmodels/QNNNET_HEAT_11Q_6R_results",
        "../QMLmodels/QNNNET_HEAT_11Q_7R_results",
    ]

    labels = [re.findall(r"[0-9]+_[0-9]", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))

    labels_quantum = [re.findall(r"[0-9]+Q_[0-9]R", x)[0] for x in target_dirs_quantum]
    labels_quantum = [", ".join(x.split("_")) for x in labels_quantum]
    losses_quantum = dict.fromkeys(labels_quantum)
    for dir, label in zip(target_dirs_quantum, labels_quantum):
        losses_quantum[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    all_losses_quantum = 0
    for label in losses_quantum.keys():
        if isinstance(all_losses_quantum, int):
            all_losses_quantum = losses_quantum[label]
        else:
            all_losses_quantum = np.vstack((all_losses_quantum, losses_quantum[label]))
    max_loss_quantum = all_losses_quantum.max(axis=0)
    min_loss_quantum = all_losses_quantum.min(axis=0)

    for label in losses.keys():
        axes[0,1].semilogy(losses[label], label=label)
    axes[0,1].fill_between(range(all_losses_quantum.shape[-1]), max_loss_quantum, min_loss_quantum, color="cyan", alpha=0.25, label="QONet")
    axes[0,1].legend(loc="upper right", fontsize=8)
    axes[0,1].set_title("Diffusion", fontsize=9)
    #axes[0,1].set_xlabel("Epoch", fontsize=9)
    #axes[0,1].set_ylabel("Root Mean Square Error", fontsize=9)


    target_dirs = [
        # "DIFFUSIONREACTION_11_2_results",
        # "DIFFUSIONREACTION_11_3_results",
        "DIFFUSIONREACTION_11_4_results",
        "DIFFUSIONREACTION_11_5_results",
        "DIFFUSIONREACTION_11_6_results",
        "DIFFUSIONREACTION_11_7_results",
    ]
    target_dirs_quantum = [
        # "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_2R_results",
        # "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_3R_results",
        "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_4R_results",
        "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_5R_results",
        "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_6R_results",
        "../QMLmodels/QNNNET_DIFFUSIONREACTION_11Q_7R_results",
    ]

    labels = [re.findall(r"[0-9]+_[0-9]", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))

    labels_quantum = [re.findall(r"[0-9]+Q_[0-9]R", x)[0] for x in target_dirs_quantum]
    labels_quantum = [", ".join(x.split("_")) for x in labels_quantum]
    losses_quantum = dict.fromkeys(labels_quantum)
    for dir, label in zip(target_dirs_quantum, labels_quantum):
        losses_quantum[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    all_losses_quantum = 0
    for label in losses_quantum.keys():
        if isinstance(all_losses_quantum, int):
            all_losses_quantum = losses_quantum[label]
        else:
            all_losses_quantum = np.vstack((all_losses_quantum, losses_quantum[label]))
    max_loss_quantum = all_losses_quantum.max(axis=0)
    min_loss_quantum = all_losses_quantum.min(axis=0)

    for label in losses.keys():
        axes[1,0].semilogy(losses[label], label=label)
    axes[1,0].fill_between(range(all_losses_quantum.shape[-1]), max_loss_quantum, min_loss_quantum, color="cyan", alpha=0.25, label="QONet")
    axes[1,0].legend(loc="upper right", fontsize=8)
    axes[1,0].set_title("Diffusion-Reaction", fontsize=9)
    axes[1,0].set_xlabel("Epoch", fontsize=9)
    axes[1,0].set_ylabel("Root Mean Square Error", fontsize=9)


    target_dirs = [
        # "BURGERS_9_3_results",
        # "BURGERS_9_4_results",
        "BURGERS_9_5_results",
        # "BURGERS_11_3_results",
        # "BURGERS_11_5_results",
        "BURGERS_11_6_results",
        # "BURGERS_13_3_results",
        # "BURGERS_13_6_results",
        "BURGERS_13_7_results",
        # "BURGERS_15_3_results",
        # "BURGERS_15_7_results",
        "BURGERS_15_8_results",
    ]
    target_dirs_quantum = [
        "../QMLmodels/QNNNET_BURGERS_9_results",
        "../QMLmodels/QNNNET_BURGERS_11_results",
        "../QMLmodels/QNNNET_BURGERS_13_results",
        "../QMLmodels/QNNNET_BURGERS_15_results",
    ]

    labels = [re.findall(r"[0-9]+_[0-9]", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))

    labels_quantum = [re.findall(r"[0-9]+", x)[0] for x in target_dirs_quantum]
    #labels_quantum = [", ".join(x.split("_")) for x in labels_quantum]
    losses_quantum = dict.fromkeys(labels_quantum)
    for dir, label in zip(target_dirs_quantum, labels_quantum):
        losses_quantum[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    all_losses_quantum = 0
    for label in losses_quantum.keys():
        if isinstance(all_losses_quantum, int):
            all_losses_quantum = losses_quantum[label]
        else:
            all_losses_quantum = np.vstack((all_losses_quantum, losses_quantum[label]))
    max_loss_quantum = all_losses_quantum.max(axis=0)
    min_loss_quantum = all_losses_quantum.min(axis=0)

    for label in losses.keys():
        axes[1,1].semilogy(losses[label], label=label)
    axes[1,1].fill_between(range(all_losses_quantum.shape[-1]), max_loss_quantum, min_loss_quantum, color="cyan", alpha=0.25, label="QONet")
    axes[1,1].legend(loc="upper right", fontsize=8)
    axes[1,1].set_title("Burgers' Equation", fontsize=9)
    axes[1,1].set_xlabel("Epoch", fontsize=9)
    #axes[1,1].set_ylabel("Root Mean Square Error", fontsize=9)


    plt.tight_layout()
    plt.savefig("deeponet_panel.png")
    plt.close()


if __name__ == "__main__":
    #tmp = read_loss_history("QNNNET_HEAT_11_results/loss_history.txt")
    plot_err_vs_depth_ad()
    plot_err_vs_depth_heat()
    plot_err_vs_depth_dr()
    plot_err_vs_depth_burgers()
    plot_panel()
    #breakpoint()
