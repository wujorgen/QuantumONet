import matplotlib.pyplot as plt
import numpy as np
import os
import re


def read_loss_history(fpath:str="loss_history.txt"):
    file_contents = np.loadtxt(fpath, skiprows=1, delimiter=",")
    return file_contents[:,0]


def plot_err_vs_depth_ad():
    target_dirs = [
        "AD_8_1_results",
        "AD_8_2_results",
        "AD_8_3_results",
        "AD_8_4_results",
    ]
    labels = [re.findall(r"[0-9]+_[0-9]", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    plt.figure(figsize=(6,4))
    for label in losses.keys():
        plt.semilogy(losses[label], label=label)
    plt.legend()
    plt.suptitle("Training Loss, Anti-Derivative Operator (Neural Networks)")
    plt.title("Neural Network comparison, where N, D is N grid points and D network depth", fontsize=8)
    plt.xlabel("Epoch")
    plt.ylabel("Root Mean Square Error")
    plt.savefig("loss_vs_depth_ad.png")
    plt.close()


def plot_err_vs_depth_heat():
    target_dirs = [
        "HEAT_11_1_11_results",
        "HEAT_11_2_11_results",
        "HEAT_11_2_30_results",
        "HEAT_11_3_11_results",
        "HEAT_11_3_30_results",
        "HEAT_11_4_11_results",
    ]
    labels = [re.findall(r"[0-9]+_[0-9]_[0-9]+", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    plt.figure(figsize=(6,4))
    for label in losses.keys():
        plt.semilogy(losses[label], label=label)
    plt.legend()
    plt.suptitle("Training Loss, Diffusion Operator (Neural Networks)")
    plt.title("Neural Network comparison, where N, D, W = N grid points, D network depth, W network width", fontsize=8)
    plt.xlabel("Epoch")
    plt.ylabel("Root Mean Square Error")
    plt.savefig("loss_vs_depth_heat.png")
    plt.close()


def plot_err_vs_depth_dr():
    target_dirs = [
        "QNNNET_DIFFUSIONREACTION_11Q_2R_results",
        "QNNNET_DIFFUSIONREACTION_11Q_3R_results",
        "QNNNET_DIFFUSIONREACTION_11Q_4R_results",
        "QNNNET_DIFFUSIONREACTION_11Q_5R_results",
        "QNNNET_DIFFUSIONREACTION_11Q_6R_results",
        "QNNNET_DIFFUSIONREACTION_11Q_7R_results",
    ]
    labels = [re.findall(r"[0-9]+Q_[0-9]R", x)[0] for x in target_dirs]
    labels = [", ".join(x.split("_")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    plt.figure(figsize=(6,4))
    for label in losses.keys():
        plt.semilogy(losses[label], label=label)
    plt.legend()
    plt.suptitle("Training Loss, Diffusion-Reaction Operator")
    plt.title("Q is number of qubits, R is number of trainable blocks", fontsize=8)
    plt.savefig("loss_vs_depth_dr.png")
    plt.close()


def plot_err_vs_qubits_burgers():
    target_dirs = [
        "QNNNET_BURGERS_9_results",
        "QNNNET_BURGERS_11_results",
        "QNNNET_BURGERS_13_results",
        "QNNNET_BURGERS_15_results",
    ]
    labels = [re.findall(r"[0-9]+", x)[0] for x in target_dirs]
    labels = [" ".join((x, "qubits")) for x in labels]
    losses = dict.fromkeys(labels)
    for dir, label in zip(target_dirs, labels):
        losses[label] = read_loss_history(os.path.join(dir, "loss_history.txt"))
    plt.figure(figsize=(6,4))
    for label in losses.keys():
        plt.semilogy(losses[label], label=label)
    plt.legend()
    plt.suptitle("Training Loss, Non-Linear Convection-Diffusion Operator")
    plt.title("Each circuit with Q qubits has Q//2+1 trainable blocks", fontsize=8)
    plt.savefig("loss_vs_qubits_burger.png")
    plt.close()


if __name__ == "__main__":
    #tmp = read_loss_history("QNNNET_HEAT_11_results/loss_history.txt")
    plot_err_vs_depth_ad()
    plot_err_vs_depth_heat()
    #plot_err_vs_qubits_burgers()
    breakpoint()
