import matplotlib.pyplot as plt
import numpy as np


def qonet_branch_dof(N, R, classical:int=0):
    """N is discretization, R is # of trainable blocks"""
    assert np.all(classical < R)
    return 2*N*R + classical * (N**2 + N)


def qonet_trunk_dof(N, R):
    """N is discretization, R is # of trainable blocks"""
    return 2*N*R


def don_branch_dof(N, L):
    return (N**2 + N) * L


def don_trunk_dof(N, L):
    return (N**2 + N) * (L - 1) + N + N  # 1 to N input layer and bias


def plot_vary_depth(N, R_arr=np.array(range(2,8))):
    L_arr = R_arr - 1

    qonet_dofs = qonet_branch_dof(N, R_arr) + qonet_trunk_dof(N, R_arr)
    qonet_dofs_1pre = qonet_branch_dof(N, R_arr, 1) + qonet_trunk_dof(N, R_arr)
    qonet_dofs_vpre = qonet_branch_dof(N, R_arr, L_arr) + qonet_trunk_dof(N, R_arr)

    don_dofs = don_branch_dof(N, R_arr) + don_trunk_dof(N, R_arr)

    plt.figure(figsize=(7,5))
    plt.plot(R_arr, qonet_dofs, label="QONet")
    plt.plot(R_arr, qonet_dofs_1pre, label="QONet (shared preprocessing parameters)")
    plt.plot(R_arr, qonet_dofs_vpre, label="QONet (unique preprocessing parameters)")
    plt.plot(R_arr, don_dofs, label="DeepONet")
    plt.legend()
    plt.xlabel("R (Number of Trainable Blocks or Hidden Layers)")
    plt.ylabel("Degrees of Freedom")
    plt.suptitle("Parameter Count as Depth Varies")
    plt.title(f"Functions are discretized on {N} grid points", fontsize=9)
    plt.savefig(f"param_comparison_{N}_vary_depth.png")
    plt.close()

    breakpoint()


def plot_dof_both_vary(N_arr=np.array(range(9, 22))):
    R_arr = N_arr // 2 + 1
    L_arr = R_arr - 1  # 1 less encoding block than trainable

    qonet_dofs = qonet_branch_dof(N_arr, R_arr) + qonet_trunk_dof(N_arr, R_arr)
    qonet_dofs_1pre = qonet_branch_dof(N_arr, R_arr, 1) + qonet_trunk_dof(N_arr, R_arr)
    qonet_dofs_wpre = qonet_branch_dof(N_arr, R_arr, L_arr) + qonet_trunk_dof(N_arr, R_arr)

    don_dofs = don_branch_dof(N_arr, R_arr) + don_trunk_dof(N_arr, R_arr)

    plt.figure(figsize=(7,5))
    plt.plot(N_arr, qonet_dofs, label="QOnet")
    plt.plot(N_arr, qonet_dofs_1pre, label="QOnet (shared preprocessing parameters)")
    plt.plot(N_arr, qonet_dofs_wpre, label="QOnet (unique preprocessing parameters)")
    plt.plot(N_arr, don_dofs, label="DeepONet")
    plt.legend()
    plt.xlabel("N")
    plt.ylabel("Degrees of Freedom")
    plt.suptitle("Total Parameter Count, QONet vs DeepONet")
    plt.title("R (number of layers) is N//2+1", fontsize=9)
    plt.savefig("param_comparison_burgers.png")
    plt.close()


if __name__ == "__main__":
    plot_vary_depth(8)
    plot_vary_depth(11)
    plot_dof_both_vary()
    
