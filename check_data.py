import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import sys


# helper functions


def check_duplicates_numpy(data, name="dataset"):
    """Check for duplicate rows in a numpy array"""
    unique_rows = np.unique(data, axis=0)
    n_duplicates = len(data) - len(unique_rows)
    
    if n_duplicates > 0:
        print(f"{name}: Found {n_duplicates} duplicate rows")
        return True
    else:
        print(f"{name}: No duplicates found")
        return False


def check_data_leakage(train_data, test_data, label="set a and b", tol=1e-10):
    leaked_indices = []

    for i, test_sample in enumerate(test_data):
        distances = np.linalg.norm(train_data - test_sample, axis=1)
        if np.any(distances < tol):
            leaked_indices.append(i)
    
    if leaked_indices:
        print(f"{len(leaked_indices)} possible data leakage between {label}.")
    else:
        print("no leak")
    return leaked_indices


# asdfasdfasdfasdfasdf


def check_antiderivative():
    os.chdir("antiderivative_data")
    sys.path.append(os.getcwd())
    from load_antiderivative_data import load_antiderivative_data_deeponet

    (branch_inputs_train_dwn,
    branch_inputs_test_dwn,
    trunk_inputs_train_dwn,
    trunk_inputs_test_dwn,
    outputs_train_dwn,
    outputs_test_dwn) = load_antiderivative_data_deeponet(ngrid=8)

    os.chdir("..")

    print("AD CHECK")
    check_duplicates_numpy(branch_inputs_train_dwn, "branch train")
    check_duplicates_numpy(branch_inputs_test_dwn, "branch test")
    check_duplicates_numpy(outputs_train_dwn, "output train")
    check_duplicates_numpy(outputs_test_dwn, "output test")

    check_data_leakage(branch_inputs_train_dwn, branch_inputs_test_dwn, "branch train and branch test")
    check_data_leakage(branch_inputs_train_dwn, outputs_train_dwn, "branch train and output train")
    check_data_leakage(branch_inputs_train_dwn, outputs_test_dwn, "branch train and output test")
    check_data_leakage(branch_inputs_test_dwn, outputs_test_dwn, "branch test and output test")


def check_heat():
    os.chdir("heat_eqn_data")
    sys.path.append(os.getcwd())
    from load_heat_eqn_data import load_heat_eqn_data_deeponet

    (branch_inputs_train_dwn,
    branch_inputs_test_dwn,
    trunk_inputs_train_dwn,
    trunk_inputs_test_dwn,
    outputs_train_dwn,
    outputs_test_dwn) = load_heat_eqn_data_deeponet(ngrid=11)

    os.chdir("..")

    print("HEAT CHECK")
    check_duplicates_numpy(branch_inputs_train_dwn, "branch train")
    check_duplicates_numpy(branch_inputs_test_dwn, "branch test")
    check_duplicates_numpy(outputs_train_dwn, "output train")
    check_duplicates_numpy(outputs_test_dwn, "output test")

    check_data_leakage(branch_inputs_train_dwn, branch_inputs_test_dwn, "branch train and branch test")
    check_data_leakage(branch_inputs_train_dwn, outputs_train_dwn, "branch train and output train")
    check_data_leakage(branch_inputs_train_dwn, outputs_test_dwn, "branch train and output test")
    check_data_leakage(branch_inputs_test_dwn, outputs_test_dwn, "branch test and output test")


def check_dr():
    os.chdir("diffusion_reaction_data")
    sys.path.append(os.getcwd())
    from load_diffusion_reaction_data import load_heat_eqn_data_deeponet

    (branch_inputs_train_dwn,
    branch_inputs_test_dwn,
    trunk_inputs_train_dwn,
    trunk_inputs_test_dwn,
    outputs_train_dwn,
    outputs_test_dwn) = load_heat_eqn_data_deeponet(ngrid=11)

    os.chdir("..")

    print("DR CHECK")
    check_duplicates_numpy(branch_inputs_train_dwn, "branch train")
    check_duplicates_numpy(branch_inputs_test_dwn, "branch test")
    check_duplicates_numpy(outputs_train_dwn, "output train")
    check_duplicates_numpy(outputs_test_dwn, "output test")

    check_data_leakage(branch_inputs_train_dwn, branch_inputs_test_dwn, "branch train and branch test")
    check_data_leakage(branch_inputs_train_dwn, outputs_train_dwn, "branch train and output train")
    check_data_leakage(branch_inputs_train_dwn, outputs_test_dwn, "branch train and output test")
    check_data_leakage(branch_inputs_test_dwn, outputs_test_dwn, "branch test and output test")


def check_burger():
    os.chdir("burgers_data")
    sys.path.append(os.getcwd())
    from load_burgers_data import load_burgers_data_deeponet

    (branch_inputs_train_dwn,
    branch_inputs_test_dwn,
    trunk_inputs_train_dwn,
    trunk_inputs_test_dwn,
    outputs_train_dwn,
    outputs_test_dwn) = load_burgers_data_deeponet(NMESH=101)

    os.chdir("..")

    print("BURGER CHECK")

    print(branch_inputs_train_dwn.shape, outputs_train_dwn.shape, branch_inputs_test_dwn.shape, outputs_test_dwn.shape)

    plt.figure()
    plt.plot(trunk_inputs_test_dwn, branch_inputs_test_dwn[32])
    plt.plot(trunk_inputs_test_dwn, outputs_test_dwn[32])
    plt.savefig("burgersampleplot.png")
    plt.close()

    check_duplicates_numpy(branch_inputs_train_dwn, "branch train")
    check_duplicates_numpy(branch_inputs_test_dwn, "branch test")
    check_duplicates_numpy(outputs_train_dwn, "output train")
    check_duplicates_numpy(outputs_test_dwn, "output test")

    check_data_leakage(branch_inputs_train_dwn, branch_inputs_test_dwn, "branch train and branch test")
    check_data_leakage(branch_inputs_train_dwn, outputs_train_dwn, "branch train and output train")
    check_data_leakage(branch_inputs_train_dwn, outputs_test_dwn, "branch train and output test")
    check_data_leakage(branch_inputs_test_dwn, outputs_test_dwn, "branch test and output test")


def check_cdr():
    os.chdir("cdr_data")
    sys.path.append(os.getcwd())
    from load_cdr_data import load_cdr_data_deeponet

    (branch_inputs_train_dwn,
    branch_inputs_test_dwn,
    trunk_inputs_train_dwn,
    trunk_inputs_test_dwn,
    outputs_train_dwn,
    outputs_test_dwn) = load_cdr_data_deeponet(ngrid=11)

    os.chdir("..")

    print("CDR CHECK")
    check_duplicates_numpy(branch_inputs_train_dwn, "branch train")
    check_duplicates_numpy(branch_inputs_test_dwn, "branch test")
    check_duplicates_numpy(outputs_train_dwn, "output train")
    check_duplicates_numpy(outputs_test_dwn, "output test")

    check_data_leakage(branch_inputs_train_dwn, branch_inputs_test_dwn, "branch train and branch test")
    check_data_leakage(branch_inputs_train_dwn, outputs_train_dwn, "branch train and output train")
    check_data_leakage(branch_inputs_train_dwn, outputs_test_dwn, "branch train and output test")
    check_data_leakage(branch_inputs_test_dwn, outputs_test_dwn, "branch test and output test")


if __name__ == "__main__":
    check_antiderivative()
    print()
    check_heat()
    print()
    check_dr()
    print()
    check_burger() 
    print()
    check_cdr()

