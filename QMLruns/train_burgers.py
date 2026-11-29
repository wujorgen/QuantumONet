import argparse
from copy import deepcopy
from functools import partial
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.sharding import Mesh, PartitionSpec as P
import json
import matplotlib.pyplot as plt
import numpy as np
import optax
import os
import pennylane as qml
import sys
import sys
import time
from tqdm import tqdm, trange

from deeponet_dataloader import deeponet_dataloader
from ansatz import SU1Ansatz, SU2Ansatz, SU3Ansatz, SU1CRYAnsatz, CyclicAnsatz, RXXAnsatz, WhyNotCascade
from feature_map import AngleVectorEmbedding, AngleScalarEmbedding, SinusoidalPositionEmbedding, CosineScalarEmbedding, RZZ_FeatureMap, RZZ_Layer, ChebyshevFeatureMap
from param_init_range import calc_a

# jax.config.update('jax_enable_x64', True)

parser = argparse.ArgumentParser(prog="python train_burgers.py", usage="%(prog)s [options]")
parser.add_argument("-q", "--qubits", type=int, default=11, help="Number of qubits")
parser.add_argument("-l", "--layers", type=int, default=5, help="Number of trainable layers, or trainable blocks")
parser.add_argument("-s", "--seed", type=int, default=0, help="Random seed to use when initializing parameters")
parser.add_argument("-e", "--epochs", type=int, default=5000, help="Number of epochs to train for")
parser.add_argument("-a", "--alpha", type=float, default=5e-3, help="Learning rate")

args = parser.parse_args()
print(f"{args.qubits=}")
print(f"{args.layers=}")
print(f"{args.seed=}")
print(f"{args.epochs=}")
print(f"{args.alpha=}")

print("JAX devices:", jax.devices())
print("Device count:", jax.device_count())

diff_method = ["best", "adjoint", "backprop", "finite-diff"][2]
print("Diff method selected:", diff_method)

dev = qml.device("default.qubit", wires=args.qubits)


@qml.qnode(dev, interface="jax", diff_method=diff_method)
def qnn(params, x):
    """Data-reuploading VQC

    Args:
        params (list[array]): list of parameters for trainable blocks
        x (array):
    """
    for layer in range(len(params)-1):
        SU1Ansatz(params[layer], wires=range(args.qubits), entanglement_structure="triangle", entanglement_gate="X", last_layer=True)
        qml.Barrier()
        AngleVectorEmbedding(x, wires=range(args.qubits), rotation="Z", offset_and_invert=True)
        qml.Barrier()
    SU1Ansatz(params[-1], wires=range(args.qubits), entanglement_structure="triangle", entanglement_gate="X")
    return [qml.expval(qml.PauliZ(n)) for n in range(args.qubits)]


@qml.qnode(dev, interface="jax", diff_method=diff_method)
def qnn_wb(params, x, w, b, use_rzz:bool=False):
    """Data-reuploading VQC

    Args:
        params (list[array]): list of parameters for trainable blocks
        x (array): shape (n,)
        w (ndarray): shape (n,n)
        b (array): shape (n,)
    """
    for layer in range(len(params)-1):
        SU1Ansatz(params[layer], wires=range(args.qubits), entanglement_structure="triangle", entanglement_gate="X", last_layer=True)
        qml.Barrier()
        AngleVectorEmbedding(w[layer] @ x + b[layer], wires=range(args.qubits), rotation="Z", offset_and_invert=True)
        if use_rzz:
            RZZ_Layer(x, wires=range(args.qubits), mode="circular") 
        qml.Barrier()
    SU1Ansatz(params[-1], wires=range(args.qubits), entanglement_structure="triangle", entanglement_gate="X")
    return [qml.expval(qml.PauliZ(n)) for n in range(args.qubits)]


def QONet(params, branch_input, trunk_input):
    """Parametrized Quantum Operator Circuit
    Args:
        params (dict): fields are "branch" "trunk" "bias"
        branch_input (array):
        trunk_input (array):
    """
    # call branch circuit
    branch_output = qnn_wb(params["branch"], branch_input, params["branch_w"], params["branch_b"])
    # call trunk circuit - need to preprocess scalar into array? With JAX OOB behavior, this should just write the same value across the entire feature map
    trunk_output = qnn(params["trunk"], trunk_input)
    # compute and return inner product
    return jnp.dot(jnp.array(branch_output).ravel(), jnp.array(trunk_output).ravel()) + params["bias"]  # ravel seems janky but prevents vmap from destroying trunk output dimension


def normalized_l2_error(pred, ref):
    diff_norm = jnp.linalg.norm(pred - ref)
    ref_norm = jnp.linalg.norm(ref)
    return diff_norm / ref_norm


def rmse_error(pred, ref):
    mse = jnp.mean((pred - ref)**2)
    return jnp.sqrt(mse)


@jax.jit
def loss_fn(params, branch_in, trunk_in, y):
    y_hat = jax.vmap(
        jax.vmap(
            QONet, in_axes=(None, None, 0)
            ), 
        in_axes=(None, 0, None)
    )(params, branch_in, trunk_in)
    squared_errors = (y_hat - y) ** 2
    # sse = jnp.sum(squared_errors)
    rmse = jnp.sqrt(jnp.mean(squared_errors))
    return rmse


@jax.jit
def update_step(branch_input, trunk_input, target, params, opt_state):
    """Update step
    Args:
        branch_input ():
        trunk_input ():
        target ():
        params (dict[jax.numpy.ndarray]):
        opt_state (optax state):
    """
    loss_val, grads = jax.value_and_grad(loss_fn)(params, branch_input, trunk_input, target)
    updates, opt_state = opt.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss_val


def import_burgers_data(nqubits):
    MM = (nqubits - 1) * 10 + 1
    rootdir = os.getcwd()
    os.chdir("../burgers_data")
    sys.path.append(os.getcwd())
    from load_burgers_data import load_burgers_data_deeponet
    branch_inputs_train, branch_inputs_test, trunk_inputs_branch, trunk_inputs_query, outputs_train, outputs_test = load_burgers_data_deeponet(NMESH=MM)
    os.chdir(rootdir)
    return branch_inputs_train, branch_inputs_test, trunk_inputs_branch, trunk_inputs_query, outputs_train, outputs_test


if __name__ == "__main__":
    branch_inputs_train, branch_inputs_test, trunk_inputs_branch, trunk_inputs_query, outputs_train, outputs_test = import_burgers_data(args.qubits)

    branch_inputs_train = jnp.array(branch_inputs_train)
    branch_inputs_test = jnp.array(branch_inputs_test)
    trunk_inputs_branch = jnp.array(trunk_inputs_branch)
    trunk_inputs_query = jnp.array(trunk_inputs_query)
    outputs_train = jnp.array(outputs_train)
    outputs_test = jnp.array(outputs_test)

    # set output file locations
    resultdir = f"results/BURGERS/{args.qubits}Q_{args.layers}R_{args.seed}S"
    paramfile = f"{resultdir}/params.json"
    if not os.path.isdir(resultdir):
        os.makedirs(resultdir)

    # initialize parameters
    qnn_block_shape = (2, args.qubits)
    # qnn_block_shape = (2, args.qubits, 2)
    # qnn_block_shape = (2, args.qubits, 3)
    num_blocks = args.layers
    print(f"{qnn_block_shape=}, {num_blocks=}")

    a_val = calc_a(L=num_blocks)
    print(f"{a_val=}, {a_val*jnp.pi=}")

    master_key = jr.key(args.seed)
    key_list = jr.split(master_key, num_blocks * 2)
    params = {
        "branch": [jr.uniform(key, shape=qnn_block_shape, minval=-a_val*jnp.pi, maxval=a_val*jnp.pi, dtype=jnp.float32) for key in key_list[:num_blocks]],
        "trunk": [jr.uniform(key, shape=qnn_block_shape, minval=-a_val*jnp.pi, maxval=a_val*jnp.pi, dtype=jnp.float32) for key in key_list[num_blocks:]],
        "bias": jnp.array(0, dtype=jnp.float32),
        "branch_w": [jnp.eye(args.qubits, dtype=jnp.float32) for nb in range(num_blocks-1)],
        "branch_b": [jnp.zeros(shape=(args.qubits,), dtype=jnp.float32) for nb in range(num_blocks-1)],
    }

    def save_params():
        # json file can not handle non native python types?
        converted_params = dict.fromkeys(params.keys())
        for key in ["branch", "trunk", "branch_w", "branch_b"]:  # params.keys():  # hardcoding this bc it breaks on the bias term. whoops.
            converted_params[key] = [jarr.tolist() for jarr in params[key]]
        converted_params["bias"] = params["bias"].tolist()
        json.dump(converted_params, open(paramfile, "w"))
    
    def save_history(history, fname):
        with open(fname, "w") as f:
            f.write("mean, std\n")
            for epoch in history:
                tmp = []
                for lss in epoch:
                    tmp.append(jnp.linalg.norm(lss))
                f.write(f"{jnp.mean(jnp.array(tmp))}, {jnp.std(jnp.array(tmp))}\n")

    opt = optax.adam(learning_rate=args.alpha)
    opt_state = opt.init(params)

    loss_history = []

    # value_and_grad_function = jax.value_and_grad(loss_fn)

    print("Begin training loop...")
    for epoch in range(args.epochs):
        loss_history.append([])

        compile_start = time.perf_counter()
        for branch_input, trunk_input, target in deeponet_dataloader(branch_inputs_train, trunk_inputs_query, outputs_train, batchsize=-1, epoch=epoch):
            params, opt_state, loss_val = update_step(branch_input, trunk_input, target, params, opt_state)
            loss_history[epoch].append(loss_val)
        
        if epoch % 10 == 0:
            last_epoch_avg_loss = sum(loss_history[-1]) / len(loss_history[-1])
            print(f"End of epoch {epoch}, avg loss: {last_epoch_avg_loss:7.5f}")
            save_params()

        jax.block_until_ready(loss_val)
        if epoch == 0:
            print(f"First epoch: {time.perf_counter() - compile_start:.3f} s")
            steady_start = time.perf_counter()

    jax.block_until_ready(loss_val)
    print(f"Remaining epochs: {time.perf_counter() - steady_start:.3f} s")

    epoch_avg_loss = [sum(arr)/len(arr) for arr in loss_history]
    print("Last Epoch Loss:", epoch_avg_loss[-1])

    save_params()
    save_history(loss_history, f"{resultdir}/loss_history.txt")

    plt.figure()
    plt.semilogy(epoch_avg_loss)
    plt.grid()
    plt.ylabel("Training Loss")
    plt.xlabel("Epoch")
    plt.title("Training Loss vs Epoch")
    plt.savefig(f"{resultdir}/training_history.png")
    plt.close()    

    predictions_test = jax.vmap(
        jax.vmap(
            QONet, in_axes=(None, None, 0)
            ), 
        in_axes=(None, 0, None)
    )(params, branch_inputs_test, trunk_inputs_query)  

    errs = jax.vmap(rmse_error)(predictions_test, outputs_test)

    jnp.savez(f"{resultdir}/test_predictions.npz", predictions=predictions_test, errors=errs)

    with open(f"{resultdir}/test_report.txt", "w") as f:
        f.write(f"Mean RMSE over test set: {jnp.mean(errs)}\n")
        f.write(f"Standard Deviation of RMSE over test set: {jnp.std(errs)}\n")
        f.write(f"Median RMSE over test set: {jnp.median(errs)}\n")

    def viz(point):
        plt.figure()
        plt.plot(trunk_inputs_branch[:,0], branch_inputs_test[point, :], marker="o", label="INPUT")
        plt.plot(trunk_inputs_query[:,0], outputs_test[point, :], marker="+", label="TARGET")
        plt.plot(trunk_inputs_query[:,0], predictions_test[point, :], marker="+", label="PREDICTION")
        rmse = jnp.sqrt(jnp.mean((outputs_test[point, :] - predictions_test[point, :])**2))
        plt.title(f"Test Datapoint {point}, RMSE {rmse:.4f}")
        plt.legend()
        plt.grid()
        plt.savefig(f"{resultdir}/test_{point}.png")
        plt.close()

    viz(13)
    viz(32)
    viz(42)
    viz(57)
    viz(67)
    viz(99)
    viz(117)
    viz(161)
    viz(197)
    viz(222)
    viz(271)
    viz(333)
    viz(369)

    plt.figure()
    qml.draw_mpl(qnn_wb, style="pennylane", decimals=3)(params["branch"], branch_inputs_test[0,:], params["branch_w"], params["branch_b"])
    plt.savefig(f"{resultdir}/branch_circuit.png")
    plt.close()

    plt.figure()
    qml.draw_mpl(qnn, style="pennylane", decimals=3)(params["trunk"], [trunk_inputs_query[-1,0] for _ in range(args.qubits)])
    plt.savefig(f"{resultdir}/trunk_circuit.png")
    plt.close()

    print(qml.draw(qnn_wb, decimals=3)(params["branch"], branch_inputs_test[0,:], params["branch_w"], params["branch_b"]))
    print(qml.draw(qnn, decimals=3)(params["trunk"], [trunk_inputs_query[-1,0] for _ in range(args.qubits)]))
