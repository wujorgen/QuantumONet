# this file importing is super hacky.
# i should fix it by making this a library/package.
# thats a later problem!
import os
import sys
file_loc = os.path.dirname(os.path.abspath(__file__))
os.chdir("..")
sys.path.append(os.getcwd())
import pennylane as qml
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import matplotlib.pyplot as plt
import os
import sys
import sys
import json

from copy import deepcopy
from tqdm import tqdm, trange

# from deeponet_dataloader import deeponet_dataloader
from ansatz import SU1Ansatz, SU2Ansatz, SU3Ansatz, SU1CRYAnsatz, CyclicAnsatz, RXXAnsatz
from feature_map import AngleVectorEmbedding, SinusoidalPositionEmbedding, CosineScalarEmbedding, RZZ_FeatureMap, RZZ_Layer, ChebyshevFeatureMap


if len(sys.argv) >= 2:
    NQUBITS = int(sys.argv[1])
    assert NQUBITS in [9, 11, 13, 15], "wrong number of qubits L bozo"
    NREPEATS = int(NQUBITS // 2) + 1
else:
    print("invalid sys args")
    sys.exit(69)

dev = qml.device("default.qubit", wires=NQUBITS)


def import_burgers_data(nqubits):
    MM = (NQUBITS - 1) * 10 + 1
    rootdir = os.getcwd()
    os.chdir("../burgers_data")
    sys.path.append(os.getcwd())
    from load_burgers_data import load_burgers_data_deeponet
    branch_inputs_train, branch_inputs_test, trunk_inputs_branch, trunk_inputs_query, outputs_train, outputs_test = load_burgers_data_deeponet(NMESH=MM)
    os.chdir(rootdir)
    return branch_inputs_train, branch_inputs_test, trunk_inputs_branch, trunk_inputs_query, outputs_train, outputs_test


branch_inputs_train, branch_inputs_test, trunk_inputs_branch, trunk_inputs_query, outputs_train, outputs_test = import_burgers_data(NQUBITS)

TRIAL = f"QNNNET_BURGERS_{NQUBITS}_results/params.json"
rawparams = json.load(open(TRIAL))

# import data and load params before returning to original directory
os.chdir(file_loc)

# convert params from python types into jax
params = dict.fromkeys(rawparams.keys())
params["bias"] = jnp.array(rawparams["bias"], dtype=jnp.float32)
params["branch"] = jnp.array(rawparams["branch"], dtype=jnp.float32)
params["trunk"] = jnp.array(rawparams["trunk"], dtype=jnp.float32)
params["branch_b"] = []
params["branch_w"] = []

for biasvector in rawparams["branch_b"]:
    params["branch_b"].append(
            jnp.array(biasvector, dtype=jnp.float32)
    )
for weightmatrix in rawparams["branch_w"]:
    params["branch_w"].append(
            jnp.array(weightmatrix, dtype=jnp.float32)
    )


# define circuit
diff_method="backprop"

@qml.qnode(dev, interface="jax", diff_method=diff_method)
def qnn(params, x):
    """Data-reuploading VQC

    Args:
        params (list[array]): list of parameters for trainable blocks
        x (array):
    """
    for layer in range(len(params)-1):
        SU1Ansatz(params[layer], wires=range(NQUBITS), entanglement_structure="triangle", entanglement_gate="X", last_layer=True)
        qml.Barrier()
        AngleVectorEmbedding(x, wires=range(NQUBITS), rotation="Z", offset_and_invert=True)
        qml.Barrier()
    SU1Ansatz(params[-1], wires=range(NQUBITS), entanglement_structure="triangle", entanglement_gate="X")
    return [qml.expval(qml.PauliZ(n)) for n in range(NQUBITS)]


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
        SU1Ansatz(params[layer], wires=range(NQUBITS), entanglement_structure="triangle", entanglement_gate="X", last_layer=True)
        qml.Barrier()
        AngleVectorEmbedding(w[layer] @ x + b[layer], wires=range(NQUBITS), rotation="Z", offset_and_invert=True)
        if use_rzz:
           RZZ_Layer(x, wires=range(NQUBITS), mode="circular") 
        qml.Barrier()
    SU1Ansatz(params[-1], wires=range(NQUBITS), entanglement_structure="triangle", entanglement_gate="X")
    return [qml.expval(qml.PauliZ(n)) for n in range(NQUBITS)]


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



# evaluate and experiment

# plot learned basis functions of trunk
trunkbasis = jax.vmap(qnn, in_axes=(None, 0))(params["trunk"], trunk_inputs_query)
trunkbasis = jnp.array(trunkbasis, dtype=jnp.float32)  # indexed as (qubit, grid point)

print(trunkbasis)
print(qnn(params["trunk"], jnp.array([0])))

plt.figure()
for qubit in range(NQUBITS):
    plt.plot(trunk_inputs_query.reshape(-1), trunkbasis[qubit, :], label=f"Qubit {qubit}")
plt.legend()
plt.suptitle("Trunk Basis Functions, Non-Linear Convection-Diffusion Operator")
plt.title(f"{NQUBITS} qubits", fontsize=8)
plt.xlabel("x")
plt.ylabel("y")
plt.savefig(f"basis_plots/trunkbasis_burgers_{NQUBITS}.png")
plt.close()

# perform SVD of learned basis functions to check singular values -> store to csv for plotting
# do not center/scale the basis functions - here, we actually are interested in the absolute variations.
# maybe explained variance would be more relevant, but singular values should tell the story enough
U, S, Vh = jnp.linalg.svd(trunkbasis)

with open(f"singular_value_plots/singularvalues_burgers_{NQUBITS}.csv", "w") as f:
    for value in S:
        f.write(f"{value},")

# PLOT TRAINING LOSSES AND TEST PREDICTIONS

resultdir = "result_infer_burger"
if not os.path.isdir(resultdir):
    os.mkdir(resultdir)
subdir = f"burger_{NQUBITS}Q_{NREPEATS}R"
if not os.path.isdir(f"{resultdir}/{subdir}"):
    os.mkdir(f"{resultdir}/{subdir}")

predictions_test = jax.vmap(
    jax.vmap(
        QONet, in_axes=(None, None, 0)
        ), 
    in_axes=(None, 0, None)
)(params, branch_inputs_test, trunk_inputs_query)  

def viz(point):
    plt.figure(figsize=(5,4), dpi=800)
    plt.plot(trunk_inputs_branch[:,0], branch_inputs_test[point, :], marker="o", markersize=3, label="INPUT")
    plt.plot(trunk_inputs_query[:,0], outputs_test[point, :], marker="+", markersize=3, label="TARGET")
    plt.plot(trunk_inputs_query[:,0], predictions_test[point, :], marker="+", markersize=3, label="PREDICTION")
    rmse = jnp.sqrt(jnp.mean((outputs_test[point, :] - predictions_test[point, :])**2))
    plt.title(f"Test Datapoint {point}, RMSE {rmse:.4f}")
    plt.legend()
    plt.grid()
    plt.xlabel("x")
    plt.ylabel("u(x)")
    plt.tight_layout()
    plt.savefig(f"{resultdir}/{subdir}/test_{point}.png")
    plt.close()

viz(7)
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

# breakpoint()
