# this file importing is super hacky.
# i should fix it by making this a library/package.
# thats a later problem!
import os
import sys
# go up a level to import QONet resources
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

resultdir = "results/AD"
resultdirs = [x for x in os.listdir(resultdir) if os.path.isdir(os.path.join(resultdir, x))]

breakpoint()

dev = qml.device("default.qubit", wires=NQUBITS)

# define circuit
@qml.qnode(dev, interface="jax", diff_method="backprop")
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


def QONet(params, branch_input, trunk_input):
    """Parametrized Quantum Operator Circuit
    Args:
        params (dict): fields are "branch" "trunk" "bias"
        branch_input (array):
        trunk_input (array):
    """
    # call branch circuit
    branch_output = qnn(params["branch"], branch_input)
    # call trunk circuit - need to preprocess scalar into array? With JAX OOB behavior, this should just write the same value across the entire feature map
    trunk_output = qnn(params["trunk"], trunk_input)
    # trunk_output = qnn(params["trunk"], [trunk_input for _ in range(NQUBITS)])
    # compute and return inner product
    return jnp.dot(jnp.array(branch_output).ravel(), jnp.array(trunk_output).ravel()) + params["bias"]  # ravel seems janky but prevents vmap from destroying trunk output dimension