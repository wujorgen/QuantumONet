import jax.numpy as jnp

def load_heat_eqn_data_deeponet(nmesh:int=-1):
    # load data
    if nmesh > 0:
        mesh = jnp.load(f"heat_eqn_data/mesh_{nmesh}.npy")
        tmesh = jnp.load(f"heat_eqn_data/tmesh_{nmesh}.npy")
        solution_trajs = jnp.load(f"heat_eqn_data/solution_trajectories_{nmesh}.npy")
    else:
        mesh = jnp.load("heat_eqn_data/mesh.npy")
        tmesh = jnp.load("heat_eqn_data/tmesh.npy")
        solution_trajs = jnp.load("heat_eqn_data/solution_trajectories.npy")

    # TODO: nothing below here works yet 20250910 PM
    # X_scaled = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))  <- then x2 - 1 to scale between 0 and 1
    # X = X_scaled * (max - min) + min
    SOL_MAX = 4
    SOL_MIN = -4
    SOURCE_MAX = 4
    SOURCE_MIN = -4

    scaled_solutions = (solution_trajs - SOL_MIN) / (SOL_MAX - SOL_MIN) * 2 - 1
    #scaled_solutions.max().item(), scaled_solutions.min().item()

    dt = tmesh[1]
    tstep = 1.0
    jump = int(tstep / dt)

    nsamples = scaled_solutions.shape[0]

    branch_inputs_train = scaled_solutions[:nsamples//2, 0]
    branch_inputs_test = scaled_solutions[nsamples//2:, 0]
    trunk_inputs_train = mesh.reshape(-1,1)
    trunk_inputs_test = mesh.reshape(-1,1)
    outputs_train = scaled_solutions[:nsamples//2, jump]
    outputs_test = scaled_solutions[nsamples//2:, jump]

    DOWNSAMPLE=10
    branch_inputs_train_dwn = branch_inputs_train[:, ::DOWNSAMPLE]
    branch_inputs_test_dwn = branch_inputs_test[:, ::DOWNSAMPLE]
    trunk_inputs_train_dwn = trunk_inputs_train[::DOWNSAMPLE]
    trunk_inputs_test_dwn = trunk_inputs_test[::DOWNSAMPLE]
    outputs_train_dwn = outputs_train[:, ::DOWNSAMPLE]
    outputs_test_dwn = outputs_test[:, ::DOWNSAMPLE]

    return branch_inputs_train_dwn, branch_inputs_test_dwn, trunk_inputs_train_dwn, trunk_inputs_test_dwn, outputs_train_dwn, outputs_test_dwn


def old_load_heat_eqn_data_deeponet(ngrid:int=-1):
    # load data
    mesh = jnp.load("heat_eqn_data/mesh.npy")
    tmesh = jnp.load("heat_eqn_data/tmesh.npy")
    solution_trajs = jnp.load("heat_eqn_data/solution_trajectories.npy")

    # TODO: nothing below here works yet 20250910 PM
    # X_scaled = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))  <- then x2 - 1 to scale between 0 and 1
    # X = X_scaled * (max - min) + min
    SOL_MAX = 4
    SOL_MIN = -4
    SOURCE_MAX = 4
    SOURCE_MIN = -4

    scaled_solutions = (solution_trajs - SOL_MIN) / (SOL_MAX - SOL_MIN) * 2 - 1

    #scaled_solutions.max().item(), scaled_solutions.min().item()

    dt = tmesh[1]
    tstep = 1.0
    jump = int(tstep / dt)

    nsamples = scaled_solutions.shape[0]

    branch_inputs_train = []
    branch_inputs_test = []
    trunk_inputs_train = mesh.reshape(-1,1)
    trunk_inputs_test = mesh.reshape(-1,1)
    outputs_train = []
    outputs_test = []

    branch_inputs_train = scaled_solutions[:nsamples//2, 0]
    outputs_train = scaled_solutions[:nsamples//2, jump]

    branch_inputs_test = scaled_solutions[nsamples//2:, 0]
    outputs_test = scaled_solutions[nsamples//2:, jump]

    if ngrid > 0:
        DOWNSAMPLE = 1
        while branch_inputs_train[:, ::DOWNSAMPLE].shape[1] > ngrid:
            DOWNSAMPLE += 1
        print(f"{DOWNSAMPLE=} for {branch_inputs_train[:, ::DOWNSAMPLE].shape[1]} grid points")
    else:
        DOWNSAMPLE = 1
    
    branch_inputs_train_dwn = branch_inputs_train[:, ::DOWNSAMPLE]
    branch_inputs_test_dwn = branch_inputs_test[:, ::DOWNSAMPLE]
    trunk_inputs_train_dwn = trunk_inputs_train[::DOWNSAMPLE]
    trunk_inputs_test_dwn = trunk_inputs_test[::DOWNSAMPLE]
    outputs_train_dwn = outputs_train[:, ::DOWNSAMPLE]
    outputs_test_dwn = outputs_test[:, ::DOWNSAMPLE]

    return branch_inputs_train_dwn, branch_inputs_test_dwn, trunk_inputs_train_dwn, trunk_inputs_test_dwn, outputs_train_dwn, outputs_test_dwn


if __name__ == "__main__":
    branch_inputs_train, branch_inputs_test, trunk_inputs_train, trunk_inputs_test, outputs_train, outputs_test = load_heat_eqn_data_deeponet(nmesh=91)
    print("MESH = 91")
    print(trunk_inputs_train[:, 0])
    print(f"{branch_inputs_train.shape=}")
    print(f"{branch_inputs_test.shape=}")
    print(f"{trunk_inputs_train.shape=}")
    print(f"{trunk_inputs_test.shape=}")
    print(f"{outputs_train.shape=}")
    print(f"{outputs_test.shape=}")
    branch_inputs_train, branch_inputs_test, trunk_inputs_train, trunk_inputs_test, outputs_train, outputs_test = load_heat_eqn_data_deeponet(nmesh=101)
    print("MESH = 101")
    print(trunk_inputs_train[:, 0])
    print(f"{branch_inputs_train.shape=}")
    print(f"{branch_inputs_test.shape=}")
    print(f"{trunk_inputs_train.shape=}")
    print(f"{trunk_inputs_test.shape=}")
    print(f"{outputs_train.shape=}")
    print(f"{outputs_test.shape=}")
    branch_inputs_train, branch_inputs_test, trunk_inputs_train, trunk_inputs_test, outputs_train, outputs_test = load_heat_eqn_data_deeponet(nmesh=111)
    print("MESH = 111")
    print(trunk_inputs_train[:, 0])
    print(f"{branch_inputs_train.shape=}")
    print(f"{branch_inputs_test.shape=}")
    print(f"{trunk_inputs_train.shape=}")
    print(f"{trunk_inputs_test.shape=}")
    print(f"{outputs_train.shape=}")
    print(f"{outputs_test.shape=}")
    breakpoint()
