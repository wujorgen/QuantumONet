import jax.numpy as jnp

def load_cdr_data_deeponet(ngrid:int=-1):
    # load data
    mesh = jnp.load("cdr_data/mesh.npy")
    tmesh = jnp.load("cdr_data/tmesh.npy")
    solution_trajs = jnp.load("cdr_data/solution_trajectories.npy")

    # TODO: nothing below here works yet 20250910 PM
    # X_scaled = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))  <- then x2 - 1 to scale between 0 and 1
    # X = X_scaled * (max - min) + min
    SOL_MAX = 1
    SOL_MIN = -1
    SOURCE_MAX = 1
    SOURCE_MIN = -1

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
    branch_inputs_train_dwn, branch_inputs_test_dwn, trunk_inputs_train_dwn, trunk_inputs_test_dwn, outputs_train_dwn, outputs_test_dwn = load_cdr_data_deeponet(ngrid=11)
    breakpoint()
