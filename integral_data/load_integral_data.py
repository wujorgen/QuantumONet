import jax
import jax.numpy as jnp
import os

def load_integral_data(ngrid:int=-1):
    """Loads aligned antiderivative/integral data
    Args:
        ngrid (int): number of grid points to downsample to. default=-1 (no downsampling)
    Returns:
        (tuple[jax.Array]): branch_inputs_train, branch_inputs_test, trunk_inputs_train, trunk_inputs_test, outputs_train, outputs_test
    """
    this_location = os.path.dirname(os.path.abspath(__file__))

    ics_raw = jnp.load(os.path.join(this_location, "initialconditions.npy"))
    integrals_raw = jnp.load(os.path.join(this_location, "integrals.npy"))
    tmesh = jnp.load(os.path.join(this_location, "tmesh.npy"))

    ics_scaler = jnp.max(jnp.abs(ics_raw))
    integral_scaler = jnp.max(jnp.abs(integrals_raw))
    print(f"{ics_scaler=}, {integral_scaler=}")

    ics = ics_raw / ics_scaler
    integrals = integrals_raw / integral_scaler

    if ngrid > 0:
        DOWNSAMPLE = 1
        while integrals[:, ::DOWNSAMPLE].shape[1] > ngrid:
            DOWNSAMPLE += 1
        print(f"{DOWNSAMPLE=} for {integrals[:, ::DOWNSAMPLE].shape[1]} grid points")
        # note we don't need to worry about preserving the right endpoint here
    else:
        DOWNSAMPLE = 1

    split = int(integrals.shape[0] * 0.4)

    branch_inputs_train = ics[:split, ::DOWNSAMPLE]
    branch_inputs_test = ics[split:, ::DOWNSAMPLE]
    trunk_inputs_train = tmesh[::DOWNSAMPLE].reshape(-1, 1)
    trunk_inputs_test = tmesh[::DOWNSAMPLE].reshape(-1, 1)
    outputs_train = integrals[:split, ::DOWNSAMPLE]
    outputs_test = integrals[split:, ::DOWNSAMPLE]

    return branch_inputs_train, branch_inputs_test, trunk_inputs_train, trunk_inputs_test, outputs_train, outputs_test 

def load_double_integral_data(ngrid:int=-1):
    """Loads aligned double antiderivative/integral data
    Args:
        ngrid (int): number of grid points to downsample to. default=-1 (no downsampling)
    Returns:
        (tuple[jax.Array]): branch_inputs_train, branch_inputs_test, trunk_inputs_train, trunk_inputs_test, outputs_train, outputs_test
    """
    this_location = os.path.dirname(os.path.abspath(__file__))

    ics_raw = jnp.load(os.path.join(this_location, "initialconditions.npy"))
    integrals_raw = jnp.load(os.path.join(this_location, "integrals2.npy"))
    tmesh = jnp.load(os.path.join(this_location, "tmesh.npy"))

    ics_scaler = jnp.max(jnp.abs(ics_raw))
    integral_scaler = jnp.max(jnp.abs(integrals_raw))
    print(f"{ics_scaler=}, {integral_scaler=}")

    ics = ics_raw / ics_scaler
    integrals = integrals_raw / integral_scaler

    if ngrid > 0:
        DOWNSAMPLE = 1
        while integrals[:, ::DOWNSAMPLE].shape[1] > ngrid:
            DOWNSAMPLE += 1
        print(f"{DOWNSAMPLE=} for {integrals[:, ::DOWNSAMPLE].shape[1]} grid points")
        # note we don't need to worry about preserving the right endpoint here
    else:
        DOWNSAMPLE = 1

    split = int(integrals.shape[0] * 0.4)

    branch_inputs_train = ics[:split, ::DOWNSAMPLE]
    branch_inputs_test = ics[split:, ::DOWNSAMPLE]
    trunk_inputs_train = tmesh[::DOWNSAMPLE].reshape(-1, 1)
    trunk_inputs_test = tmesh[::DOWNSAMPLE].reshape(-1, 1)
    outputs_train = integrals[:split, ::DOWNSAMPLE]
    outputs_test = integrals[split:, ::DOWNSAMPLE]

    return branch_inputs_train, branch_inputs_test, trunk_inputs_train, trunk_inputs_test, outputs_train, outputs_test 


if __name__ == "__main__":
    # branch_inputs_train, branch_inputs_test, trunk_inputs_train, trunk_inputs_test, outputs_train, outputs_test = load_integral_data(8)
    branch_inputs_train, branch_inputs_test, trunk_inputs_train, trunk_inputs_test, outputs_train, outputs_test = load_double_integral_data(8)

    breakpoint()
