import jax
import jax.numpy as jnp


def deeponet_dataloader(branch, trunk, target, batchsize:int=10, epoch:int=0):
    """Dataloader for DeepONet training. Uses functional paradigm like the rest of JAX.
    
    Usage: ```for a, b, c in data_loader:```
    
    Args:
        branch: branch training data of shape (samples, discretized points)
        trunk: trunk training data of shape (query locations, ...). Should fix/generalize to (samples, query locations) in the case of unaligned inputs
        target: target training data of shape (samples, targets @ query locations)
        batchsize: batch size. default: 10. use -1 to disable batching
        epoch: used to seed JAX PRNG. pass the number of the training epoch

    Yields:
        out: Tuple of branch, trunk, and target of shapes (batch size, discretized points), (query locations, ...), (batch size, query location targets)
    """
    key = jax.random.PRNGKey(epoch)
    assert branch.shape[0] == target.shape[0]
    NS = branch.shape[0]
    if batchsize == -1:
        yield (branch, trunk, target)  # yield must be used here - this function is called as generator in for loop
    else:
        MAXITR = NS // batchsize
        sarr = jax.random.permutation(key, jnp.arange(NS))
        for itr in range(MAXITR):
            group2yield = jnp.array(range(itr * batchsize, itr * batchsize + batchsize))
            ysarr = sarr[group2yield]
            yield(
                branch[ysarr],
                trunk,
                target[ysarr]
            )

