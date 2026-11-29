import jax
import jax.numpy as jnp
import time

devices = jax.devices("cpu")

@jax.jit
def work(x):
    for _ in range(100):
        x = jnp.sin(x) + jnp.cos(x)
    return jnp.sum(x)

# One independent job per CPU device
x = [jax.device_put(jnp.ones(1_000_000), d) for d in devices]

# Compile first
for xi in x:
    work(xi).block_until_ready()

start = time.perf_counter()

results = [work(xi) for xi in x]

# Synchronize all devices
for r in results:
    r.block_until_ready()

print("Four-device execution:", time.perf_counter() - start)