# %% [markdown] # # 1D DIffusion-Reaction

# %%
import matplotlib.pyplot as plt
import numpy as np
np.random.seed(32)

# %%
NX = 101  # number of grid points along X
X_start = -1
X_end = 1
LX = X_end - X_start
dX = LX / (NX - 1)  # spatial step size in X domain
nu = 0.01  # diffusion coefficient
reac = 0.5  # reaction coefficient
dt = 0.005
T = 1
NT = int(T / dt) + 1

# print summary information
print("Number of mesh points:", NX)
print("Mesh length:", LX)
print("Mesh size:", dX)
print("End time:", T)
print("Time step:", dt)
print("Number of time steps:", NT)

# initialize mesh
mesh = np.linspace(X_start, X_end, NX)
tmesh = np.linspace(0, T, NT, endpoint=True)

# check CFL number
CFL = dt / dX
print("CFL estimate is:", CFL)
if CFL > 1.0:
    print("WARNING: CFL IS LARGER THAN ONE")

# check stability number
diff_stab = nu * dt / (dX**2)
print("Diffusion stability number is:", diff_stab)
if diff_stab > 0.5:
    print("WARNING: DIFFUSION STABILITY NUMBER IS LARGER THAN 0.5")


# %%
# Explicit time step solution loop
def solve(c):
    """Convection, Diffusion, and Reaction system. All linear."""
    for n in range(NT - 1):
        # enforce Direchlet boundary condition by holding edge points at last known value
        c[n + 1, 0] = c[n, 0]
        c[n + 1, -1] = c[n, -1]
        # inner solution loop
        for i in range(1, NX - 1):
            c[n + 1, i] = c[n, i] - dt * 0.2 * np.cos(np.pi*mesh[i]/2) * (c[n, i + 1] - c[n, i - 1]) / (2 * dX) + (nu * dt / (dX**2)) * (c[n, i + 1] - 2 * c[n, i] + c[n, i - 1]) + reac * dt * c[n, i]**2 
            # c[n + 1, i] = c[n, i] + (nu * dt / (dX**2)) * (c[n, i + 1] - 2 * c[n, i] + c[n, i - 1]) + reac * dt * np.abs(c[n, i]) * (1 - c[n, i]) 
    return c

# %%
# visualize solution(s)
def visualize(u, step:float=1, dt:float=0.01, mesh=None):
    plt.figure(figsize=(9,3))
    if mesh is None:
        plt.plot(u[0, :], label="initial")
    else:
        plt.plot(mesh, u[0, :], label="initial")
    walk = int(step/dt)
    idx = walk
    while idx < u.shape[0]:
        if mesh is None:
            plt.plot(u[idx, :], label=f"{idx * dt} seconds")
        else:
            plt.plot(mesh, u[idx, :], label=f"{idx * dt} seconds")
        idx += walk
    plt.title(f"1D Heat Eqn Solution")
    plt.xlabel("Location")
    plt.ylabel("Heat")
    plt.legend()

# %%
# loop to generate solution trajectories

sol_list = []

for i in range(400):
    # generate initial conditions from chebyshev polynomials
    c = np.random.rand(5) * 0.5 - 0.25  # coefficients of polynomial, limited
    f = np.polynomial.chebyshev.chebval(mesh, c)  # evaluate polynomial
    u = np.zeros((NT, NX))
    u[0, :] = f
    u = solve(u)
    sol_list.append(u)

# %%
sols = np.stack(sol_list, axis=0)
sols.shape


# %%
print(f"{sols.max()=}, {sols.min()=}")

# %%
visualize(sols[32, :, :], step=0.2, dt=dt, mesh=mesh)
plt.savefig("traj32.png")
plt.close()

visualize(sols[42, :, :], step=0.2, dt=dt, mesh=mesh)
plt.savefig("traj42.png")
plt.close()

visualize(sols[69, :, :], step=0.2, dt=dt, mesh=mesh)
plt.savefig("traj69.png")
plt.close()

visualize(sols[117, :, :], step=0.2, dt=dt, mesh=mesh)
plt.savefig("traj117.png")
plt.close()

# %%
Xgrid, Tgrid = np.meshgrid(mesh, tmesh)
solabsmax = np.max(np.abs(sols))

def contour(number):
    plt.pcolormesh(Xgrid, Tgrid, sols[number], shading='auto', cmap='RdBu_r', vmin=-solabsmax, vmax=solabsmax)
    plt.colorbar(label='s(x,t)')
    plt.xlabel('x (position)')
    plt.ylabel('t (time)')

contour(32)
plt.savefig("contour32.png")
plt.close()

contour(42)
plt.savefig("contour42.png")
plt.close()

contour(69)
plt.savefig("contour69.png")
plt.close()

contour(117)
plt.savefig("contour117.png")
plt.close()

# %%
import os
print(os.getcwd())
if not os.path.isdir("heat_eqn_data"):
    os.mkdir("heat_eqn_data")

with open("heat_eqn_data/solution_trajectories.npy", "wb") as f:
    np.save(f, sols)
with open("heat_eqn_data/tmesh.npy", "wb") as f:
    np.save(f, tmesh)
with open("heat_eqn_data/mesh.npy", "wb") as f:
    np.save(f, mesh)


