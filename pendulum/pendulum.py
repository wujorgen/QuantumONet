import numpy as np
from scipy.integrate import odeint
from scipy.interpolate import interp1d
import scipy
from mpl_toolkits import mplot3d
import matplotlib.pyplot as plt
from math import pi, sin, cos
from functools import partial

def rbf_kernel(X1, X2, length_scale=1.0, sigma_f=1.0):
    """
    RBF (Radial Basis Function) kernel.

    Args:
        X1: Input data matrix 1 (n1 x D).
        X2: Input data matrix 2 (n2 x D).
        length_scale: Length scale parameter.
        sigma_f: Signal variance parameter.

    Returns:
        Covariance matrix (n1 x n2).
    """
    sqdist = np.sum(X1**2, 1).reshape(-1, 1) + np.sum(X2**2, 1) - 2 * np.dot(X1, X2.T)
    return sigma_f**2 * np.exp(-0.5 / length_scale**2 * sqdist)


def visualize(tmesh, forcing_function, theta, omega=None, alpha=None, show_angles:bool=True):
    plt.figure(figsize=(12, 6))
    plt.plot(tmesh, forcing_function, linestyle="-", label="accel input")
    plt.plot(tmesh, theta, label=r"$\theta$")
    if omega is not None:
        plt.plot(tmesh, omega, linestyle="--", label=r"$\omega$")
    if alpha is not None:
        plt.plot(tmesh, alpha, linestyle="-.", label=r"$\alpha$")
    if show_angles:
        plt.axhline(y =  np.pi/2, linestyle="--", label="$90^o$", color="purple")
        plt.axhline(y = -np.pi/2, linestyle="--", color="purple")
        #plt.axhline(y =  np.pi, linestyle="-.", label="$180^o$", color="black")
        #plt.axhline(y = -np.pi, linestyle="-.", color="black")
    plt.legend()
    plt.xlabel("Time (s)")
    plt.ylabel("Angle (Radians)")
    plt.grid()

tmesh = np.arange(0, 1, 0.001)
nt = tmesh.shape[0]


samples = 100

K = rbf_kernel(tmesh.reshape(-1,1), tmesh.reshape(-1,1), length_scale=0.5, sigma_f=2)
mean = np.zeros_like(tmesh)  # Zero mean function

forcing_functions = []
thetas = []
omegas = []
alphas = []

for idx in range(samples):
    accel_input = np.random.multivariate_normal(mean, K, size=1).reshape(-1)

    accel_input_function = interp1d(tmesh, accel_input, kind='linear', fill_value="extrapolate")

    def pendulum(x, t):
        """Returns x_dot for the pendulum system given a state X and time T.

        Args:
            x[0] is angle in radians
            x[1] is rotational velocity in radians/second
            t is time in seconds
        Returns:
            dx = [dx1 dx2]

        x0 = theta (pendulum angle)
        x1 = dx0 (rotation velocity of pendulum)
        dx1 = ddx0 (rotational acceleration of pendulum)

        """
        g = 10  # m/s^2
        l = 0.1  # m: distance to pendulum mass CoG
        m = 0.1  # kg: equivalent mass of pendulum at CoG
        k = 0.01  # mu is unitless: friction at pivot
        dx = np.empty(2)
        dx[0] = x[1]
        dx[1] = (-g / l) * sin(x[0]) - (k / (m * l)) * x[1] + accel_input_function(t)
        return dx

    x = odeint(pendulum, y0=[0, 0], t=tmesh)
    dx = np.array([pendulum(x, t) for x, t in zip(x, tmesh)])
    forcing_functions.append(accel_input)
    thetas.append(x[:, 0])
    omegas.append(x[:, 1])
    alphas.append(dx[:, 1])

thetas = np.stack(thetas)
omegas = np.stack(omegas)
alphas = np.stack(alphas)
forcing_functions = np.stack(forcing_functions)
print(thetas.shape, omegas.shape, alphas.shape, forcing_functions.shape)
print(f"{thetas.max()=}, {thetas.min()=}, {omegas.max()=}, {omegas.min()=}, {alphas.max()=}, {alphas.min()=}, {forcing_functions.max()=}, {forcing_functions.min()=}")

sample = 0
visualize(
    tmesh,
    forcing_functions[sample, :],
    thetas[sample, :],
    omega=omegas[sample,:],
    alpha=alphas[sample, :],
    show_angles=True
)
plt.savefig(f"plot{sample}.png")
plt.close()

sample = 9
visualize(
    tmesh,
    forcing_functions[sample, :],
    thetas[sample, :],
    omega=omegas[sample,:],
    alpha=alphas[sample, :],
    show_angles=True
)
plt.savefig(f"plot{sample}.png")
plt.close()

sample = 19
visualize(
    tmesh,
    forcing_functions[sample, :],
    thetas[sample, :],
    omega=omegas[sample,:],
    alpha=alphas[sample, :],
    show_angles=True
)
plt.savefig(f"plot{sample}.png")
plt.close()

sample = 29
visualize(
    tmesh,
    forcing_functions[sample, :],
    thetas[sample, :],
    omega=omegas[sample,:],
    alpha=alphas[sample, :],
    show_angles=True
)
plt.savefig(f"plot{sample}.png")
plt.close()

sample = 39
visualize(
    tmesh,
    forcing_functions[sample, :],
    thetas[sample, :],
    omega=omegas[sample,:],
    alpha=alphas[sample, :],
    show_angles=True
)
plt.savefig(f"plot{sample}.png")
plt.close()




import os
print(os.getcwd())
if not os.path.isdir("pendulum_data"):
    os.mkdir("pendulum_data")

with open("theta.npy", "wb") as f:
    np.save(f, thetas)
with open("omega.npy", "wb") as f:
    np.save(f, omegas)
with open("alpha.npy", "wb") as f:
    np.save(f, alphas)
with open("forcing_function.npy", "wb") as f:
    np.save(f, forcing_functions)
with open("tmesh.npy", "wb") as f:
    np.save(f, tmesh)
