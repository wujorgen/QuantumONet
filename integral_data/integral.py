# integrators, dy/dt = f(t, y) where y(t0) = y0
import matplotlib.pyplot as plt
import numpy as np

from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

np.random.seed(42)

NT = 151
t_end = 1
dt = t_end / (NT - 1)

tmesh = np.linspace(0, t_end, NT, endpoint=True)

ic_list = []
integral_list = []
integral2_list = []

for i in range(1000):
    c = np.random.rand(4) - 0.5
    f_values = np.polynomial.chebyshev.chebval(tmesh, c)
    ic_list.append(f_values)

    # Create interpolation function for dydt(t, y)
    f_interp = interp1d(tmesh, f_values, kind="cubic", bounds_error=False, fill_value="extrapolate")
    
    def dydt(t, y):
        return f_interp(t)
    
    # Solve the ODE
    sol = solve_ivp(dydt, [0, t_end], [0], t_eval=tmesh, method="RK45")
    if sol.success:
        integral_list.append(sol.y.reshape(-1))

    # stage problem to integrate again!
    y_interp = interp1d(tmesh, sol.y.reshape(-1), kind="cubic", bounds_error=False, fill_value="extrapolate")
    def why(t, y):
        return y_interp(t)

    sol2 = solve_ivp(why, [0, t_end], [0], t_eval=tmesh, method="RK45")
    if sol2.success:
        integral2_list.append(sol2.y.reshape(-1))

ics = np.stack(ic_list, axis=0)
integrals = np.stack(integral_list, axis=0)
integrals2 = np.stack(integral2_list, axis=0)

print("Summary of data generated:")
print(f"Number of integral solutions: {integrals.shape[0]}")
print(f"Number of mesh points: {NT}")
print(f"Min/Max values of initial conditions: {ics.min():.3f}, {ics.max():.3f}")
print(f"Min/Max values of integrals: {integrals.min():.3f}, {integrals.max():.3f}")
print(f"Min/Max values of double integrals: {integrals2.min():.3f}, {integrals2.max():.3f}")

def plot_integral(number):
    plt.figure()
    plt.plot(tmesh, ics[number], label="dydt")
    plt.plot(tmesh, integrals[number], label="y")
    plt.legend()
    plt.xlabel("t")
    plt.ylabel("y")
    plt.savefig(f"integral{number}.png")
    plt.close()

def plot_integral2(number):
    plt.figure()
    plt.plot(tmesh, ics[number], label="dydt")
    plt.plot(tmesh, integrals[number], label="y")
    plt.plot(tmesh, integrals2[number], label="integrated y")
    plt.legend()
    plt.xlabel("t")
    plt.ylabel("y")
    plt.savefig(f"doubleintegral{number}.png")
    plt.close()

plot_integral(0)
plot_integral(100)
plot_integral(200)
plot_integral(300)
plot_integral(400)
plot_integral(500)
plot_integral(600)
plot_integral(700)
plot_integral(800)
plot_integral(900)


plot_integral2(0)
plot_integral2(100)
plot_integral2(200)
plot_integral2(300)
plot_integral2(400)
plot_integral2(500)
plot_integral2(600)
plot_integral2(700)
plot_integral2(800)
plot_integral2(900)

with open("initialconditions.npy", "wb") as f:
    np.save(f, ics)
with open("integrals.npy", "wb") as f:
    np.save(f, integrals)
with open("integrals2.npy", "wb") as f:
    np.save(f, integrals2)
with open("tmesh.npy", "wb") as f:
    np.save(f, tmesh)

breakpoint()
