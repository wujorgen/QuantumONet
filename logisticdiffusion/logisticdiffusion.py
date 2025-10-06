import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

def pde_system(u, t, x, D, r, K):
    """Convert PDE to system of ODEs using finite differences
        du/dt = D d^2u/dx^2 + ru(1-u/K)
    Args:
        D: diffusion coefficient
        r: growth rate
        K: carrying capacity
        u: population density
    """
    n = len(u)
    dx = x[1] - x[0]
    dudt = np.zeros(n)
    
    # Interior points: diffusion + logistic growth
    for i in range(1, n-1):
        diffusion = D * (u[i+1] - 2*u[i] + u[i-1]) / dx**2
        growth = r * u[i] * (1 - u[i]/K)
        dudt[i] = diffusion + growth
    
    # Boundary conditions (no-flux)
    dudt[0] = dudt[1]
    dudt[n-1] = dudt[n-2]
    
    return dudt

# Parameters
L = 10.0          # domain length
N = 50            # number of grid points
D = 0.1           # diffusion coefficient
r = 1.0           # growth rate
K = 1.0           # carrying capacity

# Spatial grid
x = np.linspace(0, L, N)

# Initial condition: Gaussian pulse
u0 = 1 * np.exp(-2*(x - L/2)**2)

# Time points
t = np.linspace(0, 5, 100)

# Solve the PDE
sol = odeint(pde_system, u0, t, args=(x, D, r, K))

# Plot the colored image
plt.figure(figsize=(10, 6))
plt.imshow(sol, aspect='auto', origin='lower', 
           extent=[x.min(), x.max(), t.min(), t.max()],
           cmap='viridis')
plt.colorbar(label='u(x,t)')
plt.xlabel('x (position)')
plt.ylabel('t (time)')
plt.title('Logistic Diffusion Equation')
plt.savefig("logdiff.png")
plt.close()
