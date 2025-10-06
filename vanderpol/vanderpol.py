import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

def van_der_pol(state, t, mu):
    x, y = state
    dxdt = y
    dydt = mu * (1 - x**2) * y - x
    return [dxdt, dydt]

# Parameters
mu = 2.0  # nonlinearity parameter

# Initial conditions
x0, y0 = 0.1, 0.1
initial_state = [x0, y0]

# Time points
t = np.linspace(0, 20, 1000)

# Solve the ODE
sol = odeint(van_der_pol, initial_state, t, args=(mu,))
x = sol[:, 0]
y = sol[:, 1]

# Plot time series
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(t, x, label='x(t)')
plt.plot(t, y, label='y(t)')
plt.xlabel('Time')
plt.ylabel('Value')
plt.legend()
plt.title('Van der Pol Oscillator')

# Plot phase portrait
plt.subplot(1, 2, 2)
plt.plot(x, y)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Phase Portrait')
plt.tight_layout()
plt.savefig("plot.png")
