import numpy as np
import scipy
from scipy.optimize import root

S = 4
L = 6

def func(a):
    LHS = np.sin(2*a*np.pi) / (2*a*np.pi)
    RHS = S * (2 * L - 1) - 2
    RHS /= S * (2 * L + 1)
    return LHS - RHS

result = root(func, 0.5)

breakpoint()
