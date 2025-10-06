import numpy as np
import scipy
from scipy.optimize import root


def calc_a(L:int=4, S:int=1, guess:float=0.5):
    def func(a):
        LHS = np.sin(2*a*np.pi) / (2*a*np.pi)
        RHS = S * (2 * L - 1) - 2
        RHS /= S * (2 * L + 1)
        return LHS - RHS
    
    result = root(func, 0.5)
    if not result.success:
        print("param init function error")
    return result.x[0]

