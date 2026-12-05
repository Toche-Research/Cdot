"""Three dates, two decisions (Fisher diagram in the (g1, g2) plane).

c0, k0 given; c1 = (1+g1) c0, c2 = (1+g2) c1; budget c0 + c1/(1+r1) + c2/((1+r1)(1+r2)) = k0;
U = u(g1) + u(g2)/(1+beta).
"""
import numpy as np
from scipy.optimize import minimize_scalar


def budget_g2(g1, r1, r2, m):
    """g2 on the budget line, m = k0/c0 - 1: (1+g1)/(1+r1) [1 + (1+g2)/(1+r2)] = m."""
    X1 = 1 + np.asarray(g1)
    return (m * (1 + r1) / X1 - 1) * (1 + r2) - 1


def optimum(u, beta, r1, r2, m, lo=-0.999, hi=None):
    """Numerical optimum on the budget line."""
    hi = hi if hi is not None else m * (1 + r1) - 1 - 1e-9     # g2 -> -1 at this g1
    f = lambda g1: -(u(g1) + u(budget_g2(g1, r1, r2, m)) / (1 + beta))
    res = minimize_scalar(f, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-12))
    return res.x, float(budget_g2(res.x, r1, r2, m))


def optimum_log(beta, r1, r2, m):
    """Closed form for u = ln(1+g): 1+g2 = (1+r2)/beta, 1+g1 = m (1+r1) beta/(1+beta)."""
    return m * (1 + r1) * beta / (1 + beta) - 1, (1 + r2) / beta - 1


def indifference_g2(u_inv, u, g1, level, beta):
    """g2 on the indifference curve u(g1) + u(g2)/(1+beta) = level."""
    return u_inv((1 + beta) * (level - u(np.asarray(g1))))
