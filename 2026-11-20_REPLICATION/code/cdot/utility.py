"""Utility functions defined on the growth rate of consumption g = cdot/c.

Each class provides u(g), du(g) = u'(g), and Lam(g) = -u'(g)/u''(g) (absolute tolerance in growth rates),
plus g_min, the infimum of admissible growth rates (u' -> infinity there; -inf if none).
"""
import numpy as np


class CARA:
    """u(g) = -psi exp(-g/psi): constant absolute tolerance Lam = psi; any growth rate admissible."""
    def __init__(self, psi):
        self.psi = psi
        self.g_min = -np.inf

    def u(self, g):
        return -self.psi * np.exp(-g / self.psi)

    def du(self, g):
        return np.exp(-g / self.psi)

    def Lam(self, g):
        return self.psi + 0.0 * np.asarray(g)

    def __repr__(self):
        return f'CARA(psi={self.psi})'


class HARA:
    """u'(g) = (g - a)^(-1/sigma): growth rates below a are intolerable (u' -> infinity as g -> a).

    Lam(g) = sigma (g - a). a < 0 is a maximal tolerated rate of decline -a, as in Dybvig (1995), Problem 2.
    """
    def __init__(self, sigma, a):
        self.sigma, self.a = sigma, a
        self.g_min = a

    def u(self, g):
        x = np.asarray(g) - self.a
        if self.sigma == 1:
            return np.log(x)
        e = 1 - 1 / self.sigma
        return x ** e / e

    def du(self, g):
        return (np.asarray(g) - self.a) ** (-1 / self.sigma)

    def Lam(self, g):
        return self.sigma * (np.asarray(g) - self.a)

    def __repr__(self):
        return f'HARA(sigma={self.sigma}, a={self.a})'


class Linear:
    """u(g) = g: the log-utility benchmark of Proposition 1 (Equivalence). Lam = infinity.

    Provided for reference, as the psi0 g term of the equivalence result. No figure, table or
    out/ file in the replication package instantiates it; the log benchmark is drawn instead from
    the closed forms in pe.ramsey_crra, ge.ramsey_path and fisher.optimum_log.
    """
    g_min = -np.inf

    def u(self, g):
        return np.asarray(g)

    def du(self, g):
        return 1.0 + 0.0 * np.asarray(g)

    def Lam(self, g):
        return np.inf + 0.0 * np.asarray(g)
