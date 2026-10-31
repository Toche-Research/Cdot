"""Neoclassical technology with felicity over levels and growth rates: U(c, g) = v(c) + kappa * phi(g).

v(c) = c^(1-gamma)/(1-gamma) (log if gamma = 1), phi(g) = -psi exp(-g/psi) (CARA in growth).
With x = ln c, the Hamiltonian is U(e^x, g) + lam (y(k) - e^x) - m g, and the conditions are
    m = kappa phi'(g),   lam' = lam (beta - y'(k)),   m' = beta m + c v'(c) - lam c,
so that
    g'   = [beta kappa phi'(g) + c (v'(c) - lam)] / (kappa phi''(g)),
    lam' = lam (beta - y'(k)),  k' = y(k) - c,  c' = g c.
Steady state: g = 0, y'(k*) = beta, c* = y(k*), lam* = v'(c*) + beta kappa phi'(0) / c*.
The weight of the growth motive is summarized by omega = beta kappa phi'(0) / (lam* c*) in [0, 1):
omega -> 0 is Ramsey (with consumption still inherited), omega -> 1 the pure growth-rate model.
"""
import numpy as np
from scipy.integrate import solve_bvp
from . import ge


class Mixed:
    """Felicity over levels and growth on neoclassical technology, as in the variant of Section 7.

    gamma is the curvature of v in levels (gamma = 1 is log), psi the CARA parameter of phi in growth
    rates, omega in [0, 1) the weight of the growth motive at the steady state, tech an instance of
    ge.Tech and beta the rate of time preference. kappa is set so that omega comes out as asked.
    """

    def __init__(self, gamma, psi, omega, tech, beta):
        self.gamma, self.psi, self.omega, self.tech, self.beta = gamma, psi, omega, tech, beta
        ks = tech.k_of_r(beta); cs = tech.y(ks)
        vp = cs ** (-gamma)
        # omega = beta kappa / (lam* c*) with lam* c* = c* v'(c*) + beta kappa  (phi'(0) = 1)
        self.kappa = omega * cs * vp / (beta * (1 - omega))
        self.ss = np.array([0.0, vp + beta * self.kappa / cs, ks, cs])

    def vp(self, c):
        """Marginal felicity of the level of consumption, v'(c)."""
        return c ** (-self.gamma)

    def rhs(self, t, Y):
        """Right-hand side of the system in Y = (g, lam, k, c), vectorized over columns for solve_bvp."""
        g, lam, k, c = Y
        b, kap, psi, tech = self.beta, self.kappa, self.psi, self.tech
        php = np.exp(-g / psi)
        phpp = -php / psi
        return np.vstack([(b * kap * php + c * (self.vp(c) - lam)) / (kap * phpp),
                          lam * (b - tech.dy(k)), tech.y(k) - c, g * c])

    def jacobian(self, h=1e-7):
        """Jacobian of rhs at the steady state, by central differences with step h scaled to each state."""
        ss = self.ss
        J = np.zeros((4, 4))
        for j in range(4):
            e = np.zeros(4); e[j] = h * max(1.0, abs(ss[j]))
            J[:, j] = (self.rhs(0, (ss + e)[:, None])[:, 0] - self.rhs(0, (ss - e)[:, None])[:, 0]) / (2 * e[j])
        return J

    def solve_path(self, k0, c0, T=600.0, n=4001):
        """Optimal path from (k0, c0) on [0, T], with terminal conditions on the stable subspace.

        Raises RuntimeError if the boundary-value solver does not converge.
        """
        ss = self.ss
        U = ge._unstable_rows(self.jacobian())
        t = np.linspace(0, T, n)
        w = np.exp(-0.05 * t)
        Y0 = np.vstack([0 * t, ss[1] + 0 * t, ss[2] + (k0 - ss[2]) * w, ss[3] + (c0 - ss[3]) * w])
        sol = solve_bvp(self.rhs, lambda a, b: np.concatenate([[a[2] - k0, a[3] - c0], U @ (b - ss)]), t, Y0,
                        tol=1e-8, max_nodes=300000)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol
