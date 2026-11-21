"""Neoclassical technology (planner, "general equilibrium").

Net output y(k) = A k^alpha - delta k; r = y'(k). Optimality in (g, theta, k, c):
    g' = Lam(g) (theta - beta),  theta' = theta (theta + g - y'(k)),  k' = y(k) - c,  c' = g c,
with k0 and c0 predetermined. Steady state: theta* = beta, g* = 0, y'(k*) = beta, c* = y(k*): the modified golden
rule, whatever u. Two stable roots; the stable manifold is two-dimensional.
The Ramsey benchmark (CRRA gamma in levels, c0 free) is also provided.
"""
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp


class Tech:
    def __init__(self, A=1.0, alpha=1 / 3, delta=0.05):
        self.A, self.alpha, self.delta = A, alpha, delta

    def y(self, k):
        return self.A * k ** self.alpha - self.delta * k

    def dy(self, k):
        return self.alpha * self.A * k ** (self.alpha - 1) - self.delta

    def d2y(self, k):
        return self.alpha * (self.alpha - 1) * self.A * k ** (self.alpha - 2)

    def k_of_r(self, r):
        return (self.alpha * self.A / (r + self.delta)) ** (1 / (1 - self.alpha))


def rhs(t, Y, ut, tech, beta):
    g, th, k, c = Y
    return np.vstack([ut.Lam(g) * (th - beta), th * (th + g - tech.dy(k)), tech.y(k) - c, g * c])


def steady_state(tech, beta):
    k = tech.k_of_r(beta)
    return np.array([0.0, beta, k, tech.y(k)])


def jacobian(ut, tech, beta):
    g, th, k, c = steady_state(tech, beta)
    L = float(ut.Lam(0.0))
    return np.array([[0, L, 0, 0],
                     [th, th, -th * tech.d2y(k), 0],
                     [0, 0, tech.dy(k), -1],
                     [c, 0, 0, 0]], dtype=float)


def eigen(ut, tech, beta):
    w, V = np.linalg.eig(jacobian(ut, tech, beta))
    return w, V


def _unstable_rows(J):
    """Real rows spanning the left eigenspace of the unstable eigenvalues (terminal conditions)."""
    w, V = np.linalg.eig(J)
    W = np.linalg.inv(V)
    rows = []
    for i in np.where(w.real > 0)[0]:
        rows.append(W[i].real)
        if abs(w[i].imag) > 1e-14:
            rows.append(W[i].imag)
    R = np.array(rows)
    # remove duplicates from conjugate pairs
    q, rnk = np.linalg.qr(R.T)[0], np.linalg.matrix_rank(R)
    return q[:, :rnk].T


def solve_path(ut, tech, beta, k0, c0, T=400.0, n=2001, guess=None):
    """Optimal path from (k0, c0) by solving a BVP on [0, T] with terminal conditions on the stable subspace."""
    ss = steady_state(tech, beta)
    J = jacobian(ut, tech, beta)
    U = _unstable_rows(J)
    t = np.linspace(0, T, n)
    if guess is None:
        w = np.exp(-0.05 * t)
        Y0 = np.vstack([0.0 * t, beta + 0 * t, ss[2] + (k0 - ss[2]) * w, ss[3] + (c0 - ss[3]) * w])
    else:
        Y0 = guess(t)

    def bc(Ya, Yb):
        return np.concatenate([[Ya[2] - k0, Ya[3] - c0], U @ (Yb - ss)])
    sol = solve_bvp(lambda t, Y: rhs(t, Y, ut, tech, beta), bc, t, Y0, tol=1e-8, max_nodes=200000)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def ramsey_rhs(t, Y, gamma, tech, beta):
    k, c = Y
    return np.vstack([tech.y(k) - c, c * (tech.dy(k) - beta) / gamma])


def ramsey_path(gamma, tech, beta, k0, T=400.0, n=2001):
    """Ramsey (CRRA gamma in levels): c0 jumps onto the saddle path."""
    ks = tech.k_of_r(beta); cs = tech.y(ks)
    J = np.array([[beta, -1.0], [cs * tech.d2y(ks) / gamma, 0.0]])
    U = _unstable_rows(J)
    t = np.linspace(0, T, n)
    w = np.exp(-0.05 * t)
    Y0 = np.vstack([ks + (k0 - ks) * w, cs + 0 * t])
    sol = solve_bvp(lambda t, Y: ramsey_rhs(t, Y, gamma, tech, beta),
                    lambda a, b: np.concatenate([[a[0] - k0], U @ (b - np.array([ks, cs]))]), t, Y0, tol=1e-9,
                    max_nodes=200000)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol
