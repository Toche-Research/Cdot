"""Linear technology / constant interest rate r ("partial equilibrium", AK).

State: z = c/k (predetermined, z0 = c0/k0), control g = cdot/c. Optimality (theta = lambda/mu = c/k):
    g' = Lam(g) (z - beta),     z' = (z + g - r) z.
Steady state: z* = beta, g* = r - beta (independent of u). Saddle point.
"""
import numpy as np
from scipy.integrate import solve_ivp


def rhs(t, y, ut, r, beta):
    z, g = y
    return [(z + g - r) * z, ut.Lam(g) * (z - beta)]


def steady_state(r, beta):
    return beta, r - beta


def jacobian(ut, r, beta):
    zs, gs = steady_state(r, beta)
    L = float(ut.Lam(gs))
    return np.array([[zs, zs], [L, 0.0]])          # rows: z', g'; columns: z, g


def stable_eigen(ut, r, beta):
    """Stable eigenvalue eps = (beta - sqrt(beta^2 + 4 beta Lam*))/2 and the saddle-path slope dg/dz = Lam*/eps."""
    L = float(ut.Lam(r - beta))
    eps = (beta - np.sqrt(beta ** 2 + 4 * beta * L)) / 2
    return eps, L / eps


def saddle_path(ut, r, beta, zlim=(1e-4, 0.5), glim=(-0.5, 0.5), T=5000.0, h=1e-7):
    """Stable manifold g = G(z), by integrating the system backward from the steady state along the stable eigenvector.
    Returns arrays (z, g) sorted by z.

    The backward integration stops at T, so the branch returned covers a narrower range of z when the
    stable eigenvalue is small in absolute value: with T = 5000 and |eps| below about 0.002 the manifold is
    traced only in a small neighbourhood of the steady state. Every calibration used in the paper has
    |eps| of at least 0.012, where the default T covers the whole plotted range; raise T if the function is
    reused with a much smaller |eps|.
    """
    zs, gs = steady_state(r, beta)
    eps, slope = stable_eigen(ut, r, beta)
    v = np.array([1.0, slope]) / np.hypot(1.0, slope)

    def stop(t, y):
        z, g = y
        lo = ut.g_min if np.isfinite(ut.g_min) else -np.inf
        return min(z - zlim[0], zlim[1] - z, g - max(glim[0], lo + 1e-6), glim[1] - g)
    stop.terminal = True
    pieces = []
    for s in (+1, -1):
        y0 = np.array([zs, gs]) + s * h * v
        sol = solve_ivp(lambda t, y: [-q for q in rhs(t, y, ut, r, beta)], [0, T], y0, method='LSODA',
                        rtol=1e-12, atol=1e-15, events=stop, dense_output=False, max_step=0.5)
        pieces.append(sol.y)
    Z = np.concatenate([pieces[1][0][::-1], [zs], pieces[0][0]])
    G = np.concatenate([pieces[1][1][::-1], [gs], pieces[0][1]])
    o = np.argsort(Z)
    return Z[o], G[o]


def g0_on_saddle(ut, r, beta, z0, tol=1e-13, T=None):
    """Initial growth rate on the stable manifold by bisection on g0. If g0 is too high, consumption outgrows
    capital and z = c/k explodes; if g0 is too low, z collapses to zero."""
    zs, gs = steady_state(r, beta)
    eps, _ = stable_eigen(ut, r, beta)
    T = T or 40.0 / abs(eps)
    lo = max(ut.g_min + 1e-9, -2.0) if np.isfinite(ut.g_min) else -2.0
    hi = 2.0

    gfloor = ut.g_min + 1e-6 if np.isfinite(ut.g_min) else -np.inf

    def fate(g0):
        def ev_hi(t, y): return y[0] - 10 * max(z0, zs)
        def ev_lo(t, y): return min(y[0] - 0.1 * min(z0, zs), y[1] - gfloor)
        ev_hi.terminal = ev_lo.terminal = True
        f = lambda t, y: rhs(t, y, ut, r, beta)
        sol = solve_ivp(f, [0, T], [z0, g0], rtol=1e-11, atol=1e-14, events=(ev_hi, ev_lo), method='LSODA')
        if sol.t_events[0].size: return -1      # z exploded: g0 too high
        if sol.t_events[1].size: return +1      # z collapsed (or g hit its floor): g0 too low
        return -1 if sol.y[0, -1] > zs else +1  # not yet diverged: use the side of the steady state
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = fate(mid)
        if hi - lo < tol:
            return mid
        if f > 0: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def path(ut, r, beta, z0, k0=1.0, T=200.0, n=801):
    """Optimal path from z0 = c0/k0: returns dict with t, z, g, k, c. Uses the saddle path G(z) as a feedback rule
    (forward integration of z' with g = G(z) is stable)."""
    Z, G = saddle_path(ut, r, beta)
    Gf = lambda z: np.interp(z, Z, G)
    t = np.linspace(0, T, n)
    sol = solve_ivp(lambda t, y: [(y[0] + Gf(y[0]) - r) * y[0], (r - y[0]) * y[1]], [0, T], [z0, k0],
                    t_eval=t, rtol=1e-10, atol=1e-13)
    z, k = sol.y
    g = Gf(z)
    return dict(t=t, z=z, g=g, k=k, c=z * k)


def ramsey_crra(gamma, r, beta, k0=1.0, T=200.0, n=801):
    """Ramsey benchmark (CRRA gamma in levels): c/k jumps to r - (r-beta)/gamma; growth (r-beta)/gamma."""
    t = np.linspace(0, T, n)
    g = (r - beta) / gamma
    z = r - g
    k = k0 * np.exp(g * t)
    return dict(t=t, z=z + 0 * t, g=g + 0 * t, k=k, c=z * k)


def welfare(ut, beta, t, g):
    """Discounted utility of a growth path on a grid (trapezoid), truncated at t[-1]."""
    f = np.exp(-beta * t) * ut.u(g)
    return np.trapezoid(f, t)
