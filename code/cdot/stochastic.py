"""Growth utility with a risky return on wealth (extension).

Wealth k earns a risky return:  dk = (r k - c) dt + sigma k dW;  consumption is inherited and moves at the chosen growth
rate, dc = g c dt.  The objective E int e^{-beta t} u(g_t) dt is scale-free, so the value depends on z = c/k only.
With x = ln z (Ito):  dx = (g - r + e^x + sigma^2/2) dt - sigma dW, and the HJB equation is

    beta v(x) = max_g { u(g) + v'(x) (g - r + e^x + sigma^2/2) } + (sigma^2/2) v''(x),   u'(g) = -v'(x).

It is solved by the implicit upwind finite-difference method on a grid in x (Achdou et al. 2022). The stationary density of
x is computed from the same generator (Kolmogorov forward equation), with reflection at both ends; the mass near the top
is negligible (below 1e-13 in every reported case). In the HJB equation the top of the grid is not reflecting: a
Dirichlet value (consumption falling at rate g_pen forever) stands in for the infinite cost of a downward jump.  Benchmarks: log utility of levels (c = beta k, consumption growth = wealth growth) and the
deterministic model (sigma = 0: z* = beta, g* = r - beta).
"""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def solve_hjb(ut, r, beta, sigma, x_lo=None, x_hi=None, n=1200, Delta=50.0, tol=1e-10, maxit=5000, v0=None, g_pen=-1.0):
    """Returns dict with grid x, value v, policy g, drift b, stationary density p (sums to 1 over the grid).

    The iteration stops when the change in v falls below tol, or after maxit sweeps. It does not raise on
    failure to converge: the number of sweeps and the final change are returned as 'it' and 'err', and a
    caller that needs a guarantee should test err against tol.
    """
    zs = beta
    x_lo = np.log(zs) - 4.0 if x_lo is None else x_lo
    x_hi = np.log(zs) + 2.5 if x_hi is None else x_hi
    x = np.linspace(x_lo, x_hi, n)
    h = x[1] - x[0]
    z = np.exp(x)
    s2 = sigma ** 2
    a = -r + z + 0.5 * s2                        # drift of x is g + a(x)

    def g_of(vx):
        vx = np.minimum(vx, -1e-300)
        # u'(g) = -vx; invert numerically for general u (CARA closed form)
        if hasattr(ut, 'psi'):
            return -ut.psi * np.log(-vx)
        lo, hi = np.full_like(vx, max(ut.g_min, -5.0) + 1e-12), np.full_like(vx, 5.0)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            big = ut.du(mid) > -vx
            lo = np.where(big, mid, lo); hi = np.where(big, hi, mid)
        return 0.5 * (lo + hi)

    # initial guess: deterministic steady-state value with growth r - beta forever
    v = np.full(n, float(ut.u(r - beta)) / beta) - 0.5 * (x - np.log(zs)) ** 2 * 0.0 - (x - np.log(zs)) * float(ut.du(r - beta))
    if v0 is not None:
        v = np.interp(x, v0[0], v0[1])
    for it in range(maxit):
        vf = np.empty(n); vb = np.empty(n)
        vf[:-1] = (v[1:] - v[:-1]) / h; vb[1:] = (v[1:] - v[:-1]) / h
        # boundary: use one-sided derivative mirrored (reflecting state constraint handled by upwinding)
        # state constraints (Achdou et al.): at the top the drift cannot be positive, at the bottom it cannot be negative;
        # impose them through the boundary derivatives that correspond to zero drift
        vf[-1] = -ut.du(-a[-1])
        vb[0] = -ut.du(-a[0])
        gf, gb = g_of(vf), g_of(vb)
        bf, bb = gf + a, gb + a
        g0 = -a                                   # zero drift
        # upwinding; where both one-sided choices are admissible (non-concave v), take the larger Hamiltonian
        okf, okb = bf > 0, bb < 0
        Hf = ut.u(gf) + vf * bf; Hb = ut.u(gb) + vb * bb
        If = okf & (~okb | (Hf >= Hb)); Ib = okb & ~If; I0 = ~If & ~Ib
        g = np.where(If, gf, np.where(Ib, gb, g0))
        b = g + a
        uu = ut.u(g)
        # generator: upwind drift plus central diffusion, reflecting ends
        lower = -np.minimum(b, 0) / h + 0.5 * s2 / h ** 2
        upper = np.maximum(b, 0) / h + 0.5 * s2 / h ** 2
        diag = -lower - upper
        diag[0] += lower[0]; lower[0] = 0.0               # reflect at the ends
        diag[-1] += upper[-1]; upper[-1] = 0.0
        A = diags([lower[1:], diag, upper[:-1]], [-1, 0, 1], format='csc')
        B = (diags(np.full(n, 1 / Delta + beta)) - A).tolil()
        rhs_v = uu + v / Delta
        # Top of the grid: a downward jump in consumption is infinitely costly (u' -> infinity as g -> -infinity), so
        # the state may not be reflected there for free. Impose a Dirichlet value: consumption falls at rate g_pen forever.
        B[n - 1, :] = 0.0; B[n - 1, n - 1] = 1.0; rhs_v[n - 1] = float(ut.u(g_pen)) / beta
        vnew = spsolve(B.tocsc(), rhs_v)
        err = np.max(np.abs(vnew - v))
        v = vnew
        if err < tol:
            break
    # stationary density from the same generator (Kolmogorov forward: A' p = 0)
    lam = np.zeros(n); lam[0] = 1.0
    At = A.T.tocsc().tolil()
    rhs = np.zeros(n)
    At[0, :] = 1.0; rhs[0] = 1.0
    p = spsolve(At.tocsc(), rhs)
    p = np.maximum(p, 0); p /= p.sum()
    return dict(x=x, z=z, v=v, g=g, b=b, p=p, it=it, err=err)


def moments(sol, r, beta, sigma):
    """Mean of z and of the consumption growth rate, and the stationary standard deviation of ln z."""
    p, z, g, x = sol['p'], sol['z'], sol['g'], sol['x']
    mx = np.sum(p * x)
    return dict(mean_z=np.sum(p * z), mean_g=np.sum(p * g), sd_lnz=np.sqrt(np.sum(p * (x - mx) ** 2)),
                log_benchmark_g=r - beta - 0.5 * sigma ** 2)   # log utility: E dlnc = (r - beta - sigma^2/2) dt


def simulate(sol, r, beta, sigma, T=20000.0, dt=1 / 52, seed=0, burn=200.0):
    """Simulate x, ln c and ln k; returns annual consumption growth and annual wealth (return) growth."""
    rng = np.random.default_rng(seed)
    x_grid, g_grid = sol['x'], sol['g']
    n = int(T / dt)
    x = np.log(beta); lc = 0.0; lk = lc - x
    per = int(round(1 / dt))
    LC, LK = [], []
    for i in range(n):
        g = np.interp(x, x_grid, g_grid)
        dW = np.sqrt(dt) * rng.standard_normal()
        z = np.exp(x)
        lc += g * dt
        lk += (r - z - 0.5 * sigma ** 2) * dt + sigma * dW
        x = lc - lk
        x = min(max(x, x_grid[0]), x_grid[-1])
        if i % per == 0:
            LC.append(lc); LK.append(lk)
    LC, LK = np.array(LC), np.array(LK)
    b = int(burn)
    return np.diff(LC[b:]), np.diff(LK[b:])
