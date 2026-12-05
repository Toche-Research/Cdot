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

The scheme is of first order in the grid step. `richardson3` extrapolates a moment computed on three grids to a zero
step. `annual_moments` gives the second moments of annual consumption and wealth growth from the generator (no
simulation, no time step); `simulate` (one path) and `simulate_panel` (many paths) simulate the policy with an Euler
step, and are used as checks.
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


def annual_moments(sol, sigma):
    """Second moments of annual consumption growth and annual wealth growth in the stationary state, computed from
    the generator of the grid process, without simulation and without a time step.

    The grid process is the birth-death chain whose generator `solve_hjb` builds from the drift b = sol['b'] (upwind
    drift, central diffusion, reflecting ends); sol['p'] is its stationary distribution. A birth-death chain is
    reversible, so its generator is similar to a symmetric tridiagonal matrix with diagonal -(up + down) and
    off-diagonal sqrt(up_i down_{i+1}); its eigenvalues -mu_j and eigenvectors give every covariance in closed form:

        Cov(f(x_0), h(x_t)) = sum_j f_j h_j exp(-mu_j t),   f_j = sum_i sqrt(p_i) (f_i - E f) Q_ij   (mu_j > 0).

    Over a year, consumption growth is Dc = int_0^1 g(x_t) dt and wealth growth is Dk = Dc - (x_1 - x_0), x = ln z.
    With g_j and x_j the coefficients of g and x, and E_j = exp(-mu_j):

        Var Dc                   = sum_j g_j^2 2 (mu_j - 1 + E_j) / mu_j^2,
        Var (x_1 - x_0)          = sum_j x_j^2 2 (1 - E_j),
        Cov(Dc, x_1 - x_0)       = 0                                   (reversibility),
        Var Dk                   = Var Dc + Var (x_1 - x_0),
        Cov(Dc next year, Dk)    = sum_j g_j^2 (1 - E_j)^2 / mu_j^2 - sum_j g_j x_j (1 - E_j)^2 / mu_j.

    Returns dict(sd_ratio = sqrt(Var Dc / Var Dk), lag_slope = Cov(Dc next year, Dk) / Var Dk, sd_dc, sd_dk,
    sd_lnz (which equals moments()['sd_lnz']), p_err (largest difference between the stationary distribution implied
    by the eigenvector of the zero eigenvalue and sol['p'])). These are moments of the grid process; like the other
    moments they carry an error of first order in the grid step, removed by `richardson3`.
    """
    from scipy.linalg import eigh_tridiagonal
    x, g, b = sol['x'], sol['g'], sol['b']
    h = x[1] - x[0]
    s2 = sigma ** 2
    down = -np.minimum(b, 0) / h + 0.5 * s2 / h ** 2
    up = np.maximum(b, 0) / h + 0.5 * s2 / h ** 2
    down[0] = 0.0; up[-1] = 0.0                         # reflecting ends, as in solve_hjb
    w, Q = eigh_tridiagonal(-(down + up), np.sqrt(up[:-1] * down[1:]))
    mu = -w[:-1]                                        # eigenvalues in ascending order: the last one is zero
    root_p = np.abs(Q[:, -1])
    p = root_p ** 2
    gj = (root_p * (g - np.sum(p * g))) @ Q[:, :-1]
    xj = (root_p * (x - np.sum(p * x))) @ Q[:, :-1]
    E = np.exp(-mu)
    var_dc = np.sum(gj * gj * 2 * (mu - 1 + E) / mu ** 2)
    var_dx = np.sum(xj * xj * 2 * (1 - E))
    var_dk = var_dc + var_dx
    cov_lag = np.sum(gj * gj * (1 - E) ** 2 / mu ** 2) - np.sum(gj * xj * (1 - E) ** 2 / mu)
    return dict(sd_ratio=float(np.sqrt(var_dc / var_dk)), lag_slope=float(cov_lag / var_dk),
                sd_dc=float(np.sqrt(var_dc)), sd_dk=float(np.sqrt(var_dk)), sd_lnz=float(np.sqrt(np.sum(xj * xj))),
                p_err=float(np.abs(p - sol['p']).max()))


def simulate_panel(sol, r, beta, sigma, T=1000.0, seed=0, burn=200.0, paths=2000, steps_per_week=1):
    """The simulation of `simulate` for `paths` independent paths at once (same Euler scheme, same policy by linear
    interpolation, same clipping of x to the grid), each of T years of which the first `burn` are dropped.

    steps_per_week is 1 (the weekly step of `simulate`) or 2. Two standard normal draws are made for every path and
    every week whatever the step, and the weekly step uses their sum, so that runs with the two steps and the same
    seed follow the same Brownian paths; the difference between them is then the effect of the step.

    Returns two arrays of shape (years - 1, paths): annual consumption growth and annual wealth growth of each
    path. The number of annual observations is paths * (T - burn - 1); with the defaults, 1,598,000. The pooled
    statistics are computed from these arrays by `panel_stats`.
    """
    assert steps_per_week in (1, 2)
    rng = np.random.default_rng(seed)
    x_grid, g_grid = sol['x'], sol['g']
    years = int(round(T))
    dt = 1 / (52 * steps_per_week)
    x = np.full(paths, np.log(beta)); lc = np.zeros(paths); lk = lc - x
    LC = np.empty((years, paths)); LK = np.empty((years, paths))
    sq = np.sqrt(1 / 104)
    for y in range(years):
        LC[y] = lc; LK[y] = lk                       # recorded at the start of each year, as in `simulate`
        for _ in range(52):
            N = rng.standard_normal((2, paths))
            for dW in ((sq * (N[0] + N[1]),) if steps_per_week == 1 else (sq * N[0], sq * N[1])):
                g = np.interp(x, x_grid, g_grid)
                z = np.exp(x)
                lc = lc + g * dt
                lk = lk + (r - z - 0.5 * sigma ** 2) * dt + sigma * dW
                x = np.clip(lc - lk, x_grid[0], x_grid[-1])
    b = int(burn)
    return np.diff(LC[b:], axis=0), np.diff(LK[b:], axis=0)


def panel_stats(dc, dk):
    """Pooled statistics of a panel from `simulate_panel`: the ratio of the standard deviation of annual consumption
    growth to that of annual wealth growth, and the slope of the regression (with a constant) of consumption growth
    on wealth growth of the previous year, the pairs being formed within each path."""
    ratio = dc.std() / dk.std()
    y, xlag = dc[1:].ravel(), dk[:-1].ravel()
    slope = np.mean((xlag - xlag.mean()) * (y - y.mean())) / xlag.var()
    return float(ratio), float(slope)


def richardson3(h, s):
    """Limit as h -> 0 of a quantity computed on three grids of steps h[0] > h[1] > h[2], s(h) = s0 + a h + b h^2:
    the value at 0 of the quadratic through the three points. Returns s0 and, for comparison, the two first-order
    extrapolations (from the two coarser grids and from the two finer grids)."""
    h = np.asarray(h, float); s = np.asarray(s, float)
    s0 = float(np.linalg.solve(np.vander(h, 3, increasing=True), s)[0])
    lin = [float((s[i + 1] * h[i] - s[i] * h[i + 1]) / (h[i] - h[i + 1])) for i in (0, 1)]
    return s0, lin
