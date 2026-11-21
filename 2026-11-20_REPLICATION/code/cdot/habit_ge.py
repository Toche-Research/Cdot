"""Internal habit formation with neoclassical technology (a non-constant interest rate).

Model (Ryder and Heal, 1973, with the utility of Carroll, Overland and Weil, 1997, 2000):
    k' = y(k) - c,   h' = rho (c - h),   U(c, h) = (c / h^gamma)^(1 - sigma) / (1 - sigma)   (ln c - gamma ln h if sigma = 1),
with y(k) = A k^alpha - delta k the net output of cdot.ge.Tech and beta the discount rate.

Three formulations are solved here, so that each can be checked against the others.

1. Original variables (k, h) with lam and eta the current-value prices of k and h:
       U_c = lam - rho eta,   lam' = (beta - y'(k)) lam,   eta' = (beta + rho) eta - U_h;
   the code carries p = lam - rho eta = U_c in the place of eta, which is better conditioned when rho is large.
2. Transformed variables Y = (x, K, g, m) with x = ln h, g = x', K = k + h / rho, m the price of K:
       x' = g,   K' = y(K - e^x / rho) - e^x,   m' = (beta - y'(k)) m,
       F_gg g' = beta F_g + F_x - F_gx g - m e^x (1 + y'(k) / rho),
   with F(x, g) = e^{a x} u(g), a = (1 - gamma)(1 - sigma), u(g) = (1 + g / rho)^(1 - sigma) / (1 - sigma)
   (F = ln(1 + g / rho) + (1 - gamma) x if sigma = 1). Consumption is c = e^x (1 + g / rho).
3. Direct evaluation of the objective on a path of g (piecewise constant), with k integrated forward and no use
   of the maximum principle: `value_of_path`, used to test optimality against other feasible paths and to
   maximize the objective directly.

Steady state: y'(k*) = beta, c* = h* = y(k*) (the modified golden rule), lam* = U_c + rho U_h / (beta + rho),
positive if and only if gamma < 1 + beta / rho.

The ratchet with neoclassical technology (log utility, consumption inherited, rate of decline at most d) is in
`ratchet_path`.
"""
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq, minimize
from cdot import ge


class Habit:
    def __init__(self, gamma, sigma, rho):
        self.gamma, self.sigma, self.rho = float(gamma), float(sigma), float(rho)
        self.a = (1 - self.gamma) * (1 - self.sigma)

    # utility in the original variables
    def U(self, c, h):
        s, g = self.sigma, self.gamma
        if s == 1:
            return np.log(c) - g * np.log(h)
        return (c * h ** (-g)) ** (1 - s) / (1 - s)

    def Uc(self, c, h):
        s, g = self.sigma, self.gamma
        return c ** (-s) * h ** (-g * (1 - s))

    def Uh(self, c, h):
        s, g = self.sigma, self.gamma
        return -g * c ** (1 - s) * h ** (-g * (1 - s) - 1)

    def c_of(self, h, p):
        """Consumption from U_c(c, h) = p."""
        s, g = self.sigma, self.gamma
        return (p * h ** (g * (1 - s))) ** (-1 / s)

    # utility in the transformed variables
    def F(self, x, g):
        s, r = self.sigma, self.rho
        if s == 1:
            return np.log1p(g / r) + (1 - self.gamma) * x
        return np.exp(self.a * x) * (1 + g / r) ** (1 - s) / (1 - s)

    def F_derivs(self, x, g):
        """F_x, F_g, F_gx, F_gg."""
        s, r, a = self.sigma, self.rho, self.a
        q = 1 + g / r
        if s == 1:
            return (1 - self.gamma) + 0 * x, 1 / (r * q), 0 * x, -1 / (r * q) ** 2
        E = np.exp(a * x)
        return (a * E * q ** (1 - s) / (1 - s), E * q ** (-s) / r, a * E * q ** (-s) / r,
                -s * E * q ** (-s - 1) / r ** 2)

    def __repr__(self):
        return f'Habit(gamma={self.gamma}, sigma={self.sigma}, rho={self.rho})'


class GrowthHabit:
    """Utility u(g) of the growth rate of the habit alone, u from cdot.utility: U(c, h) = u(rho (c - h) / h).
    Only formulation 2 applies (F = u(g), F_x = 0). As rho tends to infinity the habit tends to consumption and
    the model tends to the growth-utility model of cdot.ge with the same u."""
    def __init__(self, ut, rho):
        self.ut, self.rho, self.gamma, self.sigma, self.a = ut, float(rho), 1.0, None, 0.0

    def F_derivs(self, x, g):
        du = self.ut.du(g)
        return 0 * x, du, 0 * x, -du / self.ut.Lam(g)

    def __repr__(self):
        return f'GrowthHabit({self.ut}, rho={self.rho})'


def steady_state(par, tech, beta):
    """(k*, h*, lam*, p*), with p = U_c = lam - rho eta; eta* = U_h / (beta + rho)."""
    k = tech.k_of_r(beta)
    h = tech.y(k)
    eta = par.Uh(h, h) / (beta + par.rho)
    p = par.Uc(h, h)
    return np.array([k, h, p + par.rho * eta, p])


def rhs(t, Y, par, tech, beta):
    """Y = (k, h, lam, p) with p = lam - rho eta = U_c, the marginal utility of consumption. In these variables
    eta' = (beta + rho) eta - U_h reads p' = (beta - y'(k)) lam - (beta + rho)(lam - p) + rho U_h."""
    k, h, lam, p = Y
    c = par.c_of(h, p)
    return np.vstack([tech.y(k) - c, par.rho * (c - h), (beta - tech.dy(k)) * lam,
                      (beta - tech.dy(k)) * lam - (beta + par.rho) * (lam - p) + par.rho * par.Uh(c, h)])


def jacobian(par, tech, beta, rel=1e-6):
    """Jacobian of `rhs` at the steady state, by central differences (step relative to each variable)."""
    ss = steady_state(par, tech, beta)
    J = np.zeros((4, 4))
    for j in range(4):
        d = np.zeros(4); d[j] = rel * abs(ss[j])
        J[:, j] = (rhs(0, (ss + d)[:, None], par, tech, beta) - rhs(0, (ss - d)[:, None], par, tech, beta))[:, 0] / (2 * d[j])
    return J


def eigen(par, tech, beta):
    w = np.linalg.eigvals(jacobian(par, tech, beta))
    return w[np.argsort(w.real)]


def half_life(par, tech, beta):
    """ln 2 / |Re| of the slower stable root; nan unless exactly two roots have negative real part."""
    w = eigen(par, tech, beta)
    st = w[w.real < 0]
    return np.log(2) / -st.real.max() if len(st) == 2 else np.nan


def _mesh(T, n, fast):
    """Initial mesh on [0, T]: n points, graded so that the first step is small relative to 1/fast, the largest
    absolute real part of the roots."""
    u = np.linspace(0, 1, n)
    q = max(1.0, np.log10(max(fast * T / n * 20, 1.0)) + 1)     # exponent of the grading
    return T * u ** q


def _linear_guess(J, dev0, t):
    """Deviation from the steady state on the stable subspace of the linearized system, with the first two
    coordinates (the states) equal to dev0 at t = 0. Used as the initial guess of the boundary-value solvers."""
    w, V = np.linalg.eig(J)
    idx = np.where(w.real < 0)[0]
    a = np.linalg.solve(V[:2, idx], np.asarray(dev0, dtype=complex))
    return (V[:, idx] @ (a[:, None] * np.exp(w[idx][:, None] * t[None, :]))).real


def solve_path(par, tech, beta, k0, h0, T=600.0, n=4001, tol=1e-9, guess=None):
    """Formulation 1: boundary-value problem on [0, T] in (k, h, lam, p), terminal point on the stable subspace."""
    ss = steady_state(par, tech, beta)
    S = np.diag(ss)                                             # solve in units of the steady state
    J = jacobian(par, tech, beta)
    Un = ge._unstable_rows(np.linalg.inv(S) @ J @ S)
    if Un.shape[0] != 2:
        raise RuntimeError('the steady state does not have two stable and two unstable roots')
    t = _mesh(T, n, np.abs(np.linalg.eigvals(J).real).max())
    if guess is None:
        Y0 = 1 + _linear_guess(np.linalg.inv(S) @ J @ S, [k0 / ss[0] - 1, h0 / ss[1] - 1], t)
    else:
        Y0 = guess(t) / ss[:, None]

    def f(t, Z):
        return rhs(t, Z * ss[:, None], par, tech, beta) / ss[:, None]

    def bc(Za, Zb):
        return np.concatenate([[Za[0] - k0 / ss[0], Za[1] - h0 / ss[1]], Un @ (Zb - 1)])
    sol = solve_bvp(f, bc, t, Y0, tol=tol, max_nodes=400000)
    if not sol.success:
        raise RuntimeError(sol.message)
    return lambda tt: sol.sol(tt) * ss[:, None]


def path(par, tech, beta, k0, h0, t, **kw):
    """Dictionary of the optimal path on the dates t, formulation 1. If the solver fails from the linear guess
    (it does when rho is large and gamma = 1), it is restarted from the solution of formulation 2 as the initial
    guess; the equations solved are still those of formulation 1 (`restarted` records this)."""
    restarted = False
    try:
        Y = solve_path(par, tech, beta, k0, h0, **kw)(t)
    except RuntimeError:
        restarted = True
        sl = solve_path_log(par, tech, beta, k0, h0, **{a: b for a, b in kw.items() if a != 'guess'})

        def guess(tt):
            x, K, g, m = sl(tt)
            h = np.exp(x); c = h * (1 + g / par.rho)
            return np.vstack([K - h / par.rho, h, m, par.Uc(c, h)])
        Y = solve_path(par, tech, beta, k0, h0, guess=guess, **{a: b for a, b in kw.items() if a != 'guess'})(t)
    k, h, lam, p = Y
    c = par.c_of(h, p)
    return dict(t=t, k=k, h=h, lam=lam, eta=(lam - p) / par.rho, c=c, s=1 - c / (tech.A * k ** tech.alpha),
                restarted=restarted)


# formulation 2 -------------------------------------------------------------------------------------------------
def rhs_log(t, Y, par, tech, beta):
    x, K, g, m = Y
    h = np.exp(x)
    k = K - h / par.rho
    Fx, Fg, Fgx, Fgg = par.F_derivs(x, g)
    dg = (beta * Fg + Fx - Fgx * g - m * h * (1 + tech.dy(k) / par.rho)) / Fgg
    return np.vstack([g, tech.y(k) - h, dg, (beta - tech.dy(k)) * m])


def steady_state_log(par, tech, beta):
    k = tech.k_of_r(beta)
    h = tech.y(k)
    Fx, Fg, _, _ = par.F_derivs(np.log(h), 0.0)
    m = (beta * Fg + Fx) / (h * (1 + beta / par.rho))          # g' = 0 at g = 0
    return np.array([np.log(h), k + h / par.rho, 0.0, float(m)])


def solve_path_log(par, tech, beta, k0, h0, T=600.0, n=4001, tol=1e-9):
    """Formulation 2: boundary-value problem in (x, K, g, m)."""
    ss = steady_state_log(par, tech, beta)
    J = np.zeros((4, 4))
    for j in range(4):
        d = np.zeros(4); d[j] = 1e-6 * max(abs(ss[j]), 1.0)
        J[:, j] = (rhs_log(0, (ss + d)[:, None], par, tech, beta) - rhs_log(0, (ss - d)[:, None], par, tech, beta))[:, 0] / (2 * d[j])
    Un = ge._unstable_rows(J)
    if Un.shape[0] != 2:
        raise RuntimeError('the steady state does not have two stable and two unstable roots')
    t = _mesh(T, n, np.abs(np.linalg.eigvals(J).real).max())
    x0, K0 = np.log(h0), k0 + h0 / par.rho
    Y0 = ss[:, None] + _linear_guess(J, [x0 - ss[0], K0 - ss[1]], t)
    sol = solve_bvp(lambda t, Y: rhs_log(t, Y, par, tech, beta),
                    lambda a, b: np.concatenate([[a[0] - x0, a[1] - K0], Un @ (b - ss)]), t, Y0, tol=tol,
                    max_nodes=400000)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.sol


def path_log(par, tech, beta, k0, h0, t, **kw):
    x, K, g, m = solve_path_log(par, tech, beta, k0, h0, **kw)(t)
    h = np.exp(x); k = K - h / par.rho; c = h * (1 + g / par.rho)
    return dict(t=t, k=k, h=h, c=c, g=g, m=m, s=1 - c / (tech.A * k ** tech.alpha))


# formulation 3: direct evaluation ---------------------------------------------------------------------------------
def value_of_path(par, tech, beta, k0, h0, tg, g, sub=8):
    """Discounted utility of the plan with growth rate of the habit g[..., i] on [tg[i], tg[i+1]), and the path of k.

    g is an array of shape (N,) or (M, N) (M plans at once). x is piecewise linear, so h and c are exact; the
    utility integral over each interval is exact (closed form); k' = y(k) - c is integrated by the classical
    Runge-Kutta scheme with `sub` steps per interval. Returns (value up to tg[-1], k at the nodes, h at the nodes).
    A plan whose capital becomes non-positive, or with g <= -rho somewhere, has value -inf.
    """
    g2 = np.atleast_2d(np.asarray(g, dtype=float))
    r, s, a = par.rho, par.sigma, par.a
    dt = np.diff(tg)
    x = np.log(h0) + np.concatenate([np.zeros((g2.shape[0], 1)), np.cumsum(g2 * dt, axis=1)], axis=1)
    bad = np.any(g2 <= -r, axis=1)
    gs = np.where(g2 <= -r, 0.0, g2)
    disc = np.exp(-beta * tg[:-1])
    if s == 1:
        b = 1 - par.gamma
        e1 = -np.expm1(-beta * dt) / beta                                   # integral of e^{-beta tau}
        e2 = (1 - np.exp(-beta * dt) * (1 + beta * dt)) / beta ** 2         # integral of tau e^{-beta tau}
        val = np.sum(disc * ((np.log1p(gs / r) + b * x[:, :-1]) * e1 + b * gs * e2), axis=1)
    else:
        q = a * gs - beta
        e1 = np.where(np.abs(q) > 1e-12, np.expm1(q * dt) / np.where(np.abs(q) > 1e-12, q, 1.0), dt)
        val = np.sum(disc * np.exp(a * x[:, :-1]) * (1 + gs / r) ** (1 - s) / (1 - s) * e1, axis=1)
    k = np.empty_like(x); k[:, 0] = k0
    kk = np.full(g2.shape[0], float(k0))
    y = lambda z: tech.y(np.maximum(z, 1e-300))
    for i in range(len(dt)):
        hs = dt[i] / sub
        gi, xi = gs[:, i], x[:, i]
        ci = lambda tau: np.exp(xi + gi * tau) * (1 + gi / r)
        for j in range(sub):
            tau = j * hs
            k1 = y(kk) - ci(tau)
            k2 = y(kk + 0.5 * hs * k1) - ci(tau + 0.5 * hs)
            k3 = y(kk + 0.5 * hs * k2) - ci(tau + 0.5 * hs)
            k4 = y(kk + hs * k3) - ci(tau + hs)
            kk = kk + hs * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            bad |= ~(kk > 0)
            kk = np.where(kk > 0, kk, 1.0)
        k[:, i + 1] = kk
    val = np.where(bad, -np.inf, val)
    if np.ndim(g) == 1:
        return val[0], k[0], np.exp(x[0])
    return val, k, np.exp(x)


def total_value(par, tech, beta, k0, h0, tg, g, sub=8):
    """value_of_path plus a continuation value at tg[-1]: the steady-state value plus the steady-state prices times
    the distance of (k, h) from the steady state. The error of this continuation value is of second order in that
    distance. g of shape (N,) or (M, N)."""
    val, k, h = value_of_path(par, tech, beta, k0, h0, tg, g, sub)
    ks, hs, lam, p = steady_state(par, tech, beta)
    eta = (lam - p) / par.rho
    return val + np.exp(-beta * tg[-1]) * (par.U(hs, hs) / beta + lam * (k[..., -1] - ks) + eta * (h[..., -1] - hs))


def maximize_directly(par, tech, beta, k0, h0, tg, g_start, sub=4, maxiter=3000, eps=1e-6, rounds=30):
    """Maximize total_value over the piecewise-constant growth rates of the habit, from g_start (L-BFGS-B, gradient
    by one-sided differences). No optimality condition is used. An infeasible trial point (capital exhausted) is
    given a value above the last feasible one, so that the line search steps back; the optimizer is restarted from
    its last point until a round improves the objective by less than 1e-13 in relative terms (at most `rounds`
    rounds). Returns the last result; `scale` is the factor by which the objective was divided, `nit_total` the
    number of iterations over all rounds."""
    scale = abs(float(total_value(par, tech, beta, k0, h0, tg, g_start, sub)))
    N = len(g_start)
    last = [0.0]

    def fun(g):
        G = np.vstack([g, g + eps * np.eye(N)])
        v = -total_value(par, tech, beta, k0, h0, tg, G, sub) / scale
        if not np.isfinite(v[0]):
            return last[0] + 1.0, np.zeros(N)
        last[0] = v[0]
        return v[0], np.where(np.isfinite(v[1:]), (v[1:] - v[0]) / eps, 0.0)
    lo = -par.rho * (1 - 1e-6)
    x, prev, nit = np.asarray(g_start, dtype=float), np.inf, 0
    for _ in range(rounds):
        res = minimize(fun, x, jac=True, method='L-BFGS-B', bounds=[(lo, None)] * N,
                       options=dict(maxiter=maxiter, maxfun=10 ** 6, ftol=1e-15, gtol=1e-10, maxcor=50, maxls=60))
        nit += res.nit
        x = res.x
        if prev - res.fun < 1e-13:
            break
        prev = res.fun
    res.scale, res.nit_total = scale, nit
    return res


# ratchet -----------------------------------------------------------------------------------------------------------
def ramsey_policy(tech, beta, kmin_frac=0.2, T=600.0):
    """Log Ramsey consumption on the saddle path as a function of k below the steady state (interpolated)."""
    ks = tech.k_of_r(beta)
    sol = ge.ramsey_path(1.0, tech, beta, kmin_frac * ks, T=T, n=6001)
    t = np.linspace(0, T, 60001)
    k, c = sol.sol(t)
    keep = np.concatenate([[True], np.diff(k) > 1e-13])
    keep &= np.maximum.accumulate(k) == k
    return (lambda kk: np.interp(kk, k[keep], c[keep])), sol


def ratchet_path(d, tech, beta, k0, c0, t, kmin_frac=0.2):
    """Log utility, consumption inherited at c0, growth rate of consumption at least -d.

    Candidate plan: c falls at the rate d until (k, c) reaches the saddle path of the log Ramsey model, and follows
    it afterwards. Returns a dictionary with the path, the date T1 of the junction, and the price psi of
    consumption (the multiplier on the limit) on the first phase, which must be non-positive for the plan to
    satisfy the maximum principle. `feasible` is False if capital reaches kmin_frac k* before the junction.
    """
    ks = tech.k_of_r(beta); cs = tech.y(ks)
    pol, _ = ramsey_policy(tech, beta, kmin_frac)
    gap = lambda tt, y: c0 * np.exp(-d * tt) - pol(y[0])
    gap.terminal, gap.direction = True, -1
    low = lambda tt, y: y[0] - 1.02 * kmin_frac * ks
    low.terminal = True
    if c0 <= pol(k0):
        raise ValueError('inherited consumption is not above the Ramsey saddle path: the limit does not bind')
    s1 = solve_ivp(lambda tt, y: [tech.y(y[0]) - c0 * np.exp(-d * tt)], [0, 5000], [k0], events=[gap, low],
                   rtol=1e-11, atol=1e-13, dense_output=True)
    if len(s1.t_events[0]) == 0:
        return dict(feasible=False)
    T1 = s1.t_events[0][0]; k1 = s1.y_events[0][0][0]
    s2 = ge.ramsey_path(1.0, tech, beta, k1, T=600.0, n=6001)
    k = np.where(t <= T1, s1.sol(np.minimum(t, T1))[0], s2.sol(np.maximum(t - T1, 0))[0])
    c = np.where(t <= T1, c0 * np.exp(-d * t), s2.sol(np.maximum(t - T1, 0))[1])
    # multiplier: psi' = beta psi - 1/c + lam,  lam' = (beta - y'(k)) lam,  psi(T1) = 0, lam(T1) = 1/c(T1)
    c1 = c0 * np.exp(-d * T1)
    back = solve_ivp(lambda tt, y: [beta * y[0] - np.exp(d * tt) / c0 + y[1], (beta - tech.dy(s1.sol(tt)[0])) * y[1]],
                     [T1, 0], [0.0, 1 / c1], rtol=1e-11, atol=1e-14, dense_output=True)
    tt = np.linspace(0, T1, 2001)
    psi = back.sol(tt)[0]
    return dict(feasible=True, t=t, k=k, c=c, s=1 - c / (tech.A * k ** tech.alpha), T1=T1, k1=k1,
                psi_max=psi.max(), psi0=psi[0])


def ratchet_feasible(d, tech, beta, k0, c0):
    """True if the plan in which consumption falls at the rate d from c0 keeps capital positive: on that plan
    capital falls until y(k) = c and rises afterwards, so it is enough that k' reaches zero before k does."""
    up = lambda tt, y: tech.y(y[0]) - c0 * np.exp(-d * tt)
    up.terminal, up.direction = True, 1
    dead = lambda tt, y: y[0] - 1e-6
    dead.terminal = True
    if tech.y(k0) >= c0:
        return True
    s1 = solve_ivp(lambda tt, y: [tech.y(max(y[0], 1e-12)) - c0 * np.exp(-d * tt)], [0, 1e5], [k0], events=[up, dead],
                   rtol=1e-10, atol=1e-13)
    return len(s1.t_events[0]) > 0


def value_of_h_path(par, tech, beta, k0, t, h):
    """Discounted utility on [t[0], t[-1]] of a habit path given on a uniform fine grid, by the midpoint rule:
    c = h + h' / rho at midpoints, k by the midpoint (second-order Runge-Kutta) scheme. Returns (value, k, c at
    midpoints). Used to compare mixtures of paths; all paths compared are evaluated by the same scheme."""
    dt = np.diff(t)
    hm = 0.5 * (h[1:] + h[:-1])
    c = hm + np.diff(h) / (par.rho * dt)
    k = np.empty(len(t)); k[0] = k0
    kk = k0
    for i in range(len(dt)):
        if not kk > 0:
            k[i:] = np.nan
            return -np.inf, k, c
        km = kk + 0.5 * dt[i] * (tech.y(kk) - c[i])
        if not km > 0:
            k[i + 1:] = np.nan
            return -np.inf, k, c
        kk = kk + dt[i] * (tech.y(km) - c[i])
        k[i + 1] = kk
    if np.any(c <= 0) or not kk > 0:
        return -np.inf, k, c
    tm = 0.5 * (t[1:] + t[:-1])
    return np.sum(np.exp(-beta * tm) * par.U(c, hm) * dt), k, c
