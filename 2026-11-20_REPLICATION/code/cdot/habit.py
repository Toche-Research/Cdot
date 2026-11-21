"""Comparison of the growth-utility model with an internal-habit model and a ratchet, linear technology.

Three consumers face the same technology, dk/dt = r k - c, and the same rate of time preference beta.
Without risk all three have the long run of log utility: c/k -> beta and consumption grows at r - beta.

(G) Growth utility (the paper): max int e^{-beta t} u(g) dt, g = (dc/dt)/c, with c0 inherited.
    State z = c/k. Optimality: g' = Lam(g)(z - beta), z' = (z + g - r) z  (cdot.pe).

(H) Internal habit with logarithmic utility over c / h^gamma:
        max int e^{-beta t} [ln c - gamma ln h] dt,   dh/dt = rho (c - h),   0 < gamma <= 1,
    with h0 inherited and c a control. Write g_h = (dh/dt)/h = rho (c/h - 1) and
    Ktilde = (rho k + h)/(rho + r). Then
        dKtilde/dt = r Ktilde - h,
        int e^{-beta t} [ln c - gamma ln h] dt = (1 - gamma) ln(h0)/beta + int e^{-beta t} W(g_h) dt + const,
        W(g) = ln(1 + g/rho) + (1 - gamma) g/beta,          const = ln(rho) terms that are zero here,
    so (H) is problem (G) with the habit h in the place of consumption, Ktilde in the place of wealth and
    utility W. W'(g) = 1/(rho + g) + (1 - gamma)/beta, Lam_W(g) = (rho + g) + (1 - gamma)(rho + g)^2/beta,
    floor g > -rho (that is, c > 0). Consumption is c = h (1 + g_h/rho) and jumps when g_h jumps.
    `LogHabit` is W; the solution then uses the same equations as (G). `habit_bvp` solves (H) again from the
    maximum principle in the original variables (k, h, c), without the change of variables, as a check.

(R) Ratchet: log utility of levels, max int e^{-beta t} ln c dt, subject to (dc/dt)/c >= -delta with c0
    inherited. The solution is c_t = max(c0 e^{-delta t}, A e^{(r - beta) t}): consumption falls at the rate
    delta until c/k = beta, at a date T in closed form, and follows the log path from then on.

The module also gives the stable manifold of (G) with the value function attached (`Manifold`), by two
methods that the tests compare.
"""
import numpy as np
from scipy.integrate import solve_ivp, solve_bvp, cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq


# ------------------------------------------------------------------------------------------ utility W
class LogHabit:
    """W(g) = ln(1 + g/rho) + (1 - gamma) g/beta: utility of the growth rate of the habit stock in model (H)."""
    def __init__(self, gamma, rho, beta):
        assert 0.0 <= gamma <= 1.0 and rho > 0
        self.gamma, self.rho, self.beta = gamma, rho, beta
        self.g_min = -rho

    def u(self, g):
        return np.log1p(np.asarray(g) / self.rho) + (1 - self.gamma) * np.asarray(g) / self.beta

    def du(self, g):
        return 1.0 / (self.rho + np.asarray(g)) + (1 - self.gamma) / self.beta

    def Lam(self, g):
        y = self.rho + np.asarray(g)
        return y + (1 - self.gamma) * y ** 2 / self.beta

    def __repr__(self):
        return f'LogHabit(gamma={self.gamma}, rho={self.rho:.6g}, beta={self.beta})'


def habit_tolerance(gamma, rho, r, beta):
    """Lam_W at the balanced growth rate r - beta."""
    y = rho + r - beta
    return y + (1 - gamma) * y ** 2 / beta


def rho_matching(Lam, gamma, r, beta):
    """The rho at which the habit model has the stable eigenvalue of growth utility with tolerance Lam, given
    gamma: the positive root y = rho + r - beta of y + (1 - gamma) y^2/beta = Lam. Returns nan if rho <= 0."""
    if gamma == 1.0:
        y = Lam
    else:
        q = (1 - gamma) / beta
        y = (-1 + np.sqrt(1 + 4 * q * Lam)) / (2 * q)
    rho = y - (r - beta)
    return rho if rho > 0 else np.nan


def eigen(Lam_star, beta):
    """Stable eigenvalue (beta - sqrt(beta^2 + 4 beta Lam*))/2 of Proposition 4(ii)."""
    return (beta - np.sqrt(beta ** 2 + 4 * beta * Lam_star)) / 2


# ------------------------------------------------------------------------- stable manifold with value
class Manifold:
    """Stable manifold g = G(z) of g' = Lam(g)(z - beta), z' = (z + g - r) z on [beta, zmax], with the value
    V(z) = int_0^inf e^{-beta t} u(g_t) dt of the optimal plan from z.

    Method A (used): the system is integrated backward in time from the steady state along the stable
    eigenvector, with V carried as a third variable, dV/dt = beta V - u(g).
    Method B (check, `V_quadrature`): the first-order condition of the Bellman equation gives
    V'(z) = -u'(G(z))/z, so V(z) = u(r - beta)/beta - int_beta^z u'(G(s))/s ds.
    """
    def __init__(self, ut, r, beta, zmax, h=1e-7, rtol=1e-12, atol=1e-15, max_step=0.25, side=+1):
        self.ut, self.r, self.beta = ut, r, beta
        gs = r - beta
        L = float(ut.Lam(gs))
        eps = eigen(L, beta)
        slope = L / eps
        self.eps, self.slope = eps, slope
        Vs = float(ut.u(gs)) / beta
        dV = -float(ut.du(gs)) / beta            # V'(beta) = -u'(g*)/beta
        y0 = [beta + side * h, gs + side * h * slope, Vs + side * h * dV]
        floor = ut.g_min + 1e-9 if np.isfinite(ut.g_min) else -np.inf

        def f(t, y):
            z, g, V = y
            return [-(z + g - r) * z, -float(ut.Lam(g)) * (z - beta), -(beta * V - float(ut.u(g)))]

        def stop(t, y):
            return (zmax - y[0]) if side > 0 else (y[0] - zmax)
        stop.terminal = True

        def stop_floor(t, y):
            return y[1] - floor if np.isfinite(floor) else 1.0
        stop_floor.terminal = True
        sol = solve_ivp(f, [0, 1e6], y0, method='LSODA', rtol=rtol, atol=atol, max_step=max_step,
                        events=(stop, stop_floor))
        z, g, V = sol.y
        if sol.t_events[0].size:                 # add the end point exactly
            ze, ge_, Ve = sol.y_events[0][0]
            z, g, V = np.append(z, ze), np.append(g, ge_), np.append(V, Ve)
        z = np.concatenate([[beta], z]); g = np.concatenate([[gs], g]); V = np.concatenate([[Vs], V])
        o = np.argsort(z)
        z, g, V = z[o], g[o], V[o]
        keep = np.concatenate([[True], np.diff(z) > 0])
        self.z, self.g, self.Vn = z[keep], g[keep], V[keep]
        self.G = CubicSpline(self.z, self.g)
        self.V = CubicSpline(self.z, self.Vn)
        self.zmax = self.z[-1] if side > 0 else self.z[0]
        self.Vstar = Vs

    def V_quadrature(self, z1, n=200001):
        """Method B: V(z1) from V'(z) = -u'(G(z))/z by the trapezoid rule on n points."""
        s = np.linspace(self.beta, z1, n)
        return self.Vstar - np.trapezoid(self.ut.du(self.G(s)) / s, s)

    def transition(self, z0, T, n):
        """Path from z0: t, z, g and the log of the inherited stock relative to its initial value."""
        t = np.linspace(0, T, n)
        sol = solve_ivp(lambda t, y: [(y[0] + float(self.G(y[0])) - self.r) * y[0], float(self.G(y[0]))],
                        [0, T], [z0, 0.0], t_eval=t, rtol=1e-11, atol=1e-13, method='LSODA')
        z, lnx = sol.y
        return dict(t=t, z=z, g=self.G(z), lnx=lnx)


def shoot_g0(ut, r, beta, z0, iters=60):
    """Initial growth rate from z0 > beta by bisection, without the manifold: if g0 is too low the ratio z
    crosses beta in finite time; if it is too high z turns back up before reaching beta."""
    assert z0 > beta
    lo = max(ut.g_min + 1e-12, -5.0) if np.isfinite(ut.g_min) else -5.0
    hi = r - beta
    T = 60.0 / abs(eigen(float(ut.Lam(r - beta)), beta))

    def low(t, y): return y[0] - beta
    def high(t, y): return y[0] + y[1] - r           # dz/dt = 0
    low.terminal = high.terminal = True
    low.direction, high.direction = -1, +1

    def f(t, y):
        return [(y[0] + y[1] - r) * y[0], float(ut.Lam(y[1])) * (y[0] - beta)]
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if mid + z0 - r >= 0:                        # z would rise at once
            hi = mid
            continue
        sol = solve_ivp(f, [0, T], [z0, mid], method='LSODA', rtol=1e-12, atol=1e-15, events=(low, high))
        if sol.t_events[0].size:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def value_forward(ut, r, beta, z0, n=400001):
    """Third method for V(z0): g0 by bisection (`shoot_g0`), then the system integrated forward in time and the
    discounted utilities added by the trapezoid rule, with the balanced-path tail after the cut. The forward
    path leaves the saddle path eventually; it is cut where z is closest to beta."""
    g0 = shoot_g0(ut, r, beta, z0)
    T = 60.0 / abs(eigen(float(ut.Lam(r - beta)), beta))
    t = np.linspace(0, T, n)
    def away(t, y): return (2 * z0 - y[0]) * (y[0] - 0.5 * beta)
    away.terminal = True
    sol = solve_ivp(lambda t, y: [(y[0] + y[1] - r) * y[0], float(ut.Lam(y[1])) * (y[0] - beta)], [0, T], [z0, g0],
                    t_eval=t, rtol=1e-12, atol=1e-15, method='LSODA', events=away)
    ok = int(np.argmin(np.abs(sol.y[0] - beta)))
    tt, gg = sol.t[:ok + 1], sol.y[1][:ok + 1]
    return np.trapezoid(np.exp(-beta * tt) * ut.u(gg), tt) + np.exp(-beta * tt[-1]) * float(ut.u(r - beta)) / beta, g0


# ------------------------------------------------------------------------------------- growth utility
def growth_response(ut, r, beta, loss, T=400.0, n=40001, man=None):
    """Model (G) after the loss of a fraction `loss` of capital on the balanced path (z = beta before)."""
    z1 = beta / (1 - loss)
    man = man or Manifold(ut, r, beta, z1 * 1.0001)
    P = man.transition(z1, T, n)
    psi0 = float(ut.du(r - beta))
    dV = man.Vstar - float(man.V(z1))
    P.update(c_over_k=P['z'], lnc=P['lnx'], impact=0.0, dV=dV, kVk=psi0, eps=man.eps, man=man,
             chi=1 - np.exp(-dV / psi0))
    return P


# ---------------------------------------------------------------------------------------------- habit
def habit_balanced(rho, r, beta):
    """Balanced path of (H): c/k = beta, h/k = beta rho/(rho + r - beta), c/h = 1 + (r - beta)/rho."""
    return beta, beta * rho / (rho + r - beta), 1 + (r - beta) / rho


def habit_response(gamma, rho, r, beta, loss, T=400.0, n=40001, man=None):
    """Model (H) after the loss of a fraction `loss` of capital on the balanced path, by the change of variables.

    Normalisation: k = 1 and h = h/k* before the loss. Returns t, c/k, ln c relative to consumption before
    the loss, the response of consumption on impact (log change), the loss of value, the marginal value of
    proportional wealth k V_k on the balanced path and the equivalent chi."""
    ut = LogHabit(gamma, rho, beta)
    _, hk, xs = habit_balanced(rho, r, beta)
    h0, k0 = hk, 1.0
    K0 = (rho * k0 + h0) / (rho + r)                    # = h0/beta
    k1 = (1 - loss) * k0
    K1 = (rho * k1 + h0) / (rho + r)
    zt1 = h0 / K1
    man = man or Manifold(ut, r, beta, zt1 * 1.0001)
    P = man.transition(zt1, T, n)
    h = h0 * np.exp(P['lnx'])
    K = h / P['z']
    k = ((rho + r) * K - h) / rho
    c = h * (1 + P['g'] / rho)
    c_before = h0 * xs
    share = rho * k0 / (rho * k0 + h0)                  # d ln Ktilde / d ln k on the balanced path
    kVk = float(ut.du(r - beta)) * share
    dV = man.Vstar - float(man.V(zt1))
    P.update(k=k, h=h, c=c, c_over_k=c / k, lnc=np.log(c / c_before), impact=float(np.log(c[0] / c_before)),
             dV=dV, kVk=kVk, eps=man.eps, man=man, chi=1 - np.exp(-dV / kVk), zt1=zt1, share=share)
    return P


def habit_impact_linear(gamma, rho, r, beta):
    """First-order response of ln c on impact per unit of proportional loss of capital, in closed form:
    d ln c = (Lam*/eps) beta/(rho + r) * loss, with Lam* = habit_tolerance and eps its stable eigenvalue."""
    L = habit_tolerance(gamma, rho, r, beta)
    return (L / eigen(L, beta)) * beta / (rho + r)


def habit_general_balanced(gamma, rho, r, beta, sigma):
    """Balanced path of the habit model with utility (c h^{-gamma})^{1-sigma}/(1-sigma) (log if sigma = 1):
    growth g = (r - beta)/(gamma (1 - sigma) + sigma), x = c/h = 1 + g/rho, y = h/k = (r - g)/x, and the
    scale-free costates q = mu h/N, p = lam k/N with N = h^{(1-gamma)(1-sigma)}."""
    kap = (1 - gamma) * (1 - sigma)
    g = (r - beta) / (gamma * (1 - sigma) + sigma)
    xs = 1 + g / rho
    ys = (r - g) / xs
    qs = -gamma * xs ** (1 - sigma) / (beta + rho + g * (1 - kap))
    ps = (xs ** (-sigma) + rho * qs) / ys
    return g, xs, ys, ps, qs


def _habit_rhs(Y, gamma, rho, r, beta, sigma):
    y, p, q = Y
    kap = (1 - gamma) * (1 - sigma)
    x = (p * y - rho * q) ** (-1.0 / sigma)
    return np.array([y * (rho * (x - 1) - r + x * y),
                     p * (beta - x * y - kap * rho * (x - 1)),
                     q * (beta + rho + rho * (x - 1) * (1 - kap)) + gamma * x ** (1 - sigma)])


def habit_general_eigen(gamma, rho, r, beta, sigma):
    """Eigenvalues of the three-dimensional system in (y, p, q) at the balanced path, by central differences.
    One is negative (y is the only predetermined variable); it is returned first."""
    g, xs, ys, ps, qs = habit_general_balanced(gamma, rho, r, beta, sigma)
    Y0 = np.array([ys, ps, qs])
    J = np.zeros((3, 3))
    for j in range(3):
        d = 1e-6 * max(abs(Y0[j]), 1e-3)
        e = np.zeros(3); e[j] = d
        J[:, j] = (_habit_rhs(Y0 + e, gamma, rho, r, beta, sigma) - _habit_rhs(Y0 - e, gamma, rho, r, beta, sigma)) / (2 * d)
    w = np.linalg.eigvals(J)
    return w[np.argsort(w.real)]


def habit_bvp(gamma, rho, r, beta, loss, T=None, n=4001, tol=1e-10, sigma=1.0):
    """The habit model solved in the original variables, as a check on the change of variables (sigma = 1) and
    as the solver for sigma different from one.

    Utility (c h^{-gamma})^{1-sigma}/(1-sigma), or ln c - gamma ln h if sigma = 1; dk = rk - c, dh = rho(c - h).
    Maximum principle with costates lam (capital) and mu (habit):
        U_c = lam - rho mu,   dlam = (beta - r) lam,   dmu = (beta + rho) mu - U_h.
    In the scale-free variables y = h/k, x = c/h, p = lam k/N, q = mu h/N, N = h^{kap}, kap = (1-gamma)(1-sigma):
        x^{-sigma} = p y - rho q,
        dy = y (rho (x - 1) - r + x y),
        dp = p (beta - x y - kap rho (x - 1)),
        dq = q (beta + rho + rho (x - 1)(1 - kap)) + gamma x^{1-sigma}.
    Boundary conditions: y(0) given; p(T) and q(T) at their balanced-path values. Returns the path, the response
    of ln c on impact and the stable eigenvalue. For sigma different from one the path satisfies the necessary
    conditions and converges to the balanced path; sufficiency is not checked here."""
    g, xs, ys, ps, qs = habit_general_balanced(gamma, rho, r, beta, sigma)
    y0 = ys / (1 - loss)
    eps = habit_general_eigen(gamma, rho, r, beta, sigma)[0].real
    T = T or 25.0 / abs(eps)

    def f(t, Y):
        return np.vstack(_habit_rhs(Y, gamma, rho, r, beta, sigma))

    def bc(Ya, Yb):
        return np.array([Ya[0] - y0, Yb[1] - ps, Yb[2] - qs])

    t = np.linspace(0, T, n)
    e = np.exp(eps * t)
    guess = np.vstack([ys + (y0 - ys) * e, ps + 0 * t, qs + 0 * t])
    sol = solve_bvp(f, bc, t, guess, tol=tol, max_nodes=2000000)
    y, p, q = sol.sol(t)
    x = (p * y - rho * q) ** (-1.0 / sigma)
    return dict(t=t, y=y, x=x, c_over_k=x * y, impact=float(np.log(x[0] / xs)), success=sol.success,
                rms=float(np.max(sol.rms_residuals)), eps=eps, g=g, zs=xs * ys)


def habit_lucas_equivalent(gamma, rho, r, beta, dV, T=4000.0, n=400001):
    """The permanent proportional reduction chi_L of the consumption path of the balanced path, the habit starting
    from its inherited level and following dh = rho (c - h), that lowers the value of (H) by dV. Since the path
    (1 - loss) c*_t is feasible after the loss, chi_L <= loss by construction."""
    gs = r - beta
    t = np.linspace(0, T, n)
    disc = np.exp(-beta * t)

    def cost(chi):
        # with h0 = 1: h*_t = e^{g* t}; h_t = e^{-rho t} + (1 - chi)(e^{g* t} - e^{-rho t})
        lnratio = np.log((1 - chi) + chi * np.exp(-(rho + gs) * t))          # ln(h_t / h*_t)
        return -np.log(1 - chi) / beta + gamma * np.trapezoid(disc * lnratio, t) - dV
    return brentq(cost, 1e-12, 1 - 1e-9, xtol=1e-14)


# -------------------------------------------------------------------------------------------- ratchet
def ratchet_T(z0, delta, r, beta):
    """Date at which the ratchet stops binding, from z0 = c0/k0 in (beta, r + delta):
    1/z0 = (1 - e^{-(delta + r) T})/(delta + r) + e^{-(delta + r) T}/beta."""
    if z0 <= beta:
        return 0.0
    if z0 >= r + delta:
        return np.inf
    E = (1 / z0 - 1 / (delta + r)) / (1 / beta - 1 / (delta + r))
    return -np.log(E) / (delta + r)


def ratchet_response(delta, r, beta, loss, T=400.0, n=40001):
    """Model (R) after the loss of a fraction `loss` of capital on the balanced path."""
    z1 = beta / (1 - loss)
    Ts = ratchet_T(z1, delta, r, beta)
    t = np.linspace(0, T, n)
    lnc = np.where(t < Ts, -delta * t, -delta * Ts + (r - beta) * (t - Ts))
    # k_t on [0, Ts]: k' = r k - c0 e^{-delta t}, k(0) = c0/z1 with c0 = 1
    a = 1.0 / (delta + r)
    k = np.where(t < Ts, (1 / z1 - a) * np.exp(r * t) + a * np.exp(-delta * t), np.exp(lnc) / beta)
    z = np.exp(lnc) / k
    dV = (r - beta + delta) * (1 - np.exp(-beta * Ts)) / beta ** 2
    return dict(t=t, z=z, c_over_k=z, lnc=lnc, impact=0.0, Ts=Ts, dV=dV, kVk=1 / beta,
                chi=1 - np.exp(-beta * dV))


def ratchet_delta_matching(target_time, loss, r, beta):
    """The delta at which c/k - beta is halved at `target_time` after the given loss (a rule for comparing the
    ratchet with the other two models; the ratchet has no eigenvalue, since it reaches beta in finite time)."""
    z1 = beta / (1 - loss)

    def gap(delta):
        P = ratchet_response(delta, r, beta, loss, T=4 * target_time, n=40001)
        ht = half_time(P['t'], P['c_over_k'], beta)
        return (4 * target_time if np.isnan(ht) else ht) - target_time
    lo = max(z1 - r, 0.0) + 1e-6
    return brentq(gap, lo, 5.0, xtol=1e-12)


def log_response(r, beta, loss, T=400.0, n=40001):
    """Log utility of levels with consumption free to jump: c = beta k at once."""
    t = np.linspace(0, T, n)
    return dict(t=t, z=beta + 0 * t, c_over_k=beta + 0 * t, lnc=np.log(1 - loss) + (r - beta) * t,
                impact=float(np.log(1 - loss)), dV=-np.log(1 - loss) / beta, kVk=1 / beta, chi=loss)


# -------------------------------------------------------------------------------------------- summary
def half_time(t, z, beta):
    """First date at which z - beta is half its value just after the loss (linear interpolation)."""
    if abs(z[0] - beta) < 1e-14:
        return 0.0
    gap = (z - beta) / (z[0] - beta)
    i = np.argmax(gap <= 0.5)
    if gap[i] > 0.5:
        return np.nan
    if i == 0:
        return 0.0
    return t[i - 1] + (t[i] - t[i - 1]) * (gap[i - 1] - 0.5) / (gap[i - 1] - gap[i])


def saving_rate(z, r):
    """Saving out of income r k: 1 - c/(r k)."""
    return 1 - z / r
