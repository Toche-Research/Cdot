"""Internal habit with relative risk aversion eta, utility (c/h^gamma)^(1-eta)/(1-eta), dh/dt = rho (c - h), with
linear technology: the response of consumption to a change in wealth on the balanced path.

Used by scripts/wealth_dynamics.py for the rows of the wealth table (tbl_wealth.tex) that carry eta. The logarithmic
habit (eta = 1) of the other habit rows is computed there with cdot.habit.Manifold and LogHabit, which have no
counterpart for eta != 1; at eta = 1 the functions below reproduce those rows (checked in wealth_dynamics.py).

The planar system (p, theta) is that of the existence proposition of the habit section (label prop:exist-l,
equation eq:plane), with p = c rho / h, so that dh/dt = (p - rho) h:

    dp/dt     = (p/eta) (theta - betahat - iota eta p),        iota = 1 - gamma, betahat = beta + zeta rho,
    dtheta/dt = theta (theta + gamma p - (r + rho)),           zeta = (1 - gamma)(1 - eta).

    balanced(gamma, eta, rho)        rest point and balanced growth rate (r - beta)/(gamma(1-eta)+eta).
    eig_plane(gamma, eta, rho)       stable eigenvalue, in closed form from the Jacobian at the rest point,
                                     [[-iota pbar, pbar/eta], [gamma thetabar, thetabar]].
    rho_for_eps(gamma, eta, eps)     every rho in (1e-4, 1e4) at which that eigenvalue equals eps.
    PlaneManifold                    the stable manifold theta = Theta(p), by backward integration from the rest
                                     point, with ztilde = h/Ktilde from the first integral (eq:firstint),
                                     Z (betahat + iota eta p - zeta Theta) = Theta (beta - zeta r).
    phi_habit_eta(gamma, eta, rho, s)   response of ln c to a change s in wealth, relative to the path without the
                                     change, divided by ln(1 + s): the units of the wealth table.
    phi_habit_bvp(gamma, eta, rho, s)   the same response from cdot.habit.habit_bvp (original variables); a check.
"""
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from cdot import habit as H

R, BETA = 0.05, 0.03                                # the paper's values, defaults of every function below


def balanced(gamma, eta, rho, r=R, beta=BETA):
    """Balanced path: growth rate gbar, rest point (pbar, thbar) of the planar system, c/k (zbar), zeta, betahat."""
    gbar = (r - beta) / (gamma * (1 - eta) + eta)
    zeta = (1 - gamma) * (1 - eta)
    pbar = rho + gbar
    thbar = (r + rho) - gamma * pbar
    return dict(gbar=gbar, zeta=zeta, pbar=pbar, thbar=thbar, zbar=r - gbar, bhat=beta + zeta * rho)


def eig_plane(gamma, eta, rho, r=R, beta=BETA):
    """Stable eigenvalue of the planar system at the rest point (closed form)."""
    b = balanced(gamma, eta, rho, r, beta)
    iota = 1 - gamma
    tr = b['thbar'] - iota * b['pbar']
    det = -b['pbar'] * b['thbar'] * (gamma * (1 - eta) + eta) / eta
    return (tr - np.sqrt(tr * tr - 4 * det)) / 2


def rho_for_eps(gamma, eta, eps, r=R, beta=BETA):
    """All rho in (1e-4, 1e4) with eig_plane = eps, by a sign scan on 4001 points and brentq."""
    grid = np.logspace(-4, 4, 4001)
    f = np.array([eig_plane(gamma, eta, x, r, beta) - eps for x in grid])
    roots = []
    for i in np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]:
        roots.append(brentq(lambda x: eig_plane(gamma, eta, x, r, beta) - eps, grid[i], grid[i + 1], xtol=1e-14))
    return roots


class PlaneManifold:
    """Stable manifold of the rest point (pbar, thetabar) of the planar system, on the side that the shock needs,
    with ztilde = Z(p) from the first integral. side = +1: p below pbar (after a loss ztilde rises and p falls);
    side = -1: p above pbar. The manifold is integrated until ztilde reaches zt_target."""
    def __init__(self, gamma, eta, rho, zt_target, side, r=R, beta=BETA, h=1e-7):
        self.gamma, self.eta, self.rho, self.r, self.beta = gamma, eta, rho, r, beta
        b = balanced(gamma, eta, rho, r, beta)
        self.b = b
        iota, zeta, bhat, Rr = 1 - gamma, b['zeta'], b['bhat'], r + rho
        J = np.array([[-iota * b['pbar'], b['pbar'] / eta], [gamma * b['thbar'], b['thbar']]])
        w, V = np.linalg.eig(J)
        i = int(np.argmin(w.real))
        self.eps = float(w[i].real)
        v = V[:, i].real
        v = v / v[0]                                    # (1, dtheta/dp)
        self.slope = v[1]
        d = -side * h * b['pbar']                       # move p down if side = +1
        y0 = [b['pbar'] + d, b['thbar'] + d * v[1]]

        def Zof(p, th):
            return th * (beta - zeta * r) / (bhat + iota * eta * p - zeta * th)

        def f(t, y):                                    # backward in time
            p, th = y
            return [-(p / eta) * (th - bhat - iota * eta * p), -th * (th + gamma * p - Rr)]

        def stop(t, y):
            return (zt_target - Zof(y[0], y[1])) * side
        stop.terminal = True
        sol = solve_ivp(f, [0, 1e6], y0, method='LSODA', rtol=1e-12, atol=1e-15, max_step=0.05, events=stop)
        assert sol.t_events[0].size, 'manifold did not reach the target ratio'
        p = np.append(sol.y[0], sol.y_events[0][0][0])
        th = np.append(sol.y[1], sol.y_events[0][0][1])
        p = np.concatenate([[b['pbar']], p]); th = np.concatenate([[b['thbar']], th])
        z = Zof(p, th)
        o = np.argsort(z)
        z, p, th = z[o], p[o], th[o]
        keep = np.concatenate([[True], np.diff(z) > 0])
        self.z, self.p, self.th = z[keep], p[keep], th[keep]
        self.Pz = CubicSpline(self.z, self.p)
        self.zbar_check = float(Zof(b['pbar'], b['thbar']))     # must equal r - gbar

    def transition(self, z0, T, n):
        """Path from ztilde = z0 over [0, T] on n points: t, ztilde, p and ln h (ln h = 0 at t = 0)."""
        t = np.linspace(0, T, n)
        Rr = self.r + self.rho
        sol = solve_ivp(lambda t, y: [y[0] * (y[0] + float(self.Pz(y[0])) - Rr), float(self.Pz(y[0])) - self.rho],
                        [0, T], [z0, 0.0], t_eval=t, rtol=1e-11, atol=1e-13, method='LSODA')
        z, lnh = sol.y
        return dict(t=t, z=z, p=self.Pz(z), lnh=lnh)


def phi_habit_eta(gamma, eta, rho, s, T=40.0, n=40001, r=R, beta=BETA):
    """Wealth changes by the fraction s on the balanced path (k = 1, h inherited). Returns t, phi, the stable
    eigenvalue and the path, where phi(t) = [ln c(t) - ln c on the path without the change] / ln(1 + s)."""
    b = balanced(gamma, eta, rho, r, beta)
    xs = 1 + b['gbar'] / rho                            # c/h on the balanced path
    hk = b['zbar'] / xs                                 # h/k on the balanced path
    h0, k0 = hk, 1.0
    k1 = (1 + s) * k0
    zt1 = h0 / ((rho * k1 + h0) / (rho + r))
    side = +1 if s < 0 else -1
    man = PlaneManifold(gamma, eta, rho, zt1 * (1.0001 if s < 0 else 0.9999), side, r, beta)
    assert abs(man.zbar_check - b['zbar']) < 1e-12
    Q = man.transition(zt1, T, n)
    lnc = Q['lnh'] + np.log(Q['p'] / rho) + np.log(h0)
    dev = lnc - np.log(h0 * xs) - b['gbar'] * Q['t']
    return Q['t'], dev / np.log(1 + s), man.eps, Q


def phi_habit_bvp(gamma, eta, rho, s, n=16001, r=R, beta=BETA):
    """The same response from the boundary-value solver in the original variables (cdot.habit.habit_bvp), resampled
    to a grid with step 0.001 over 19 years so that the first-quarter average covers the whole quarter."""
    B = H.habit_bvp(gamma, rho, r, beta, -s, n=n, sigma=eta)
    t, x = B['t'], B['x']
    xs = 1 + B['g'] / rho
    lnh = cumulative_trapezoid(rho * (x - 1), t, initial=0.0)
    dev = np.log(x / xs) + lnh - B['g'] * t
    t2 = np.linspace(0, 19.0, 19001)
    return t2, np.interp(t2, t, dev) / np.log(1 + s), B
