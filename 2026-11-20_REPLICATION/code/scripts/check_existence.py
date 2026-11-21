"""Numerical checks for audit/review_2026-11-16/EXISTENCE_2026-11-17.md (existence of a converging path that satisfies the maximum
principle in the internal habit problem of Section 8 of the working paper).

Model: k' = y(k) - c, h' = rho (c - h), utility (c/h^gamma)^(1-sigma)/(1-sigma), discount rate beta.

Linear technology y(k) = r k.  With p = rho c/h = rho + g (g the growth rate of the habit stock), theta the ratio
lambda h (1 + r/rho)/M (lambda the shadow value of K = k + h/rho, M = h^zeta (p/rho)^(-sigma)/rho minus the shadow
value of ln h) and z = h/Ktilde, Ktilde = (rho k + h)/(rho + r), the conditions of the maximum principle are

    p'     = (p/sigma) (theta - bhat - a sigma p),      a = 1 - gamma,  bhat = beta + zeta rho,  zeta = a (1 - sigma)
    theta' = theta (theta + gamma p - R),               R = r + rho
    z'     = z (z + p - R).

Blocks (each prints to code/out/check_existence.txt):
  L1  saddle property of the balanced-growth point on a grid (Jacobian by finite differences, and the formula).
  L2  global shape of the stable manifold by backward integration from the balanced-growth point.
  L3  the path built from the manifold satisfies the conditions of the maximum principle in the original variables
      (k, h, psi, lambda_h): forward integration of the original system over a short horizon.
  L4  direct maximisation of the discretised objective without any optimality condition, compared with the manifold.
  N1  neoclassical technology: number of roots with negative real part at the steady state, grid; formula for the
      characteristic polynomial; projection of the stable subspace on the states.
No number from this script is used in the paper. Run: python3 code/scripts/check_existence.py
"""
import itertools
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "check_existence.txt")
_lines = []


def say(s=""):
    print(s)
    _lines.append(s)


# ----------------------------------------------------------------------------------------------------------------
# Linear technology
# ----------------------------------------------------------------------------------------------------------------
class Lin:
    def __init__(self, sigma, gamma, rho, r, beta):
        self.sigma, self.gamma, self.rho, self.r, self.beta = sigma, gamma, rho, r, beta
        self.a = 1.0 - gamma
        self.zeta = self.a * (1.0 - sigma)
        self.D = gamma + sigma * self.a
        self.bhat = beta + self.zeta * rho
        self.R = r + rho
        self.gbar = (r - beta) / self.D
        self.pbar = rho + self.gbar
        self.thbar = self.R - gamma * self.pbar
        self.zbar = r - self.gbar

    def admissible(self):
        # hypotheses of the existence statement: R > 0, -rho < gbar < r (the second is beta > zeta r)
        return self.R > 0 and self.pbar > 0 and self.zbar > 0

    def f(self, p, th, z):
        s = self
        return np.array([(p / s.sigma) * (th - s.bhat - s.a * s.sigma * p),
                         th * (th + s.gamma * p - s.R),
                         z * (z + p - s.R)])

    def jac_formula(self):
        s = self
        return np.array([[-s.a * s.pbar, s.pbar / s.sigma, 0.0],
                         [s.gamma * s.thbar, s.thbar, 0.0],
                         [s.zbar, 0.0, s.zbar]])

    def jac_fd(self):
        x0 = np.array([self.pbar, self.thbar, self.zbar])
        J = np.zeros((3, 3))
        for j in range(3):
            d = 1e-6 * x0[j]
            xp, xm = x0.copy(), x0.copy()
            xp[j] += d
            xm[j] -= d
            J[:, j] = (self.f(*xp) - self.f(*xm)) / (2 * d)
        return J

    def l1(self, p):
        return self.bhat + self.a * self.sigma * p

    def l2(self, p):
        return self.R - self.gamma * p


def branch(m, side, delta=1e-6, rtol=1e-11, atol=1e-13, dense=0):
    """Backward integration of the stable manifold from the balanced-growth point. side = +1: p > pbar (right
    branch, z < zbar); side = -1: p < pbar (left branch, z > zbar). Variables: logs of (p, theta, z). The clock of
    the right branch is slowed by the factor 1/(1 + p) because p reaches infinity in finite backward time when
    gamma < 1. Returns arrays p, theta, z ordered from the balanced-growth point outwards."""
    J = m.jac_formula()
    w, V = np.linalg.eig(J)
    i = int(np.argmin(w.real))
    v = V[:, i].real
    v = v / v[0] * side                      # p-component has the sign of side
    x0 = np.array([m.pbar, m.thbar, m.zbar])
    scale = delta * m.pbar / abs(v[0])
    y0 = np.log(x0 + scale * v)

    def rhs(tau, y):
        p, th, z = np.exp(y)
        d = -np.array([(th - m.bhat - m.a * m.sigma * p) / m.sigma, th + m.gamma * p - m.R, z + p - m.R])
        return d / (1.0 + p) if side > 0 else d

    if side > 0:
        ev = lambda tau, y: y[2] - np.log(1e-9 * m.zbar)          # z has fallen to 1e-9 zbar
    else:
        # p has fallen to 1e-9 pbar and z is within 1e-8 (r + rho) of r + rho
        ev = lambda tau, y: max(y[0] - np.log(1e-9 * m.pbar), np.log(max(1.0 - np.exp(y[2]) / m.R, 1e-300)) - np.log(1e-8))
    ev.terminal = True
    span = 60.0 / abs(w.real[i]) + 1e4 / min(abs(w.real))
    sol = solve_ivp(rhs, (0.0, span * 50), y0, method="LSODA", rtol=rtol, atol=atol, events=ev, max_step=np.inf,
                    dense_output=bool(dense))
    if dense:                                              # the solution on a fine grid, for interpolation
        yy = sol.sol(np.linspace(0.0, sol.t[-1], dense))
        p, th, z = np.exp(yy)
    else:
        p, th, z = np.exp(sol.y)
    return p, th, z, sol.status, abs(w.real[i])


def manifold(m, dense=20000):
    """The whole stable manifold ordered by increasing z: arrays (ln z, p, theta), and the stable root."""
    pR, thR, zR, _, eps = branch(m, +1, dense=dense)
    pL, thL, zL, _, _ = branch(m, -1, dense=dense)
    z = np.concatenate([zR[::-1], zL]); p = np.concatenate([pR[::-1], pL]); th = np.concatenate([thR[::-1], thL])
    keep = np.concatenate([[True], np.diff(z) > 0])
    return np.log(z[keep]), p[keep], th[keep], eps


def at(lz, y, z0):
    """Interpolation of a positive function on the manifold, in logarithms."""
    return float(np.exp(PchipInterpolator(lz, np.log(y))(np.log(z0))))


def check_branch(m):
    """Returns a dict of checks for one parameter set."""
    res = {}
    J = m.jac_formula()
    w = np.linalg.eigvals(J)
    res["n_neg"] = int(np.sum(w.real < 0))
    i = int(np.argmin(w.real))
    eps = w.real[i]
    res["slope"] = -m.gamma * m.thbar / (m.thbar - eps)           # slope d theta/d p of the stable direction
    tol = 1e-9
    for side, name in ((+1, "R"), (-1, "L")):
        p, th, z, status, _ = branch(m, side)
        res[name + "_status"] = status
        # differences in units of the balanced-growth values; a difference of the wrong sign smaller than 1e-11 in
        # these units is rounding (the integration starts 1e-6 pbar away from the balanced-growth point)
        dp, dth, dz = np.diff(p) / m.pbar, np.diff(th) / m.thbar, np.diff(z) / m.zbar
        nz = 1e-11
        if side > 0:
            res["R_monotone"] = bool(np.all(dp > -nz) and np.all(dth < nz) and np.all(dz < nz))
            res["R_region"] = bool(np.all(th < m.l1(p) * (1 + tol)) and np.all(th > m.l2(p) - tol * m.R)
                                   and np.all(th > 0) and np.all(z > m.R - p - tol * m.R))
            res["R_zend"] = z[-1] / m.zbar
            res["R_pend"] = p[-1] / m.pbar
            res["R_thend"] = th[-1] / m.thbar
        else:
            res["L_monotone"] = bool(np.all(dp < nz) and np.all(dth > -nz) and np.all(dz > -nz))
            res["L_region"] = bool(np.all(th > m.l1(p) - tol * m.R) and np.all(th < m.l2(p) * (1 + tol))
                                   and np.all(z < m.R - p + tol * m.R))
            res["L_zend"] = z[-1] / m.R
            res["L_thend"] = th[-1] / m.R
            res["L_pend"] = p[-1] / m.pbar
        # first integral: z (l1(p) - zeta theta) = theta (beta - zeta r)
        fi = z * (m.l1(p) - m.zeta * th) / (th * (m.beta - m.zeta * m.r)) - 1.0
        res[name + "_fi"] = float(np.max(np.abs(fi)))
        res[name + "_zmax"] = float(z.max() / m.R)
    return res


def block_L1():
    say("=" * 100)
    say("L1. Linear technology: saddle property of the balanced-growth point on a grid")
    say("=" * 100)
    sig = [0.05, 0.1, 0.3, 0.5, 0.9, 0.99, 1.0, 1.01, 1.5, 2, 5, 9, 20, 50]
    gam = [0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 1.0]
    rho = [0.001, 0.01, 0.05, 0.2, 1.0, 5.0, 100.0]
    rb = [(0.05, 0.03), (0.0301, 0.03), (0.2, 0.03), (0.05, 0.0499), (0.5, 0.01), (0.03, 0.05), (0.01, 0.2),
          (0.03, 0.03), (-0.01, 0.03), (0.05, 0.0442), (1.0, 0.9)]
    n = n_adm = n_rgb = 0
    bad_count = bad_det = bad_slope = bad_pos = 0
    worst_jac = 0.0
    det_min = np.inf
    det_min_at = None
    for s, g, rh, (r, b) in itertools.product(sig, gam, rho, rb):
        n += 1
        m = Lin(s, g, rh, r, b)
        if not m.admissible():
            continue
        n_adm += 1
        if r > b:
            n_rgb += 1
        if not (m.thbar > 0):
            bad_pos += 1
        J2f = m.jac_formula()[:2, :2]
        J2n = m.jac_fd()[:2, :2]
        worst_jac = max(worst_jac, np.max(np.abs(J2f - J2n)) / np.max(np.abs(J2f)))
        w = np.linalg.eigvals(J2n)
        if not (np.all(np.abs(w.imag) < 1e-12) and np.sum(w.real < 0) == 1 and np.sum(w.real > 0) == 1):
            bad_count += 1
        det_formula = -m.pbar * m.thbar * m.D / m.sigma
        det = np.linalg.det(J2f)
        if abs(det - det_formula) > 1e-9 * abs(det_formula) or det >= 0:
            bad_det += 1
        dn = -det / np.max(np.abs(J2f)) ** 2
        if dn < det_min:
            det_min, det_min_at = dn, (s, g, rh, r, b)
        eps = min(w.real)
        slope = -m.gamma * m.thbar / (m.thbar - eps)
        if not (-m.gamma < slope < 0):
            bad_slope += 1
    say("grid: %d parameter sets; %d satisfy r + rho > 0 and -rho < gbar < r; of these %d have r > beta" % (n, n_adm, n_rgb))
    say("sets with thetabar <= 0: %d" % bad_pos)
    say("largest relative difference between the Jacobian formula and finite differences: %.2e" % worst_jac)
    say("sets without exactly one negative and one positive real root: %d" % bad_count)
    say("sets where det differs from -pbar thetabar D/sigma, or det >= 0: %d" % bad_det)
    say("smallest value of -det/(largest entry)^2: %.3e at (sigma, gamma, rho, r, beta) = %s" % (det_min, det_min_at))
    say("sets where the slope of the stable direction is not in (-gamma, 0): %d" % bad_slope)
    say()


def block_L2():
    say("=" * 100)
    say("L2. Linear technology: global shape of the stable manifold (backward integration)")
    say("=" * 100)
    sig = [0.1, 0.5, 0.9, 1.0, 1.1, 2, 5, 20]
    gam = [0.02, 0.25, 0.5, 0.75, 0.98, 1.0]
    rho = [0.01, 0.2, 1.0, 10.0]
    rb = [(0.05, 0.03), (0.031, 0.03), (0.2, 0.03), (0.05, 0.049), (0.03, 0.05), (0.05, 0.0442)]
    sets = [Lin(s, g, rh, r, b) for s, g, rh, (r, b) in itertools.product(sig, gam, rho, rb)]
    # sets near the boundaries of the parameter set
    near = []
    for s, g, rh, r in [(0.1, 0.02, 0.2, 0.05), (0.5, 0.25, 0.2, 0.05), (0.3, 0.5, 1.0, 0.2), (0.05, 0.001, 0.2, 0.05)]:
        zr = (1 - g) * (1 - s) * r
        for f in (1.01, 1.001):                     # beta just above zeta r  (gbar just below r)
            near.append(Lin(s, g, rh, r, zr * f))
    for s, g, rh, b in [(2.0, 0.5, 0.2, 0.05), (5.0, 0.75, 0.05, 0.2), (0.5, 0.5, 0.2, 0.05), (1.0, 1.0, 0.2, 0.05)]:
        D = g + s * (1 - g)
        for f in (0.99, 0.999):                     # gbar just above -rho: r = beta - f rho D
            near.append(Lin(s, g, rh, b - f * rh * D, b))
    for g in (1e-3, 1e-4):                          # gamma close to zero
        near.append(Lin(2.0, g, 0.2, 0.05, 0.03))
        near.append(Lin(0.5, g, 0.2, 0.05, 0.03))
    for rh in (1e-4, 1e3):                          # rho very small and very large
        near.append(Lin(2.0, 0.5, rh, 0.05, 0.03))
        near.append(Lin(0.5, 1.0, rh, 0.05, 0.03))
    for label, group in (("grid", sets), ("near the boundaries", near)):
        n = n_adm = 0
        fails = {k: 0 for k in ("n_neg", "slope", "R_monotone", "R_region", "L_monotone", "L_region", "R_end",
                                "L_end", "status")}
        worst = {"R_zend": 0.0, "L_zend": 0.0, "L_thend": 0.0, "fi": 0.0, "L_pend": 0.0}
        rmin_pend = np.inf
        failed_sets = []
        for m in group:
            n += 1
            if not m.admissible() or (m.r <= 0 and label == "grid"):
                continue
            n_adm += 1
            c = check_branch(m)
            bad = []
            if c["n_neg"] != 1:
                fails["n_neg"] += 1; bad.append("n_neg")
            if not (-m.gamma < c["slope"] < 0):
                fails["slope"] += 1; bad.append("slope")
            for k in ("R_monotone", "R_region", "L_monotone", "L_region"):
                if not c[k]:
                    fails[k] += 1; bad.append(k)
            if c["R_status"] != 1 or c["L_status"] != 1:
                fails["status"] += 1; bad.append("status")
            if not (c["R_zend"] < 1.01e-9):
                fails["R_end"] += 1; bad.append("R_end")
            if not (abs(c["L_zend"] - 1) < 1.01e-8 and abs(c["L_thend"] - 1) < 1e-6 and c["L_pend"] < 1.01e-9):
                fails["L_end"] += 1; bad.append("L_end")
            worst["R_zend"] = max(worst["R_zend"], c["R_zend"])
            worst["L_zend"] = max(worst["L_zend"], abs(c["L_zend"] - 1))
            worst["L_thend"] = max(worst["L_thend"], abs(c["L_thend"] - 1))
            worst["L_pend"] = max(worst["L_pend"], c["L_pend"])
            worst["fi"] = max(worst["fi"], c["R_fi"], c["L_fi"])
            rmin_pend = min(rmin_pend, c["R_pend"])
            if bad:
                failed_sets.append(((m.sigma, m.gamma, m.rho, m.r, m.beta), bad))
        say("%s: %d parameter sets, %d satisfy the hypotheses and were integrated" % (label, n, n_adm))
        say("  failures: " + ", ".join("%s %d" % kv for kv in fails.items()))
        say("  right branch (p above pbar): z at the end of the integration / zbar, largest: %.3e; "
            "p at the end / pbar, smallest: %.3e" % (worst["R_zend"], rmin_pend))
        say("  left branch (p below pbar): largest |z/(r+rho) - 1| at the end: %.3e; largest |theta/(r+rho) - 1|: %.3e; "
            "largest p/pbar at the end: %.3e" % (worst["L_zend"], worst["L_thend"], worst["L_pend"]))
        say("  first integral z (bhat + a sigma p - zeta theta) = theta (beta - zeta r): largest relative residual %.3e" % worst["fi"])
        for fs in failed_sets[:20]:
            say("  FAILED (sigma, gamma, rho, r, beta) = %s: %s" % fs)
        say()
    # three sets in detail
    say("detail: points of the stable manifold, z/(r+rho) against c/h = p/rho and theta")
    for (s, g, rh, r, b) in [(5.0, 0.5, 0.2, 0.05, 0.03), (0.5, 0.5, 0.2, 0.05, 0.03), (2.0, 1.0, 0.2, 0.05, 0.03)]:
        m = Lin(s, g, rh, r, b)
        lz, p, th, _ = manifold(m)
        say("  sigma %.2f gamma %.2f rho %.2f r %.3f beta %.3f: gbar %.5f, zbar/(r+rho) %.5f, pbar/rho %.5f"
            % (s, g, rh, r, b, m.gbar, m.zbar / m.R, m.pbar / rh))
        for q in (1e-6, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95, 0.999, 0.999999):
            zz = q * m.R
            say("    z/(r+rho) = %-9g  k/h = %-12.6g  c/h = %-14.8g theta = %.8g"
                % (q, (m.R / zz - 1) / rh, at(lz, p, zz) / rh, at(lz, th, zz)))
    say()


def original_rhs(m):
    s, g, rh, r, b = m.sigma, m.gamma, m.rho, m.r, m.beta

    def f(t, y):
        k, h, psi, lh = y
        uc = psi - rh * lh                                 # U_c = c^(-sigma) h^(-gamma (1-sigma))
        c = (uc * h ** (g * (1 - s))) ** (-1.0 / s)
        uh = -g * c ** (1 - s) * h ** (-g * (1 - s) - 1)
        return [r * k - c, rh * (c - h), (b - r) * psi, (b + rh) * lh - uh]
    return f


def block_L3():
    say("=" * 100)
    say("L3. The path built from the manifold satisfies the maximum principle in the original variables")
    say("=" * 100)
    say("Initial point on the manifold at a given z; costates psi = lambda, lambda_h = mu h^(-gamma) + psi/rho;")
    say("forward integration of k' = rk - c, h' = rho(c-h), psi' = (beta-r) psi, lambda_h' = (beta+rho) lambda_h - U_h")
    say("with U_c = psi - rho lambda_h, over the horizon T = 2/|stable root|; compared with the manifold at the z reached.")
    worst = 0.0
    for (s, g, rh, r, b) in [(5.0, 0.5, 0.2, 0.05, 0.03), (0.5, 0.5, 0.2, 0.05, 0.03), (2.0, 1.0, 0.2, 0.05, 0.03),
                             (1.0, 0.75, 0.2, 0.05, 0.03), (9.0, 0.75, 0.2, 0.05, 0.03), (0.3, 0.25, 1.0, 0.1, 0.08)]:
        m = Lin(s, g, rh, r, b)
        lz, p, th, eps = manifold(m)
        for q in (0.02, 0.3, 0.9):
            z0 = q * m.R
            p0 = at(lz, p, z0); th0 = at(lz, th, z0)
            h0 = 1.3
            Kt0 = h0 / z0
            k0 = ((rh + r) * Kt0 - h0) / rh
            M0 = h0 ** m.zeta * (p0 / rh) ** (-s) / rh
            lam0 = th0 * M0 / (h0 * (1 + r / rh))
            mu0 = -M0 * h0 ** (g - 1)                      # shadow value of n
            lh0 = mu0 * h0 ** (-g) + lam0 / rh
            T = 2.0 / eps
            sol = solve_ivp(original_rhs(m), (0, T), [k0, h0, lam0, lh0], method="LSODA", rtol=1e-11, atol=1e-14)
            k, h, psi, lh = sol.y[:, -1]
            c = ((psi - rh * lh) * h ** (g * (1 - s))) ** (-1.0 / s)
            zT = (rh + r) * h / (rh * k + h)
            pT = rh * c / h
            p_man = at(lz, p, zT)
            err = abs(pT / p_man - 1)
            worst = max(worst, err)
            say("  sigma %-4g gamma %-4g rho %-4g r %-5g beta %-5g z0/(r+rho) %-5g: T = %7.2f, z_T/(r+rho) = %.6f, "
                "c/h at T from the original system %.8f, from the manifold %.8f, rel. diff. %.1e"
                % (s, g, rh, r, b, q, T, zT / m.R, pT / rh, p_man / rh, err))
    say("largest relative difference: %.2e" % worst)
    say()


def pmax_of(w, dt, R):
    """Largest p = rho + g on an interval of length dt, from w = Ktilde/h, that keeps Ktilde/h above 1/R at the end
    of the interval. With x = (r - g) dt, w_next = w e^x - dt (e^x - 1)/x is increasing in x; p = 0 is x = R dt."""
    fx = lambda x: w * np.exp(x) - (dt * np.expm1(x) / x if abs(x) > 1e-12 else dt) - 1.0 / R
    if fx(-40.0) > 0:
        return R + 40.0 / dt
    if fx(R * dt) <= 0:                                    # k is zero up to rounding: no consumption is possible
        return 1e-12 * R
    return R - brentq(fx, -40.0, R * dt, xtol=1e-15) / dt


def direct_value(u, m, z0, tgrid, feedback=None):
    """Value of a plan with a constant growth rate of the habit stock on each interval. On interval i,
    p_i = pmax_i / (1 + exp(-u_i)), where pmax_i is the largest value that keeps k >= 0 at the end of the interval,
    so that every u gives an admissible plan. If feedback is a function, p_i = min(feedback(z_i), 0.999 pmax_i) and
    the function returns the corresponding u as well. After the horizon z is held constant. Returns (value, p, u)."""
    s, rh, r, b, zeta, R = m.sigma, m.rho, m.r, m.beta, m.zeta, m.R
    h, w = 1.0, 1.0 / z0                                   # w = Ktilde/h
    val, t = 0.0, 0.0
    ps, us = [], []
    for i in range(len(tgrid) - 1):
        dt = tgrid[i + 1] - tgrid[i]
        pm = pmax_of(w, dt, R)
        if feedback is None:
            p = pm / (1.0 + np.exp(-min(max(u[i], -40.0), 40.0)))
        else:
            p = min(feedback(1.0 / w), 0.999 * pm)
            us.append(np.log(p / (pm - p)))
        g = p - rh
        x = (r - g) * dt
        ps.append(p)
        rate = b - zeta * g
        val += np.exp(-b * t) * h ** zeta * (p / rh) ** (1 - s) / (1 - s) * (-np.expm1(-rate * dt) / rate if abs(rate) > 1e-14 else dt)
        w = w * np.exp(x) - (dt * np.expm1(x) / x if abs(x) > 1e-12 else dt)
        h *= np.exp(g * dt)
        t += dt
        if not (np.isfinite(w) and np.isfinite(val) and w > 0):
            return -1e30, ps, np.array(us)                 # overflow in a trial plan: rejected by the line search
    zT = 1.0 / w
    pc = R - zT                                            # continuation: z constant, growth rate r - z_T
    rate = b - zeta * (r - zT)
    if pc <= 0 or rate <= 0:                               # the continuation has the value minus infinity
        return -1e30, ps, np.array(us)
    val += np.exp(-b * t) * h ** zeta * (pc / rh) ** (1 - s) / (1 - s) / rate
    return val, ps, np.array(us)


def block_L4():
    say("=" * 100)
    say("L4. Direct maximisation of the discretised objective, no optimality condition used")
    say("=" * 100)
    say("Control: the growth rate of the habit stock, constant on each of N = 40 intervals (short at the start); after")
    say("the horizon, 10/|stable root|, the ratio z = h/Ktilde is held constant. State equations and utility are")
    say("integrated in closed form on each interval. Two starting plans: the rule z' = -kappa z (z - zbar), that is")
    say("p = r + rho - z - kappa (z - zbar), with kappa = min(|stable root|/zbar, (r + rho - z0)/(2 (z0 - zbar)));")
    say("and the same plan with independent normal disturbances (standard deviation 1, halved until the value is finite)")
    say("added to the transformed controls. Quasi-Newton method (L-BFGS-B), numerical gradient,")
    say("applied to ln(-V) if sigma > 1 and to -ln V if sigma < 1.")
    say("Compared: c/h on the first interval with the manifold values at the z at the start and at the end of it.")
    N = 40
    worst = 0.0
    for (s, g, rh, r, b) in [(5.0, 0.5, 0.2, 0.05, 0.03), (0.5, 0.5, 0.2, 0.05, 0.03), (2.0, 1.0, 0.2, 0.05, 0.03)]:
        m = Lin(s, g, rh, r, b)
        lz, p, th, eps = manifold(m)
        for q in (0.05, 0.6):
            z0 = q * m.R
            T = 10.0 / eps
            tgrid = T * (np.expm1(np.linspace(0, 5, N + 1)) / np.expm1(5.0))
            dt = tgrid[1]
            obj = lambda u: -direct_value(u, m, z0, tgrid)[0]
            kmax = 0.5 * (m.R - z0) / (z0 - m.zbar) if z0 > m.zbar else 1.0
            out = []
            kappa = min(eps / m.zbar, kmax)                # kappa <= kmax keeps p > 0 from z0 onwards
            fb = lambda z: max(m.R - z - kappa * (z - m.zbar), 1e-6 * m.R)
            _, _, u_rule = direct_value(None, m, z0, tgrid, feedback=fb)
            rng = np.random.default_rng(1)
            noise = rng.normal(size=N)
            for start in ("rule", "disturbed"):
                u0, sd = u_rule, 1.0
                while start == "disturbed":                # halve the disturbance until the plan has a finite value
                    u0 = u_rule + sd * noise
                    if direct_value(u0, m, z0, tgrid)[0] > -1e29:
                        break
                    sd *= 0.5
                v_start, ps0, _ = direct_value(u0, m, z0, tgrid)
                t0 = time.time()
                # the quantity minimised is ln(-V) if sigma > 1 and -ln V if sigma < 1 (a monotone transformation of
                # the value, better conditioned than the value)
                sgn = 1.0 if s > 1 else -1.0
                res = minimize(lambda u: sgn * np.log(sgn * obj(u)), u0, method="L-BFGS-B",
                               options={"maxiter": 5000, "maxfun": 10 ** 6, "ftol": 1e-15, "gtol": 1e-9})
                v, ps, _ = direct_value(res.x, m, z0, tgrid)
                x = (r - (ps[0] - rh)) * dt
                w1 = (1 / z0) * np.exp(x) - dt * np.expm1(x) / x
                p0, p1 = at(lz, p, z0), at(lz, p, 1 / w1)
                lo, hi = min(p0, p1), max(p0, p1)
                gap = max(lo - ps[0], ps[0] - hi, 0.0) / p0
                worst = max(worst, gap)
                out.append(ps[0])
                say("  sigma %-4g gamma %-4g z0/(r+rho) %-5g start: %-9s: first interval %.4f; value of the starting plan %.9g, "
                    "maximised %.9g (%d iterations, %.0f s)" % (s, g, q, start, dt, v_start, v, res.nit, time.time() - t0))
                say("      c/h on the first interval: starting plan %.6f, maximised plan %.6f; manifold at the start of the "
                    "interval %.6f, at its end %.6f; distance outside this range, relative: %.1e"
                    % (ps0[0] / rh, ps[0] / rh, p0 / rh, p1 / rh, gap))
                say("      growth rate of the habit stock on the last interval %.6f; gbar %.6f" % (ps[-1] - rh, m.gbar))
            say("      difference of c/h on the first interval between the two starting plans, relative: %.1e" % abs(out[0] / out[1] - 1))
    say("largest relative distance of c/h on the first interval outside the range of the manifold values: %.2e" % worst)
    say()


# ----------------------------------------------------------------------------------------------------------------
# Neoclassical technology y(k) = A k^alpha - delta k
# ----------------------------------------------------------------------------------------------------------------
def neo_steady(alpha, delta, beta, A=1.0):
    ks = (alpha * A / (beta + delta)) ** (1 / (1 - alpha))
    cs = A * ks ** alpha - delta * ks
    ypp = alpha * (alpha - 1) * A * ks ** (alpha - 2)
    return ks, cs, ypp


def neo_roots(sigma, gamma, rho, beta, alpha=1 / 3, delta=0.05):
    """Roots of the first-order system in the original variables (k, h, psi, lambda_h), Jacobian by finite
    differences. Returns roots, the formula values S, T, and the determinant of the projection of the stable subspace
    on (k, h) (normalised)."""
    ks, cs, ypp = neo_steady(alpha, delta, beta)
    uc = 1.0                                               # utility is multiplied by a constant so that U_c = 1
    lh = -gamma * uc / (beta + rho)                        # at the steady state; the paths do not depend on it
    psi = uc + rho * lh

    def f(y):
        k, h, ps, l = y
        hh = h / cs
        c = cs * ((ps - rho * l) * hh ** (gamma * (1 - sigma))) ** (-1.0 / sigma)
        uh = -gamma * (c / cs) ** (1 - sigma) * hh ** (-gamma * (1 - sigma) - 1)
        yp = alpha * k ** (alpha - 1) - delta
        return np.array([k ** alpha - delta * k - c, rho * (c - h), (beta - yp) * ps, (beta + rho) * l - uh])
    x0 = np.array([ks, cs, psi, lh])
    J = np.zeros((4, 4))
    sc = np.array([ks, cs, uc, uc / (beta + rho)])        # units of the four variables (lambda_h is zero if gamma = 0)
    for j in range(4):                                     # five-point differences
        d = 1e-3 * sc[j] / (1.0 + gamma * (1.0 + sigma) + sigma)   # small relative to the curvature of utility
        e = np.zeros(4); e[j] = d
        J[:, j] = (-f(x0 + 2 * e) + 8 * f(x0 + e) - 8 * f(x0 - e) + f(x0 - 2 * e)) / (12 * d)
    # scale variables so that the eigenvectors are comparable
    Sc = np.diag(1 / sc)
    Js = Sc @ J @ np.linalg.inv(Sc)
    w, V = np.linalg.eig(Js)
    theta = beta + (1 - gamma) * rho
    D = gamma + sigma * (1 - gamma)
    om = -ypp
    S = theta / sigma * (rho * D + om * cs / (rho + beta))
    T = rho * theta * om * cs / sigma
    stable = np.where(w.real < 0)[0]
    proj = np.nan
    if len(stable) == 2:
        B = V[:, stable]
        B = B / np.linalg.norm(B, axis=0)
        proj = abs(np.linalg.det(B[:2, :]))
    return w, S, T, proj, psi


def block_N1():
    say("=" * 100)
    say("N1. Neoclassical technology y = k^alpha - delta k: roots at the steady state")
    say("=" * 100)
    say("Formula: with u = eps (beta - eps), the characteristic polynomial is u^2 + S u + T,")
    say("S = (theta/sigma) (rho D + c |y''|/(rho + beta)), T = rho theta c |y''|/sigma, theta = beta + (1-gamma) rho.")
    sig = [0.05, 0.3, 0.5, 0.9, 1.0, 1.1, 2, 5, 9, 20, 50]
    gam = [0.0, 0.01, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
    rho = [0.001, 0.01, 0.05, 0.2, 1.0, 5.0, 100.0]
    tech = [(1 / 3, 0.05, 0.03), (1 / 3, 0.05, 0.001), (1 / 3, 0.05, 0.3), (0.7, 0.1, 0.03), (0.1, 0.0, 0.05), (1 / 3, 0.05, 2.0)]
    n = bad = 0
    n_complex = 0
    worst_poly = 0.0
    worst_poly_at = None
    dists = []
    min_proj = np.inf
    min_proj_at = None
    for s, g, rh, (al, de, b) in itertools.product(sig, gam, rho, tech):
        n += 1
        w, S, T, proj, psi = neo_roots(s, g, rh, b, al, de)
        if np.sum(w.real < 0) != 2 or np.sum(w.real > 0) != 2:
            bad += 1
        if np.any(np.abs(w.imag) > 1e-9 * np.max(np.abs(w))):
            n_complex += 1
        # formula check: the four roots are beta/2 +- sqrt(beta^2/4 - u), u the two roots of u^2 + S u + T = 0
        uu = np.roots([1.0, S, T]).astype(complex)
        wf = np.concatenate([b / 2 + np.sqrt(b * b / 4 - uu), b / 2 - np.sqrt(b * b / 4 - uu)])
        dist = max(np.min(np.abs(wf - x)) for x in w) / np.max(np.abs(w))
        dists.append(float(dist))
        if dist > worst_poly:
            worst_poly, worst_poly_at = float(dist), (s, g, rh, al, de, b)
        if proj < min_proj:
            min_proj, min_proj_at = proj, (s, g, rh, al, de, b)
    say("gamma in [0, 1]: %d parameter sets; sets without exactly two roots with negative real part: %d; sets with complex roots: %d" % (n, bad, n_complex))
    say("distance between a computed root and the nearest root of the formula, relative to the largest root: median %.2e, "
        "largest %.2e at (sigma, gamma, rho, alpha, delta, beta) = %s (the Jacobian is computed by finite differences and has "
        "entries of very different sizes there)" % (np.median(dists), worst_poly, worst_poly_at))
    say("number of sets with a relative distance above 1e-6: %d" % int(np.sum(np.array(dists) > 1e-6)))
    say("smallest |det| of the projection of the stable subspace on (k, h), unit eigenvectors in relative deviations: %.3e at "
        "(sigma, gamma, rho, alpha, delta, beta) = %s" % (min_proj, min_proj_at))
    # gamma between 1 and 1 + beta/rho
    say("gamma in (1, 1 + beta/rho), where the shadow value of K is positive at the steady state.")
    say("Criterion derived from the formula: exactly two roots with negative real part if and only if")
    say("S > 0 or T > S^2/4 + beta^2 |S|/2; otherwise no root has a negative real part.")
    n = n2 = nS = n_crit = mismatch = n_other = 0
    ex = None
    for s, rh, (al, de, b), f in itertools.product(sig, rho, tech, (0.01, 0.1, 0.5, 0.9, 0.99)):
        g = 1 + f * b / rh
        if g > 50:                                         # finite differences are not reliable for very large gamma
            continue
        n += 1
        w, S, T, proj, psi = neo_roots(s, g, rh, b, al, de)
        nneg = int(np.sum(w.real < 0))
        two = (nneg == 2)
        n2 += two
        nS += (S > 0)
        crit = (S > 0) or (T > S * S / 4 + b * b * abs(S) / 2)
        n_crit += crit
        if crit != two:
            mismatch += 1
        if not two and nneg != 0:
            n_other += 1
        if not two and (ex is None or g < ex[1]):
            ex = (s, g, rh, al, de, b, S, T, w)
    say("  %d sets (gamma at most 50); %d have two roots with negative real part; S > 0 in %d sets; the criterion holds in %d sets; "
        "sets where the criterion and the computed count disagree: %d; sets with a number of stable roots other than 0 or 2: %d"
        % (n, n2, nS, n_crit, mismatch, n_other))
    if ex is not None:
        say("  example without two stable roots (smallest gamma on the grid): sigma %g gamma %.6g rho %g alpha %.4g delta %g beta %g: "
            "S = %.4e, T = %.4e, roots %s" % (ex[0], ex[1], ex[2], ex[3], ex[4], ex[5], ex[6], ex[7], np.array2string(np.sort_complex(ex[8]), precision=5)))
    w, S, T, proj, psi = neo_roots(20.0, 1.1, 0.2, 0.03)
    say("  sigma 20, gamma 1.1, rho 0.2, technology and discount rate of the paper: S = %.4e, T = %.4e, T - S^2/4 - beta^2|S|/2 = %.4e, roots %s"
        % (S, T, T - S * S / 4 - 0.03 ** 2 * abs(S) / 2, np.array2string(np.sort_complex(w), precision=5)))
    say()


if __name__ == "__main__":
    t0 = time.time()
    say("check_existence.py, output of %s" % time.strftime("%Y-%m-%d"))
    say("numpy %s" % np.__version__)
    say()
    block_L1()
    block_L2()
    block_L3()
    block_L4()
    block_N1()
    say("run time %.0f s" % (time.time() - t0))
    with open(OUT, "w") as fh:
        fh.write("\n".join(_lines) + "\n")
