"""Tests for the cdot package: fifteen checks of the results the paper states analytically.

Each test compares a numerical solution with a closed form, an identity or a limit taken from the paper,
and asserts agreement to a stated tolerance. Propositions 2 (discounting is necessary) and 3 (jumps) are
proved in the appendix and are not tested here, since neither has numerical content.

Every test is run by the block at the foot of the file, in the order in which it is defined. Run from
code/:  PYTHONPATH=. python3 tests/test_cdot.py
It takes a few tens of seconds; the slowest tests are the ones that solve boundary-value problems and the
one that solves the HJB equation of the uncertainty extension.
"""
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from cdot.utility import CARA, HARA
from cdot import pe, ge, fisher

r, beta = 0.05, 0.03


def test_pe_eigen():
    """The closed-form stable eigenvalue of Proposition 4(ii) is the smallest eigenvalue of the Jacobian,
    and the saddle path slopes downward."""
    for ut in (CARA(0.02), CARA(0.2), HARA(0.5, -0.02)):
        J = pe.jacobian(ut, r, beta)
        w = np.sort(np.linalg.eigvals(J).real)
        eps, slope = pe.stable_eigen(ut, r, beta)
        assert abs(w[0] - eps) < 1e-12, (w, eps)
        assert slope < 0


def test_saddle_vs_bisection():
    """The two ways of finding the initial growth rate agree: interpolation on the stable manifold traced
    backward from the steady state, and bisection on g0 forward from z0."""
    for ut in (CARA(0.05), HARA(0.5, -0.02)):
        Z, G = pe.saddle_path(ut, r, beta)
        for z0 in (0.02, 0.045):
            gi = np.interp(z0, Z, G)
            gb = pe.g0_on_saddle(ut, r, beta, z0)
            assert abs(gi - gb) < 1e-6, (ut, z0, gi, gb)


def test_lagrange_identity():
    """u'(g_t) = const * exp((beta - r) t) k_t along the optimal path (theta = c/k)."""
    for ut in (CARA(0.05), HARA(0.5, -0.02)):
        z0 = 0.045
        g0 = pe.g0_on_saddle(ut, r, beta, z0)
        f = lambda t, y: [(y[0] + y[1] - r) * y[0], float(ut.Lam(y[1])) * (y[0] - beta), (r - y[0]) * y[2]]
        sol = solve_ivp(f, [0, 80], [z0, g0, 1.0], rtol=1e-12, atol=1e-14, t_eval=np.linspace(0, 80, 9))
        ratio = ut.du(sol.y[1]) / (np.exp((beta - r) * sol.t) * sol.y[2])
        assert np.max(np.abs(ratio / ratio[0] - 1)) < 1e-6, ratio


def test_equivalence_finite_horizon():
    """int_0^T e^{-bt} u(g) = psi0 [e^{-bT} ln c_T - ln c_0 + b int e^{-bt} ln c] + int e^{-bt} (u(g) - psi0 g)."""
    ut = CARA(0.05)
    P = pe.path(ut, r, beta, 0.045, T=150, n=30001)
    t, g, c = P['t'], P['g'], P['c']
    lhs = np.trapezoid(np.exp(-beta * t) * ut.u(g), t)
    psi0 = float(ut.du(r - beta))
    lnc = np.log(c)
    rhs = psi0 * (np.exp(-beta * t[-1]) * lnc[-1] - lnc[0] + beta * np.trapezoid(np.exp(-beta * t) * lnc, t)) \
        + np.trapezoid(np.exp(-beta * t) * (ut.u(g) - psi0 * g), t)
    assert abs(lhs - rhs) < 1e-6 * abs(lhs), (lhs, rhs)


def test_fast_limit_is_log():
    """As Lam grows, z = c/k jumps to beta (log utility)."""
    P = pe.path(CARA(50.0), r, beta, 0.045, T=20, n=2001)
    assert abs(P['z'][np.searchsorted(P['t'], 5.0)] - beta) < 1e-4


def test_beta_to_zero():
    """Mirrlees (2004): as beta -> 0, g(0) -> -infinity for given z0."""
    ut = CARA(0.05)
    g0s = [pe.g0_on_saddle(ut, 0.05, b, 0.04) for b in (0.02, 0.005, 0.001)]
    assert g0s[0] > g0s[1] > g0s[2], g0s


def test_fisher_log():
    """Three dates: the numerical optimum matches the closed form for u = ln(1 + g) (Section 2)."""
    for (b, r1, r2, m) in ((0.1, 0.1, 0.1, 1.75), (0.05, 0.03, 0.08, 1.2)):
        u = lambda g: np.log(1 + np.asarray(g))
        num = fisher.optimum(u, b, r1, r2, m)
        cf = fisher.optimum_log(b, r1, r2, m)
        assert abs(num[0] - cf[0]) < 1e-7 and abs(num[1] - cf[1]) < 1e-6, (num, cf)


def test_ge():
    """Neoclassical technology: exactly two stable roots (Proposition 5), the computed path converges to
    the modified golden rule, and it satisfies the system to within 1e-5 on a fine grid."""
    tech = ge.Tech()
    for ut in (CARA(0.05), HARA(0.5, -0.02)):
        w, _ = ge.eigen(ut, tech, beta)
        assert np.sum(w.real < 0) == 2, w
        ss = ge.steady_state(tech, beta)
        sol = ge.solve_path(ut, tech, beta, 0.8 * ss[2], ss[3])
        Y = sol.sol(400.0)
        assert np.max(np.abs(Y - ss) / np.maximum(1, np.abs(ss))) < 1e-3, Y
        # residual of the ODE on a fine grid
        t = np.linspace(0, 300, 3001)
        res = sol.sol(t, 1) - ge.rhs(t, sol.sol(t), ut, tech, beta)
        assert np.max(np.abs(res)) < 1e-5, np.max(np.abs(res))


def test_ge_oscillation_threshold():
    """Complex stable roots iff beta Lam(0) < 4 c* |y''(k*)|."""
    tech = ge.Tech()
    g, th, k, c = ge.steady_state(tech, beta)
    Lbar = 4 * c * abs(tech.d2y(k)) / beta
    for f in (0.9, 0.99, 1.01, 1.1):
        w, _ = ge.eigen(CARA(f * Lbar), tech, beta)
        assert (np.max(np.abs(w.imag)) > 1e-10) == (f < 1), (f, w)


def test_ge_theta_is_consumption_wealth_ratio():
    """theta_t = c_t / W_t, W_t = int_t^inf exp(-int_t^s y'(k)) c_s ds (capital plus human wealth)."""
    tech = ge.Tech(); ut = CARA(0.05)
    ss = ge.steady_state(tech, beta)
    sol = ge.solve_path(ut, tech, beta, 0.8 * ss[2], ss[3], T=600, n=6001)
    t = np.linspace(0, 600, 60001)
    g, th, k, c = sol.sol(t)
    R = cumulative_trapezoid(tech.dy(k), t, initial=0)
    I = cumulative_trapezoid(np.exp(-R) * c, t, initial=0)
    W = (I[-1] - I + np.exp(-R[-1]) * ss[3] / beta) * np.exp(R)
    i = np.searchsorted(t, [0, 10, 50, 200])
    assert np.max(np.abs(th[i] / (c[i] / W[i]) - 1)) < 1e-6


def test_mixed_log_equals_rescaled_growth_model():
    """U = ln c + kappa phi(g) is the pure growth model with Lam(0) = psi/omega: same local dynamics."""
    from cdot.mixed import Mixed
    tech = ge.Tech()
    for om in (0.2, 0.5):
        M = Mixed(1.0, 0.2, om, tech, beta)
        w1 = np.sort_complex(np.linalg.eigvals(M.jacobian()))
        w2 = np.sort_complex(ge.eigen(CARA(0.2 / om), tech, beta)[0])
        assert np.max(np.abs(w1 - w2)) < 1e-6, (w1, w2)


def test_stochastic_small_sigma_and_identity():
    """Uncertainty extension: as sigma -> 0 the stationary z concentrates at beta, and E g = r - sigma^2/2 - E z."""
    from cdot import stochastic as S
    r, beta = 0.05, 0.03
    sol = S.solve_hjb(CARA(1.0), r, beta, 1e-3, n=400, x_hi=np.log(beta) + 3.0)
    m = S.moments(sol, r, beta, 1e-3)
    assert abs(m['mean_z'] - beta) < 2e-4
    sol = S.solve_hjb(CARA(0.2), r, beta, 0.15, n=800, x_hi=np.log(beta) + 3.0)
    m = S.moments(sol, r, beta, 0.15)
    assert abs(m['mean_g'] - (r - 0.5 * 0.15 ** 2 - m['mean_z'])) < 1e-3


def test_scaling_linear_technology():
    """With x = z/beta, Y = (z + g - r)/beta, tau = beta t: (g - r)/beta on the stable manifold depends on z/beta and
    Lam/beta only (CARA), or on sigma and (r - a)/beta (HARA); beta x half-life depends on Lam*/beta only."""
    def scaled(ut, rr, bb, x0=1.5):
        eps, _ = pe.stable_eigen(ut, rr, bb)
        return (pe.g0_on_saddle(ut, rr, bb, x0 * bb) - rr) / bb, bb * np.log(2) / -eps
    for make, cases in ((lambda rr, bb: CARA(0.5 * bb), ((0.05, 0.03), (0.08, 0.02), (0.12, 0.05))),
                        (lambda rr, bb: HARA(0.5, rr - 7 / 3 * bb), ((0.05, 0.03), (0.02, 0.01), (0.10, 0.05)))):
        out = np.array([scaled(make(rr, bb), rr, bb) for rr, bb in cases])
        assert np.max(np.abs(out - out[0])) < 1e-7, out
    # scaled path: x(tau) independent of r and beta at given Lam/beta
    xs = []
    for rr, bb in ((0.05, 0.03), (0.12, 0.05)):
        ut = CARA(0.5 * bb)
        g0 = pe.g0_on_saddle(ut, rr, bb, 1.5 * bb)
        sol = solve_ivp(lambda t, y: pe.rhs(t, y, ut, rr, bb), [0, 2 / bb], [1.5 * bb, g0], rtol=1e-12, atol=1e-15,
                        t_eval=np.array([0.5, 1, 2]) / bb)
        xs.append(sol.y[0] / bb)
    assert np.max(np.abs(xs[0] - xs[1])) < 1e-6, xs


def test_hara_closed_form():
    """HARA with a = r - sigma beta, sigma > 1: z = beta (1+v) F(v), g = a + (sigma-1) beta F(v),
    F(v) = m int_0^1 t^(m-1)/(1+vt) dt, m = sigma/(sigma-1); eps = -(sigma-1) beta, slope -sigma."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    rr, bb = 0.05, 0.03
    for sigma in (2.0, 2.5, 3.0):
        m = sigma / (sigma - 1)
        F = lambda v: m * quad(lambda t: t ** (m - 1) / (1 + v * t), 0, 1, epsabs=1e-14, epsrel=1e-13)[0]
        a = rr - sigma * bb
        ut = HARA(sigma, a)
        eps, slope = pe.stable_eigen(ut, rr, bb)
        assert abs(eps + (sigma - 1) * bb) < 1e-14 and abs(slope + sigma) < 1e-12, (eps, slope)
        Z, G = pe.saddle_path(ut, rr, bb)
        for i in np.searchsorted(Z, (0.01, 0.02, 0.045, 0.055)):   # compare at the computed points (z_i, G_i)
            v = brentq(lambda v: bb * (1 + v) * F(v) - Z[i], -0.999, 500.0, xtol=1e-15)
            gc = a + (sigma - 1) * bb * F(v)
            assert abs(gc - G[i]) < 1e-9, (sigma, Z[i], gc, G[i])
        if sigma == 2.0:                                   # elementary case, w = (g - a)/z = 1/(1 + v)
            for w in (0.3, 1.7):
                zw = 2 * bb * (1 - w + w * np.log(w)) / (1 - w) ** 2
                assert abs(zw - bb * (1 + (1 / w - 1)) * F(1 / w - 1)) < 1e-12, w
                assert abs(a + w * zw - pe.g0_on_saddle(ut, rr, bb, zw)) < 1e-9, w


def test_levy_cost_against_log_bound():
    """Appendix C: with psi0 = u'(r - beta), a levy from the steady state costs the growth consumer more than psi0 times
    the log loss ln(z1/z0); a levy that moves z up to beta from below costs less (Proposition 1 bound)."""
    T, N = 1500.0, 150001
    for L in (0.2, 1.0):
        ut = CARA(L)
        V = lambda z0: pe.welfare(ut, beta, *(lambda P: (P['t'], P['g']))(pe.path(ut, r, beta, z0, T=T, n=N))) \
            + np.exp(-beta * T) * float(ut.u(r - beta)) / beta
        psi0 = float(ut.du(r - beta))
        assert abs(V(beta) - float(ut.u(r - beta)) / beta) < 1e-5
        assert V(0.03) - V(0.04) > psi0 * np.log(0.04 / 0.03)      # from the steady state: more than the level effect
        assert V(0.015) - V(0.03) < psi0 * np.log(0.03 / 0.015)    # toward beta from below: less


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
