"""Tests for the cdot package: fifteen checks of the results the paper states analytically, six checks of
the comparison with habit formation and the ratchet (cdot/habit.py, added 16 November 2026), and six checks of the
habit model and the ratchet with neoclassical technology (cdot/habit_ge.py, added the same day).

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
from cdot import habit as hb
from cdot import habit_ge as hg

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


def test_habit_is_growth_model_in_habit_stock():
    """The log internal-habit model is the growth-rate model in the habit stock: the solution by the change of
    variables (h, Ktilde = (rho k + h)/(rho + r), utility W) agrees with the boundary-value solution of the
    maximum principle in the original variables (k, h, c)."""
    for gam in (1.0, 0.5):
        P = hb.habit_response(gam, 0.2, r, beta, 0.25, T=300.0, n=30001)
        B = hb.habit_bvp(gam, 0.2, r, beta, 0.25)
        assert B['success']
        assert abs(P['impact'] - B['impact']) < 1e-8, (gam, P['impact'], B['impact'])
        m = B['t'] <= 300.0
        assert np.max(np.abs(np.interp(B['t'][m], P['t'], P['c_over_k']) - B['c_over_k'][m])) < 1e-7
        # consumption falls on impact, by less than under log utility, and c/k returns to beta from above
        assert np.log(0.75) < P['impact'] < 0
        assert np.all(np.diff(P['c_over_k']) < 1e-12) and abs(P['c_over_k'][-1] - beta) < 1e-8


def test_habit_limits_and_eigenvalue():
    """gamma = 0 is log utility (consumption falls by the fraction lost; chi equals the loss); rho_matching gives
    the eigenvalue of growth utility; the eigenvalue of the original system equals the closed form; and the
    impact response is the closed form to first order in the loss."""
    P = hb.habit_response(0.0, 0.2, r, beta, 0.25, T=300.0, n=30001)
    assert abs(P['impact'] - np.log(0.75)) < 1e-9 and abs(P['chi'] - 0.25) < 1e-8
    for L in (0.2, 1.0):
        for gam in (1.0, 0.5):
            rho = hb.rho_matching(L, gam, r, beta)
            assert abs(hb.habit_tolerance(gam, rho, r, beta) - L) < 1e-12
            w = hb.habit_general_eigen(gam, rho, r, beta, 1.0)
            assert abs(w[0].real - hb.eigen(L, beta)) < 1e-6, (w, hb.eigen(L, beta))
            small = hb.habit_response(gam, rho, r, beta, 1e-4, T=10.0, n=11)
            assert abs(small['impact'] / 1e-4 / hb.habit_impact_linear(gam, rho, r, beta) - 1) < 1e-3


def test_consumption_equivalent_below_loss():
    """The consumption equivalent of the habit model (proportional cut of the balanced consumption path with the
    same loss of value) equals the loss at gamma = 0 and is below it for gamma > 0, because the cut path is
    feasible after the loss; the normalised value loss chi is above the loss in the same cases."""
    P0 = hb.habit_response(0.0, 0.2, r, beta, 0.25, T=10.0, n=11)
    assert abs(hb.habit_lucas_equivalent(0.0, 0.2, r, beta, P0['dV']) - 0.25) < 1e-8
    for gam in (1.0, 0.5):
        rho = hb.rho_matching(0.2, gam, r, beta)
        P = hb.habit_response(gam, rho, r, beta, 0.25, T=10.0, n=11)
        ce = hb.habit_lucas_equivalent(gam, rho, r, beta, P['dV'])
        assert ce < 0.25 < P['chi'], (gam, ce, P['chi'])
        # the cut path with chi = ce has the value of the optimal path after the loss: check by direct quadrature
        t = np.linspace(0, 6000.0, 600001); gs = r - beta
        lnratio = np.log((1 - ce) + ce * np.exp(-(rho + gs) * t))
        assert abs(-np.log(1 - ce) / beta + gam * np.trapezoid(np.exp(-beta * t) * lnratio, t) - P['dV']) < 1e-6


def test_value_by_three_methods_and_levy_ratio():
    """The value of the optimal plan after a 25% loss by three methods, and the ratio of Appendix C (out/levy.txt):
    the growth consumer's loss is 1.074 times psi0 ln(z1/z0) at Lambda = 0.2."""
    ut = CARA(0.2)
    P = hb.growth_response(ut, r, beta, 0.25, T=10.0, n=11)
    man, z1 = P['man'], beta / 0.75
    VA = float(man.V(z1))
    assert abs(VA - man.V_quadrature(z1)) < 1e-9
    VC, g0 = hb.value_forward(ut, r, beta, z1)
    assert abs(VA - VC) < 1e-6 and abs(float(man.G(z1)) - g0) < 1e-9
    assert abs(P['dV'] / (P['kVk'] * np.log(1 / 0.75)) - 1.074) < 5e-4
    assert P['impact'] == 0.0 and P['chi'] > 0.25


def test_ratchet_closed_form():
    """Ratchet: the budget holds on the closed-form path, c/k equals beta when the constraint stops binding, the
    closed-form value loss equals the quadrature, and growth utility with HARA utility and a large sigma
    approaches it."""
    d, loss = 0.02, 0.25
    P = hb.ratchet_response(d, r, beta, loss, T=3000.0, n=1500001)
    t = P['t']
    pv = np.trapezoid(np.exp(-r * t) * np.exp(P['lnc']), t) + np.exp(-r * t[-1]) * np.exp(P['lnc'][-1]) / beta
    assert abs(pv * beta / (1 - loss) - 1) < 1e-7
    i = np.searchsorted(t, P['Ts'])
    assert abs(P['z'][i + 1] - beta) < 1e-9
    gs = r - beta
    U_after = np.trapezoid(np.exp(-beta * t) * P['lnc'], t) + np.exp(-beta * t[-1]) * (P['lnc'][-1] / beta + gs / beta ** 2)
    assert abs(gs / beta ** 2 - U_after - P['dV']) < 1e-6
    Q = hb.growth_response(HARA(400.0, -d), r, beta, loss, T=10.0, n=11)
    assert abs(Q['chi'] - P['chi']) < 1e-3 and abs(Q['g'][0] + d) < 1e-4
    assert not np.isfinite(hb.ratchet_T(r + d + 0.001, d, r, beta))         # no feasible plan above r + delta


def test_habit_sigma_above_one():
    """Habit model with sigma above one: the balanced path is a rest point of the system, one eigenvalue is
    negative, and consumption falls on impact by less than the fraction of capital lost."""
    for gam, sig in ((0.25, 11 / 3), (0.5, 5.0), (0.75, 9.0)):
        g, xs, ys, ps, qs = hb.habit_general_balanced(gam, 0.2, r, beta, sig)
        assert abs(g - (r - beta) / 3) < 1e-12
        assert np.max(np.abs(hb._habit_rhs(np.array([ys, ps, qs]), gam, 0.2, r, beta, sig))) < 1e-12
        w = hb.habit_general_eigen(gam, 0.2, r, beta, sig)
        assert w[0].real < 0 < w[1].real
        B = hb.habit_bvp(gam, 0.2, r, beta, 0.10, sigma=sig)
        assert B['success'] and np.log(0.9) < B['impact'] < 0


# --- internal habit with neoclassical technology (cdot/habit_ge.py), added 16 November 2026 ---------------------------
def _ge_setup():
    tech = ge.Tech(A=1.0, alpha=1 / 3, delta=0.05)
    ks = tech.k_of_r(0.03)
    return tech, 0.03, ks, tech.y(ks)


def test_habit_ge_two_formulations():
    """The steady state is a rest point with two stable roots and a positive price of capital; the path after a
    loss of 20% of capital is the same in the original variables and in (ln h, k + h/rho); c cancels from K'."""
    tech, B, ks, cs = _ge_setup()
    t = np.linspace(0, 200, 2001)
    for gam, sig, rho in ((1.0, 1.0, 0.2), (0.5, 5.0, 0.2), (0.5, 0.5, 0.2), (1.0, 1.0, 17.0)):
        par = hg.Habit(gam, sig, rho)
        ss = hg.steady_state(par, tech, B)
        assert np.max(np.abs(hg.rhs(0, ss[:, None], par, tech, B))) < 1e-12
        assert np.max(np.abs(hg.rhs_log(0, hg.steady_state_log(par, tech, B)[:, None], par, tech, B))) < 1e-12
        assert abs(ss[2] / ss[3] - (1 - gam * rho / (B + rho))) < 1e-12            # lam*/U_c
        w = hg.eigen(par, tech, B)
        assert (w.real < 0).sum() == 2 and np.max(np.abs(np.sort(w.real) + np.sort(w.real)[::-1] - B)) < 1e-6
        P = hg.path(par, tech, B, 0.8 * ks, cs, t)
        Q = hg.path_log(par, tech, B, 0.8 * ks, cs, t)
        assert np.max(np.abs(Q['c'] / P['c'] - 1)) < 1e-8 and np.max(np.abs(Q['k'] / P['k'] - 1)) < 1e-8
        assert P['lam'].min() > 0 and abs(P['k'][-1] / ks - 1) < 1e-4
        K = P['k'] + P['h'] / rho                                                   # K' = y(K - h/rho) - h
        dK = np.gradient(K, t, edge_order=2)
        assert np.max(np.abs(dK - (tech.y(P['k']) - P['h']))[5:-5]) < 2e-3 * np.max(np.abs(dK))
    assert abs(hg.steady_state(hg.Habit(1.5, 1.0, 0.2), tech, B)[2]) > 0 > hg.steady_state(hg.Habit(1.5, 1.0, 0.2), tech, B)[2]


def test_habit_ge_limit_is_growth_utility():
    """With utility u(rho (c - h)/h) the habit model tends to the growth-utility model as rho grows, at the rate
    1/rho; with gamma = sigma = 1 the utility is ln(g + rho) of the growth rate of the habit."""
    tech, B, ks, cs = _ge_setup()
    t = np.linspace(0, 200, 2001)
    g, th, k, c = ge.solve_path(CARA(0.2), tech, B, 0.8 * ks, cs, T=600, n=4001).sol(t)
    s = 1 - c / k ** tech.alpha
    d = []
    for rho in (100.0, 1000.0):
        P = hg.path_log(hg.GrowthHabit(CARA(0.2), rho), tech, B, 0.8 * ks, cs, t)
        d.append(np.max(np.abs(P['s'] - s)[t >= 1]))
        assert -1.5 / rho < P['c'][0] / cs - 1 < 0
    assert d[1] < 2e-5 and 8 < d[0] / d[1] < 12
    P = hg.path_log(hg.Habit(1.0, 1.0, 0.2), tech, B, 0.8 * ks, cs, t)
    Q = hg.path_log(hg.GrowthHabit(HARA(1.0, -0.2), 0.2), tech, B, 0.8 * ks, cs, t)
    assert np.max(np.abs(P['c'] / Q['c'] - 1)) < 1e-10


def test_habit_ge_concavity_of_technology():
    """Phi(K, x) = y(K - e^x/rho) - e^x is midpoint-concave when y' >= -rho (here rho >= delta), and is not concave
    where y' < -rho (determinant of the Hessian negative at rho = 0.02, k = 60)."""
    tech, B, ks, cs = _ge_setup()
    rng = np.random.default_rng(1)
    rho = 0.2
    phi = lambda K, x: tech.y(K - np.exp(x) / rho) - np.exp(x)
    k1, k2 = np.exp(rng.uniform(-3, 5, (2, 20000))); x1, x2 = rng.uniform(-3, 3, (2, 20000))
    K1, K2 = k1 + np.exp(x1) / rho, k2 + np.exp(x2) / rho
    mid = phi(0.5 * (K1 + K2), 0.5 * (x1 + x2))
    assert np.all(mid >= 0.5 * (phi(K1, x1) + phi(K2, x2)) - 1e-9 * (1 + np.abs(mid)))
    assert tech.dy(60.0) < -0.02 and tech.d2y(60.0) * (-1.0) * (1 + tech.dy(60.0) / 0.02) < 0
    # the same failure seen directly: midpoint below the chord in the direction (dK, dx) = (h/rho, 1) at k = 60
    phi2 = lambda K, x: tech.y(K - np.exp(x) / 0.02) - np.exp(x)
    K0 = 60.0 + 1.0 / 0.02
    assert phi2(K0, 0.0) < 0.5 * (phi2(K0 + 50 * 0.05, 0.05) + phi2(K0 - 50 * 0.05, -0.05))


def test_habit_ge_mixtures():
    """Mixing two feasible habit paths in X = h^(1-gamma) gives a feasible path worth at least the mixture of the
    two values, also for sigma < 1; mixing in ln h violates concavity for sigma < 1 and gamma < 1."""
    tech, B, ks, cs = _ge_setup()
    tm = np.linspace(0, 80, 4001)
    par = hg.Habit(0.5, 0.5, 0.2)
    P = hg.path(par, tech, B, 0.8 * ks, cs, tm)
    h1 = P['h'] * np.exp(-0.05 * (1 - np.exp(-tm / 5))); h2 = P['h'] * np.exp(-0.4 * (1 - np.exp(-tm / 5)))
    v1, k1, _ = hg.value_of_h_path(par, tech, B, 0.8 * ks, tm, h1)
    v2, k2, _ = hg.value_of_h_path(par, tech, B, 0.8 * ks, tm, h2)
    assert np.isfinite(v1) and np.isfinite(v2)
    vX, kX, _ = hg.value_of_h_path(par, tech, B, 0.8 * ks, tm, (0.5 * h1 ** 0.5 + 0.5 * h2 ** 0.5) ** 2)
    vL, kL, _ = hg.value_of_h_path(par, tech, B, 0.8 * ks, tm, np.sqrt(h1 * h2))
    assert vX >= 0.5 * (v1 + v2) and np.all(kX >= 0.5 * (k1 + k2) - 1e-12)
    assert vL < 0.5 * (v1 + v2)


def test_habit_ge_direct_maximum():
    """Maximizing the discretized objective directly, from a plan far from the solution, returns the path computed
    from the maximum principle (sigma below one, where the utility is not concave in (c, h) or in (ln h, g))."""
    tech, B, ks, cs = _ge_setup()
    tg = 100.0 * np.linspace(0, 1, 61) ** 2
    par = hg.Habit(0.5, 0.5, 0.2)
    P = hg.path(par, tech, B, 0.8 * ks, cs, tg)
    gb = np.diff(np.log(P['h'])) / np.diff(tg)
    vb = float(hg.total_value(par, tech, B, 0.8 * ks, cs, tg, gb, sub=4))
    R = hg.maximize_directly(par, tech, B, 0.8 * ks, cs, tg, np.where(tg[:-1] < 50, -0.004, 0.0))
    assert np.max(np.abs(R.x - gb)) < 1e-3 and abs(-R.fun * R.scale / vb - 1) < 1e-7


def test_ratchet_ge():
    """Ratchet with neoclassical technology: the plan joins the log Ramsey saddle path, the multiplier on the limit
    is non-positive before the junction, saving falls on impact as under growth utility and peaks above the steady
    state at the junction; below the smallest feasible rate of decline no plan exists."""
    tech, B, ks, cs = _ge_setup()
    t = np.linspace(0, 100, 100001)
    R = hg.ratchet_path(0.02, tech, B, 0.8 * ks, cs, t)
    s_ss = 1 - cs / ks ** tech.alpha
    assert R['feasible'] and R['psi_max'] <= 1e-12 and R['psi0'] < 0
    assert abs(R['s'][0] - (1 - cs / (0.8 * ks) ** tech.alpha)) < 1e-12
    assert abs(t[R['s'].argmax()] - R['T1']) < 2e-3 and R['s'].max() > s_ss + 0.03
    pol, _ = hg.ramsey_policy(tech, B)
    assert abs(cs * np.exp(-0.02 * R['T1']) / pol(R['k1']) - 1) < 1e-8
    assert hg.ratchet_feasible(0.0025, tech, B, 0.8 * ks, cs) and not hg.ratchet_feasible(0.0015, tech, B, 0.8 * ks, cs)



if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('ok', name)
