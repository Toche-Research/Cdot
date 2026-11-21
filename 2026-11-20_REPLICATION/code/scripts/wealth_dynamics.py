"""The time profile of the response of consumption to a shock to wealth, gains and losses: growth utility,
logarithmic internal habit, ratchet and log utility. Draft for a possible application (17 November 2026).

Linear technology, r = 5%, beta = 3% (the paper's values). Each consumer is on the balanced path (c = beta k,
growth r - beta) and wealth changes by a fraction s at date 0 (s < 0: a loss, s > 0: a gain). Reported, for each
model, the response of ln c relative to the balanced path that it would have followed, as a fraction of the
response of the log consumer, ln(1 + s):

    phi(t) = [ln c(t) - ln c_bal(t)] / ln(1 + s).

phi = 1 at every date for log utility of levels (consumption jumps to beta k at once). The script reports phi at
t = 0+, its average over the first quarter (shock at the start of the quarter), and phi at the end of quarters
1, 2, 4, 8 and of year 5.

Calibration of the speed. The tolerance Lambda of growth utility (CARA) is set so that the stable eigenvalue
eps gives a quarterly persistence exp(-|eps|/4) = chi for chi in {0.5, 0.73}. In the linearised model the growth
rate of consumption after a shock decays at the rate |eps|, so that the cumulative response is
(1 + beta/|eps|)(1 - exp(-|eps| t)) (the factor above one: a consumer who adjusts slowly saves more after a gain and
less after a loss than the log consumer, so that long-run wealth moves by more): the reduced form
Delta c_{q+1} = chi Delta c_q + ..., used by Carroll, Otsuka and Slacalek
(2011), who estimate chi between 0.45 and 0.76 (their Table 4; 0.71 in the specification with the most instruments).
Habit: utility ln c - gamma ln h, rho set so that the habit model has the same stable eigenvalue
(cdot.habit.rho_matching), gamma in {1, 0.75, 0.5}. Ratchet: log utility, consumption may not fall faster than at the
rate nu; nu set so that after a loss of 10% the gap c/k - beta halves at ln 2/|eps|, the half-life of the
linearised growth-utility model (cdot.habit.ratchet_delta_matching). After a gain the ratchet consumer jumps at once to the log path
(an upward jump is free), so phi = 1 from t = 0.

Habit with relative risk aversion above one (added 21 November 2026, merged from the former x_wealth_eta.py):
utility (c/h^gamma)^(1-eta)/(1-eta) at the three pairs (gamma, eta) of Carroll, Overland and Weil (2000),
(0.25, 11/3), (0.5, 5), (0.75, 9), with rho set so that the stable eigenvalue of the planar system of the habit
section equals that of growth utility (cdot.habit_eta.rho_for_eps). These rows are computed for chi = 0.73 only, by
phi_habit_eta below (stable manifold, cdot.habit_eta). With these pairs balanced growth is
(r - beta)/(gamma(1 - eta) + eta) = 0.667% and c/k = 4.333% on the balanced path, not r - beta and beta; phi is
still measured against ln(1 + s). The block "Checks of the rows with eta" at the end of the output reports the
eigenvalue from the three-dimensional system (cdot.habit.habit_general_eigen), the same statistics from the
boundary-value solver cdot.habit.habit_bvp, the reproduction of the logarithmic rows at eta = 1, and the largest
difference between the responses to a gain and to a loss.

Writes out/wealth_dynamics.txt and out/tables/tbl_wealth.tex (the rows of the wealth table of the paper).
Run from code/:  PYTHONPATH=. python3 scripts/wealth_dynamics.py
"""
import numpy as np
from cdot import habit as H
from cdot import habit_eta as HE
from cdot.utility import CARA

R, BETA = 0.05, 0.03
out = []


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    out.append(s)


def lam_for_chi(chi, beta=BETA):
    e = -4 * np.log(chi)                        # |eps| per year
    return e + e * e / beta                     # from |eps| = (sqrt(beta^2 + 4 beta Lam) - beta)/2


def phi_growth(Lam, s, T=40.0, n=40001):
    ut = CARA(Lam)
    z1 = BETA / (1 + s)
    man = H.Manifold(ut, R, BETA, z1 * (1.0001 if s < 0 else 0.9999), side=(+1 if s < 0 else -1))
    Q = man.transition(z1, T, n)
    dev = Q['lnx'] - (R - BETA) * Q['t']
    return Q['t'], dev / np.log(1 + s), man.eps


def phi_habit(gamma, rho, s, T=40.0, n=40001):
    ut = H.LogHabit(gamma, rho, BETA)
    _, hk, xs = H.habit_balanced(rho, R, BETA)
    h0, k0 = hk, 1.0
    k1 = (1 + s) * k0
    K1 = (rho * k1 + h0) / (rho + R)
    zt1 = h0 / K1
    man = H.Manifold(ut, R, BETA, zt1 * (1.0001 if s < 0 else 0.9999), side=(+1 if s < 0 else -1))
    Q = man.transition(zt1, T, n)
    h = h0 * np.exp(Q['lnx'])
    c = h * (1 + Q['g'] / rho)
    dev = np.log(c / (h0 * xs)) - (R - BETA) * Q['t']
    return Q['t'], dev / np.log(1 + s), man.eps


COW = ((0.25, 11 / 3), (0.5, 5.0), (0.75, 9.0))    # (gamma, eta) of Carroll, Overland and Weil (2000)


def phi_habit_eta(gamma, eta, rho, s, T=40.0, n=40001):
    """Habit with utility (c/h^gamma)^(1-eta)/(1-eta): the response phi(t) of ln c to a change s in wealth on the
    balanced path, relative to the path without the change, as a fraction of ln(1 + s); the units of phi_habit.
    Computed on the stable manifold of the planar system (cdot.habit_eta.phi_habit_eta). Returns t, phi and the
    stable eigenvalue."""
    t, f, eps, _ = HE.phi_habit_eta(gamma, eta, rho, s, T=T, n=n, r=R, beta=BETA)
    return t, f, eps


def phi_ratchet(delta, s, T=40.0, n=40001):
    t = np.linspace(0, T, n)
    if s > 0:
        return t, np.ones_like(t)
    Q = H.ratchet_response(delta, R, BETA, -s, T=T, n=n)
    dev = Q['lnc'] - (R - BETA) * Q['t']
    return Q['t'], dev / np.log(1 + s)


def summary(t, phi):
    q = 0.25
    first = float(np.trapezoid(phi[t <= q], t[t <= q]) / q)
    at = [float(np.interp(x, t, phi)) for x in (0.25, 0.5, 1.0, 2.0, 5.0)]
    return [float(phi[0]), first] + at


HEAD = '%-34s %7s %7s %7s %7s %7s %7s %7s' % ('model', 't=0+', 'Q0 avg', 'Q1', 'Q2', 'Q4', 'Q8', 'year 5')


TABLE = {}
PATHS = {}                                      # responses of the rows with eta, for the checks at the end


def row(name, vals, key=None):
    if key is not None:
        TABLE[key] = vals
    P('%-34s ' % name + ' '.join('%7.3f' % (v + 0.0) if abs(v) >= 5e-4 else '%7.3f' % 0.0 for v in vals))


P(__doc__.strip().split('\n')[0])
P('r = %.2f, beta = %.2f; phi = response of ln c relative to the balanced path, as a fraction of the log response.' % (R, BETA))
P('Q0 avg: average of phi over the first quarter; Qn: phi at the end of quarter n.')
cases = [('chi = 0.73', lam_for_chi(0.73)), ('chi = 0.50', lam_for_chi(0.50)),
         ('Lambda = 17', 17.0), ('Lambda = 1', 1.0), ('Lambda = 0.2', 0.2)]
for label, Lam in cases:
    for s in (-0.10, -0.01, 0.01, 0.10):
        P('')
        tG, fG, eps = phi_growth(Lam, s)
        P('%s: Lambda = %.3f, stable eigenvalue %.4f per year, quarterly persistence exp(eps/4) = %.3f; shock s = %+.0f%% of wealth'
          % (label, Lam, eps, np.exp(eps / 4), 100 * s))
        P(HEAD)
        row('growth utility', summary(tG, fG), key=(label, s, 'G') if label == 'chi = 0.73' else None)
        for g in (1.0, 0.75, 0.5):
            rho = H.rho_matching(Lam, g, R, BETA)
            if not np.isfinite(rho):
                P('%-34s (no rho > 0 matches)' % ('habit gamma=%.2f' % g))
                continue
            tH, fH, eH = phi_habit(g, rho, s)
            assert abs(eH - eps) < 1e-9 * max(1.0, abs(eps)), (eH, eps)
            row('habit gamma=%.2f rho=%.4g' % (g, rho), summary(tH, fH), key=(label, s, 'H', g, rho) if label == 'chi = 0.73' else None)
        if label == 'chi = 0.73':               # habits with eta > 1, at the same stable eigenvalue
            for g, eta in COW:
                roots = HE.rho_for_eps(g, eta, eps, R, BETA)
                assert len(roots) == 1, (g, eta, roots)
                tE, fE, eE = phi_habit_eta(g, eta, roots[0], s)
                assert abs(eE - eps) < 1e-9 * max(1.0, abs(eps)), (eE, eps)
                row('habit gamma=%.2f eta=%.3g rho=%.4g' % (g, eta, roots[0]), summary(tE, fE),
                    key=(label, s, 'HE', g, eta, roots[0]))
                PATHS[(g, eta, roots[0], s)] = (tE, fE)
        try:
            d = H.ratchet_delta_matching(float(np.log(2) / abs(eps)), 0.10, R, BETA)
            tR, fR = phi_ratchet(d, s)
            row('ratchet nu=%.4g' % d, summary(tR, fR), key=(label, s, 'R', d) if label == 'chi = 0.73' else None)
        except Exception as e:                  # report and go on
            P('%-34s (ratchet not computed: %s)' % ('ratchet', e))
        row('log utility', [1.0] * 7)

# check: the linearised growth model gives phi(t) = 1 - exp(-|eps| t) for a small shock
P('')
P('Check: growth utility, chi = 0.73, s = +0.1%: phi against (1 + beta/|eps|)(1 - exp(-|eps| t)) at t = 0.25, 1, 2')
Lam = lam_for_chi(0.73)
t, f, eps = phi_growth(Lam, 0.001)
for x in (0.25, 1.0, 2.0):
    P('  t = %.2f: phi = %.5f, linear %.5f' % (x, float(np.interp(x, t, f)), (1 + BETA / abs(eps)) * (1 - np.exp(eps * x))))

# checks of the rows with eta (chi = 0.73)
P('')
P('Checks of the rows with eta (chi = 0.73). Balanced growth (r - beta)/(gamma(1-eta)+eta) and c/k = r - growth:')
EPS73 = H.eigen(Lam, BETA)
for g, eta in COW:
    rho = HE.rho_for_eps(g, eta, EPS73, R, BETA)[0]
    b = HE.balanced(g, eta, rho, R, BETA)
    e3 = H.habit_general_eigen(g, rho, R, BETA, eta)
    assert abs(e3[0].real - EPS73) < 1e-5
    P('  gamma = %.2f, eta = %.4f: rho = %.6f (one root in (1e-4, 1e4)); growth %.4f%%, c/k %.4f%%; stable eigenvalue: planar '
      '%.6f, three-dimensional system %.6f; beta > zeta r: %s' % (g, eta, rho, 100 * b['gbar'], 100 * b['zbar'],
                                                               HE.eig_plane(g, eta, rho, R, BETA), e3[0].real, BETA > b['zeta'] * R))
    for s in (-0.10, 0.10):
        tE, fE = PATHS[(g, eta, rho, s)]
        tb, fb, B = HE.phi_habit_bvp(g, eta, rho, s, r=R, beta=BETA)
        dmax = max(abs(a - c) for a, c in zip(summary(tE, fE), summary(tb, fb)))
        assert B['success'] and dmax < 1e-5, (g, eta, s, dmax)
        P('    s = %+.0f%%: phi at 40 years %.4f; boundary-value solver: largest difference over the 7 statistics %.1e'
          % (100 * s, fE[-1], dmax))
    fl, fg = PATHS[(g, eta, rho, -0.10)][1], PATHS[(g, eta, rho, 0.10)][1]
    i = int(np.argmax(np.abs(fl - fg)))
    P('    loss against gain (shocks of 10%%): largest |phi(loss) - phi(gain)| over 0 to 40 years %.4f, at t = %.2f' % (abs(fl[i] - fg[i]), tE[i]))
worst = 0.0
for g in (1.0, 0.75, 0.5):
    rho = H.rho_matching(Lam, g, R, BETA)
    roots = HE.rho_for_eps(g, 1.0, EPS73, R, BETA)
    assert len(roots) == 1 and abs(roots[0] - rho) < 1e-8 * rho
    f2 = {}
    for s in (-0.10, 0.10):
        _, f1, _ = phi_habit(g, rho, s)
        _, f2[s], _ = phi_habit_eta(g, 1.0, rho, s)
        worst = max(worst, float(np.max(np.abs(f1 - f2[s]))))
    P('  eta = 1, gamma = %.2f, rho = %.4f (logarithmic rows): largest |phi(loss) - phi(gain)| %.4f'
      % (g, rho, float(np.max(np.abs(f2[-0.10] - f2[0.10])))))
tl, fl, _ = phi_growth(Lam, -0.10); tg, fg, _ = phi_growth(Lam, 0.10)
P('  growth utility: largest |phi(loss) - phi(gain)| %.4f' % float(np.max(np.abs(fl - fg))))
P('  eta = 1: largest difference over 0 to 40 years between phi_habit (LogHabit manifold) and phi_habit_eta: %.1e' % worst)
assert worst < 1e-5
open('out/wealth_dynamics.txt', 'w').write('\n'.join(out) + '\n')

# LaTeX rows for the table of the paper (chi = 0.73, shocks of -10% and +10% of wealth): phi on impact, averaged over
# the first quarter, and at the end of quarters 1, 2, 4 and 8.
lines = ['% generated by code/scripts/wealth_dynamics.py; do not edit']
def fmt(v):
    return '%.2f' % (v + 0.0) if abs(v) >= 5e-3 else '0'
blocks = []
for s in (-0.10, 0.10):
    word = 'loss' if s < 0 else 'gain'
    rows = []
    for k, v in TABLE.items():
        if k[0] != 'chi = 0.73' or k[1] != s:
            continue
        if k[2] == 'G':
            name = 'Growth utility, %s' % word
        elif k[2] == 'H':
            name = r'Habit, $\gamma=%g$, $\rho=%.3g$, %s' % (k[3], k[4], word)
        elif k[2] == 'HE':
            name = r'Habit, $\gamma=%g$, $\eta=%.3g$, $\rho=%.2f$, %s' % (k[3], k[4], k[5], word)
        else:
            name = 'Ratchet, %s' % word
        rows.append(name + ' & ' + ' & '.join(fmt(x) for x in v[:6]) + r' \\')
    blocks.append(rows)
for i, b in enumerate(blocks):
    if i:
        lines.append(r'\midrule')
    lines += b
import os
os.makedirs('out/tables', exist_ok=True)
open('out/tables/tbl_wealth.tex', 'w').write('\n'.join(lines) + '\n')
print('wrote out/tables/tbl_wealth.tex')
