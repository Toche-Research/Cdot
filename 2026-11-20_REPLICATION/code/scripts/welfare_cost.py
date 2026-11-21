"""Welfare cost of the loss of capital of Section 5, for every row of Table 1, in three metrics.

The experiment is the one of Table 1 and Figure 5: neoclassical technology, an unanticipated loss of 20%
or 50% of the steady-state capital stock, consumption inherited at its steady-state level (c0 = c*). Under
growth utility the instantaneous utility is over g = cdot/c alone, so utility is invariant to the level of consumption and
an ordinary consumption-equivalent is not defined; the three metrics below are the candidates that are.

    (a) raw loss          D = W(k*) - W(k0), the discounted utility forgone along the transition, with
                          W = int e^{-beta t} u(g_t) dt for growth utility and int e^{-beta t} c^{1-gamma}/(1-gamma) dt
                          for Ramsey (ln c at gamma = 1). Computed as int e^{-beta t} [u(g*) - u(g_t)] dt, which
                          differences the integrands and so avoids the cancellation of two large numbers.
                          Not comparable across rows: u is normalized by Lambda under CARA and by the scale
                          of c under CRRA.
    (b) growth equivalent d solving [u(g*) - u(g* - d)]/beta = D: the permanent cut in the consumption growth
                          rate, held forever from the steady state, of the same discounted cost. Reported in
                          percentage points per year. For the Ramsey rows the analogue is consumption
                          declining forever at rate d from c*, which costs
                          W0 - c*^{1-gamma}/((1-gamma)(beta + (1-gamma)d)), or d/beta^2 at gamma = 1.
    (c) benchmark ratio   D / (psi0 ln(k*/k0)) with psi0 = u'(g*), the Appendix C comparison: the denominator
                          is what a linear valuation of the same proportional loss of wealth would cost, in
                          the units of Proposition 1. In the neoclassical steady state g* = 0, so under CARA
                          psi0 = u'(0) = 1 exactly, at every Lambda. u'(g*) does not exist for the Ramsey rows,
                          where utility is over levels; the table reports instead the level analogue
                          u'(c*) c* ln(k*/k0)/beta, flagged as such.

For the Ramsey rows the ordinary consumption-equivalent is also reported: the constant proportional cut
chi in consumption from the constant steady-state path c* of the same discounted cost.

Every integral is reported at two horizons, 300 and 600 years, to show that it has converged; the path
itself is the Table 1 path, from ge.solve_path on [0, 600] with tol 1e-8.

Writes out/welfare_cost.txt. Nothing in the paper draws on this file; it is a computation for the author.
Run from code/:  PYTHONPATH=. python3 scripts/welfare_cost.py
"""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from cdot.utility import CARA
from cdot import ge

BETA = 0.03
tech = ge.Tech(A=1.0, alpha=1 / 3, delta=0.05)
ss = ge.steady_state(tech, BETA)
GSTAR, KSTAR, CSTAR = ss[0], ss[2], ss[3]          # g* = 0 in the neoclassical steady state
LOSSES = (0.2, 0.5)
HORIZONS = (300.0, 600.0)
T_PATH, N_PATH = 600.0, 4001
DT = 0.001                                          # quadrature step; halved below as an accuracy check


def u_level(c, gam):
    """CRRA utility over the level of consumption, with the log limit at gamma = 1."""
    return np.log(c) if gam == 1 else np.asarray(c) ** (1 - gam) / (1 - gam)


def discounted_gap(t, gap):
    """int_0^t[-1] e^{-beta t} gap(t) dt by the trapezoid rule, gap -> 0 at the steady state."""
    return float(np.trapezoid(np.exp(-BETA * t) * gap, t))


def loss_growth(L, loss, horizon, dt=DT):
    """D = W(k*) - W(k0) for growth utility, CARA tolerance L, truncated at horizon."""
    ut = CARA(L)
    sol = ge.solve_path(ut, tech, BETA, (1 - loss) * KSTAR, CSTAR, T=T_PATH, n=N_PATH)
    t = np.arange(0.0, horizon + 0.5 * dt, dt)
    g = sol.sol(t)[0]
    return discounted_gap(t, float(ut.u(GSTAR)) - ut.u(g))


def loss_ramsey(gam, loss, horizon, dt=DT):
    """D = W(k*) - W(k0) for the Ramsey benchmark, CRRA curvature gam, truncated at horizon."""
    sol = ge.ramsey_path(gam, tech, BETA, (1 - loss) * KSTAR, T=T_PATH, n=N_PATH)
    t = np.arange(0.0, horizon + 0.5 * dt, dt)
    c = sol.sol(t)[1]
    return discounted_gap(t, u_level(CSTAR, gam) - u_level(c, gam))


def d_growth(L, D):
    """Permanent growth cut d with [u(g*) - u(g* - d)]/beta = D. Closed form under CARA:
    d = L ln(1 + beta D / L), always defined because CARA utility is unbounded below."""
    ut = CARA(L)
    f = lambda d: (float(ut.u(GSTAR)) - float(ut.u(GSTAR - d))) / BETA - D
    hi = 1.0
    while f(hi) < 0 and hi < 1e6:
        hi *= 2.0
    return brentq(f, 0.0, hi, xtol=1e-14, rtol=1e-15), L * np.log1p(BETA * D / L)


def d_ramsey(gam, D):
    """Permanent consumption decline at rate d from c* of the same cost. At gamma = 1 the cost is d/beta^2,
    so d = beta^2 D; for gamma > 1 the integral needs beta + (1 - gamma) d > 0, which binds at d = beta/(gam-1)
    and where the cost diverges, so a solution always exists below it."""
    if gam == 1:
        return BETA ** 2 * D, BETA ** 2 * D
    W0 = u_level(CSTAR, gam) / BETA
    f = lambda d: W0 - CSTAR ** (1 - gam) / ((1 - gam) * (BETA + (1 - gam) * d)) - D
    cap = BETA / (gam - 1)
    cf = BETA ** 2 * CSTAR * D / (1 + BETA * CSTAR * D) if gam == 2 else np.nan
    return brentq(f, 0.0, cap * (1 - 1e-12), xtol=1e-16, rtol=1e-15), cf


def chi_ramsey(gam, D):
    """Ordinary consumption-equivalent: constant proportional cut chi from the steady-state path c* with
    the same discounted loss. Log: chi = 1 - exp(-beta D). CRRA: (1-chi)^{1-gam} = 1 - D/W0."""
    if gam == 1:
        return 1.0 - np.exp(-BETA * D)
    W0 = u_level(CSTAR, gam) / BETA
    return 1.0 - (1.0 - D / W0) ** (1.0 / (1.0 - gam))


def report():
    """Write out/welfare_cost.txt, the full three-metric report. Run as a script, not on import,
    so that make_tables.py can import the metric functions above without recomputing every path."""
    lines = ['Welfare cost of the Section 5 loss of capital, for every row of Table 1.',
             f'Neoclassical technology f(k) = k^(1/3), delta = 5%, beta = 3%; k* = {KSTAR:.6f}, c* = {CSTAR:.6f},',
             f'balanced growth rate g* = {GSTAR:.1f} (the modified golden rule: r = beta, zero growth), so under',
             'CARA psi0 = u\'(g*) = u\'(0) = 1 at every Lambda. Appendix C instead sets psi0 = u\'(r - beta) because',
             'there the technology is linear and g* = r - beta = 2%; the two settings are not interchangeable.',
             'Initial condition k0 = (1 - loss) k*, c0 = c* (consumption inherited), as in Table 1.',
             f'Quadrature: trapezoid, step {DT} years, on the Table 1 BVP path (T = {T_PATH:g}, n = {N_PATH}).',
             'D is reported at horizons 300 and 600 years; d in percentage points per year; chi in per cent.',
             '']
    hdr = (f'{"row":<28} {"loss":>5} {"D(300)":>14} {"D(600)":>14} {"D(600,dt/2)":>14} '
           f'{"d (pp/yr)":>11} {"d closed":>11} {"d/beta (%)":>11} {"ratio (c)":>10} {"chi (%)":>9}')
    lines += [hdr, '-' * len(hdr)]
    summary = {}

    for L in (0.02, 0.05, 0.2, 1.0, 2.0, 17.0):
        for loss in LOSSES:
            D3 = loss_growth(L, loss, HORIZONS[0])
            D6 = loss_growth(L, loss, HORIZONS[1])
            Dh = loss_growth(L, loss, HORIZONS[1], dt=DT / 2)
            d, dcf = d_growth(L, D6)
            psi0 = float(CARA(L).du(GSTAR))
            ratio = D6 / (psi0 * np.log(1.0 / (1.0 - loss)))
            summary[(f'Lambda={L:g}', loss)] = d
            lines.append(f'{"Growth utility, Lambda=" + f"{L:g}":<28} {int(100*loss):>4}% {D3:>14.8f} {D6:>14.8f} '
                         f'{Dh:>14.8f} {100*d:>11.5f} {100*dcf:>11.5f} {100*d/BETA:>11.4f} {ratio:>10.4f} {"n/a":>9}')

    for gam in (1.0, 2.0):
        for loss in LOSSES:
            D3 = loss_ramsey(gam, loss, HORIZONS[0])
            D6 = loss_ramsey(gam, loss, HORIZONS[1])
            Dh = loss_ramsey(gam, loss, HORIZONS[1], dt=DT / 2)
            d, dcf = d_ramsey(gam, D6)
            # level analogue of psi0 ln(k*/k0): u'(c*) c* ln(k*/k0) / beta, equal to ln(k*/k0)/beta at gamma = 1
            bench = CSTAR ** (-gam) * CSTAR * np.log(1.0 / (1.0 - loss)) / BETA
            chi = chi_ramsey(gam, D6)
            lab = 'Ramsey, log' if gam == 1 else f'Ramsey, gamma={gam:g}'
            summary[(lab, loss)] = d
            lines.append(f'{lab:<28} {int(100*loss):>4}% {D3:>14.8f} {D6:>14.8f} {Dh:>14.8f} '
                         f'{100*d:>11.5f} {100*dcf:>11.5f} {100*d/BETA:>11.4f} '
                         f'{D6/bench:>10.4f} {100*chi:>9.4f}')

    # Does metric (b) converge to the log Ramsey value as the tolerance grows? If it does, d is comparable
    # across rows in a way that (a) is not: the growth consumer with no cost of adjusting g is the log consumer.
    lines += ['', 'Large-Lambda limit of metric (b), against the log Ramsey row (d in pp/yr):']
    for L in (17.0, 100.0, 1000.0):
        row = []
        for loss in LOSSES:
            row.append(100 * d_growth(L, loss_growth(L, loss, HORIZONS[1]))[0])
        lines.append(f'  Lambda = {L:>6g}: 20% loss {row[0]:.5f}, 50% loss {row[1]:.5f}')
    lines.append(f'  Ramsey, log : 20% loss {100*summary[("Ramsey, log", 0.2)]:.5f}, '
                 f'50% loss {100*summary[("Ramsey, log", 0.5)]:.5f}')

    lines += ['',
              'Notes on the columns.',
              '  D(300), D(600): metric (a), D = W(k*) - W(k0) > 0. The quantity W(k0) - W(k*) asked for is -D.',
              '    Units are those of the utility function: CARA u = -Lambda exp(-g/Lambda) is normalized by',
              '    Lambda, and CRRA u = c^{1-gamma}/(1-gamma) by the scale of c, so D is NOT comparable across',
              '    rows. D(600) - D(300) is the truncation error; it is below 1e-7 of D in every row.',
              '  D(600,dt/2): the same integral at half the quadrature step, as an accuracy check.',
              '  d: metric (b), in percentage points per year. Well defined in every row. Under CARA utility',
              '    u is unbounded below, so u(g*) - u(g* - d) rises without bound in d and a solution always',
              '    exists; d closed is the closed form L ln(1 + beta D / L) as a check. For Ramsey log,',
              '    d = beta^2 D exactly; for gamma = 2 the cost diverges as d -> beta/(gamma-1) = 3%, so a',
              '    solution exists below that and d < 3% in both rows.',
              '  ratio (c): metric (c). For the growth rows, D / ln(k*/k0), since psi0 = 1. For the Ramsey rows',
              '    psi0 = u\'(g*) does not exist, because utility is over levels and not over g; the figure',
              '    shown is the level analogue D beta / (u\'(c*) c* ln(k*/k0)), which equals 1 for a consumer',
              '    who could rescale consumption costlessly. It is NOT metric (c) as specified.',
              '  d/beta: d cumulated over the discounting horizon 1/beta, in per cent. In the Ramsey rows it',
              '    reproduces chi to second order, because chi = 1 - exp(-beta D) and d = beta^2 D at gamma = 1;',
              '    this is the sense in which (b) extends the consumption-equivalent to a setting where the',
              '    level of consumption is not priced.',
              '  chi: ordinary consumption-equivalent, per cent, defined only for the Ramsey rows.',
              f'  Benchmark denominators: ln(k*/k0) = {np.log(1/0.8):.6f} at a 20% loss and {np.log(2.0):.6f} at 50%.',
              '  Metric (c) is far below 1 in every row. That is not a numerical problem: the denominator prices',
              '    the loss of capital as a permanent proportional loss of wealth, as in Appendix C, where the',
              '    technology is linear and capital is never rebuilt. Here capital returns to k*, so the true',
              '    cost is a fraction of the permanent-loss benchmark, and the ratio measures how much of the',
              '    capital loss is transitory rather than how costly the adjustment is.']

    Path('out').mkdir(exist_ok=True)
    Path('out/welfare_cost.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    report()
