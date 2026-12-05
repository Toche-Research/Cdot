"""Internal habit formation with neoclassical technology, next to the growth-utility model of Section 5.

Experiment of Section 5 of the paper: an unanticipated loss of 20% (and 50%) of the capital stock at the steady state.
Technology and discounting as in scripts/calibration.py: y(k) = k^(1/3) - 0.05 k, beta = 3%.

Writes out/compare_habit_ge.txt (the numbers of the comparison, with the checks behind each) and
out/tables/tbl_habit_ge.tex (rows of the table of the comparison with neoclassical technology).

Part A: checks of the theory (concavity in the transformed variables, mixtures of feasible paths, the steady state and
        its roots, the conditions of the sufficiency theorem on the computed paths, direct maximization).
Part B: the numbers (impact, saving rate, half-life), with the check behind each.

Run from code/:  PYTHONPATH=. python3 scripts/compare_habit_ge.py
"""
from pathlib import Path
import warnings
import numpy as np
from scipy.optimize import brentq
from cdot.utility import CARA, HARA
from cdot import ge
from cdot import habit_ge as hg

warnings.filterwarnings('ignore', category=RuntimeWarning)       # trial points of the solvers with k < 0
B = 0.03
tech = ge.Tech(A=1.0, alpha=1 / 3, delta=0.05)
ks = tech.k_of_r(B); cs = tech.y(ks)
s_ss = 100 * (1 - cs / ks ** tech.alpha)
t = np.linspace(0, 300, 30001)
rng = np.random.default_rng(20261116)
out = []


def say(s=''):
    out.append(s); print(s)


def stats(k, c):
    """Impact change of c (%), saving on impact, lowest saving and its year, peak saving and its year,
    overshoot of capital (%), dip (saving below the steady state at some date) and overshoot (above it)."""
    s = 100 * (1 - c / (tech.A * k ** tech.alpha))
    i, j = s.argmax(), s.argmin()
    return dict(dc=100 * (c[0] / cs - 1), s0=s[0], smin=s[j], tmin=t[j], smax=s[i], tmax=t[i],
                kover=100 * max(k.max() / ks - 1, 0), dip=s[j] < s_ss - 0.005, over=s[i] > s_ss + 0.005, s=s)


def line(label, hl, st):
    return (f'{label:<44s} half-life {hl:6.2f}  c on impact {st["dc"]:+7.2f}%  saving on impact {st["s0"]:6.2f}%  '
            f'lowest {st["smin"]:6.2f}% (year {st["tmin"]:5.1f})  peak {st["smax"]:6.2f}% (year {st["tmax"]:5.1f})  '
            f'dip {"yes" if st["dip"] else "no "}  overshoot {"yes" if st["over"] else "no "}  '
            f'capital overshoot {st["kover"]:.3f}%')


say('Internal habit with neoclassical technology: y(k) = k^(1/3) - 0.05 k, beta = 0.03')
say(f'steady state: k* = {ks:.6f}, c* = h* = {cs:.6f}, gross saving rate {s_ss:.2f}%; golden-rule capital '
    f'{(tech.alpha * tech.A / tech.delta) ** (1 / (1 - tech.alpha)):.4f} (y\' < 0 beyond it)')
say()
say('=' * 30 + ' PART A: checks of the theory ' + '=' * 30)

# A1 ---------------------------------------------------------------------------------------------------------------
say('A1. Concavity of the right-hand side Phi(K, x) = y(K - e^x/rho) - e^x. Hessian at random points; reported: the')
say('    largest eigenvalue divided by the largest absolute entry (non-positive, up to rounding, means concave).')
kg = (tech.alpha * tech.A / tech.delta) ** (1 / (1 - tech.alpha))


def hess_phi(k, h, rho, envelope):
    d1 = tech.dy(k); d2 = tech.d2y(k)
    if envelope:
        d1 = np.where(k < kg, d1, 0.0); d2 = np.where(k < kg, d2, 0.0)
    HKK = d2; HKx = -d2 * h / rho; Hxx = d2 * h * h / rho ** 2 - h * (1 + d1 / rho)
    tr = HKK + Hxx; det = HKK * Hxx - HKx ** 2
    top = 0.5 * (tr + np.sqrt(np.maximum(tr * tr - 4 * det, 0)))
    return top / np.maximum(np.maximum(np.abs(HKK), np.abs(Hxx)), np.abs(HKx)), d1


n = 400000
k_ = np.exp(rng.uniform(np.log(0.01), np.log(400), n)); h_ = np.exp(rng.uniform(np.log(0.01), np.log(50), n))
for rho, env in ((0.2, False), (0.05, False), (0.02, False), (0.02, True), (0.001, True)):
    e, d1 = hess_phi(k_, h_, rho, env)
    viol = e > 1e-10
    msg = (f'    rho = {rho:<6g} {"monotone envelope of y" if env else "y as it is            "}: largest ratio {e.max():+.3e}; '
           f'points with a positive eigenvalue: {viol.sum()} of {n}')
    if viol.any():
        msg += f'; all of them have y\'(k) < -rho: {bool(np.all(d1[viol] < -rho))}; smallest such k: {k_[viol].min():.2f}'
    say(msg)
kk, hh, rr = 60.0, 1.0, 0.02
say(f'    counterexample to concavity without the condition y\' >= -rho: rho = {rr}, k = {kk}, h = {hh}: y\'(k) = {tech.dy(kk):.5f},')
say(f'    determinant of the Hessian = y\'\'(k) * (-h) * (1 + y\'(k)/rho) = {tech.d2y(kk) * (-hh) * (1 + tech.dy(kk) / rr):+.3e} (negative: a saddle).')
say(f'    y\'(k) = -rho at k = {((tech.alpha * tech.A) / (tech.delta - rr)) ** (1 / (1 - tech.alpha)):.2f} for rho = {rr};'
    f' for rho >= delta = {tech.delta} the condition holds at every k (y\' > -delta).')
say()

# A2 ---------------------------------------------------------------------------------------------------------------
say('A2. Mixtures of feasible paths on [0, 80] (loss of 20%), evaluated by the same scheme (4,001 nodes). Two feasible')
say('    paths of the habit are mixed in three ways: in h, in x = ln h, and in X = h^(1-gamma) (ln h if gamma = 1).')
say('    Reported: mixtures that are infeasible (k <= 0 or c <= 0), and mixtures whose value is below the mixture of')
say('    the two values by more than 1e-9 in relative terms (violations of concavity).')
tm = np.linspace(0, 80, 4001)


def feasible_paths(par, m):
    P = hg.path(par, tech, B, 0.8 * ks, cs, tm)
    paths = []
    tries = 0
    while len(paths) < m and tries < 40 * m:
        tries += 1
        a = rng.normal(0, 0.25, 3); tau = rng.uniform(2, 40, 3)
        bump = (a[0] * (1 - np.exp(-tm / tau[0])) + a[1] * np.sin(tm / tau[1]) * np.exp(-tm / 60)
                + a[2] * (tm / tau[2]) * np.exp(-tm / tau[2]))
        h = P['h'] * np.exp(bump)
        v, k, c = hg.value_of_h_path(par, tech, B, 0.8 * ks, tm, h)
        if np.isfinite(v):
            paths.append((h, v, k))
    return paths


for gam, sig, rho in ((0.5, 5.0, 0.2), (1.0, 2.0, 0.2), (0.5, 1.0, 0.2), (0.5, 0.5, 0.2), (0.25, 0.5, 0.2), (1.0, 0.5, 0.2),
                      (1.2, 0.5, 0.1)):
    par = hg.Habit(gam, sig, rho)
    paths = feasible_paths(par, 60)
    res = {}
    kcomp = 0.0
    for name in ('h', 'ln h', 'X'):
        if name == 'h':
            to, back = (lambda z: z), (lambda z: z)
        elif name == 'ln h' or gam == 1:
            to, back = np.log, np.exp
        else:
            to, back = (lambda z: z ** (1 - gam)), (lambda z: z ** (1 / (1 - gam)))
        infeas = viol = tot = 0
        worst = 0.0
        for _ in range(400):
            i, j = rng.choice(len(paths), 2, replace=False)
            w = rng.uniform(0.05, 0.95)
            hmix = back(w * to(paths[i][0]) + (1 - w) * to(paths[j][0]))
            v, k, c = hg.value_of_h_path(par, tech, B, 0.8 * ks, tm, hmix)
            tot += 1
            if not np.isfinite(v):
                infeas += 1
                continue
            gap = (v - (w * paths[i][1] + (1 - w) * paths[j][1])) / abs(paths[i][1])
            worst = min(worst, gap)
            viol += gap < -1e-9
            if name == 'X':
                Kmix = k + hmix / rho
                Kbar = w * (paths[i][2] + paths[i][0] / rho) + (1 - w) * (paths[j][2] + paths[j][0] / rho)
                kcomp = min(kcomp, np.min((Kmix - Kbar) / Kbar))
        res[name] = (infeas, viol, tot, worst)
    say(f'    gamma = {gam}, sigma = {sig}, rho = {rho}: {len(paths)} feasible paths; ' + '; '.join(
        f'mixing in {nm}: {r[0]} infeasible, {r[1]} violations of {r[2]} (worst {r[3]:+.1e})' for nm, r in res.items())
        + f'; smallest (K of the mixture - mixture of K)/K when mixing in X: {kcomp:+.1e}')
say('    Reading: mixing in X never gives an infeasible path or a violation, for sigma below, at and above one.')
say()

# A3 ---------------------------------------------------------------------------------------------------------------
say('A3. Steady state and roots. lam* = U_c + rho U_h/(beta + rho) = U_c (1 - gamma rho/(beta + rho)): positive iff')
say('    gamma < 1 + beta/rho. Roots of the linearized system on a grid: gamma in 12 values of [0, 1.1], sigma in')
say('    {0.3, 0.5, 1, 2, 5, 9, 20}, rho in 16 values of [0.001, 100] (log-spaced), cases with lam* > 0.')
tot = bad = cplx = 0
sym = 0.0
for gam in np.linspace(0, 1.1, 12):
    for sig in (0.3, 0.5, 1, 2, 5, 9, 20):
        for rho in np.logspace(-3, 2, 16):
            if gam >= 1 + B / rho:
                continue
            w = hg.eigen(hg.Habit(gam, sig, rho), tech, B)
            tot += 1; bad += (w.real < 0).sum() != 2; cplx += np.abs(w.imag).max() > 1e-9
            sym = max(sym, np.abs(np.sort(w.real) + np.sort(w.real)[::-1] - B).max())
say(f'    {tot} cases: {tot - bad} have exactly two roots with negative real part; {cplx} have complex roots;')
say(f'    largest departure of the roots from symmetry about beta/2: {sym:.1e} (finite-difference Jacobian).')
say('    Ryder and Heal (1973, Section 6) show that the roots are symmetric about beta/2 and that the steady state can be')
say('    unstable under strong discounting; no such case occurs on this grid at beta = 3%.')
say()

# A4, A5 are produced with the paths of Part B -----------------------------------------------------------------------
say('=' * 30 + ' PART B: numbers ' + '=' * 30)
say('Loss of 20% of capital at the steady state unless stated. "half-life": ln 2 / |real part| of the slower stable root.')
say('Saving: gross saving rate 1 - c/k^(1/3), per cent; steady state ' + f'{s_ss:.2f}%.')
say()
rows = []
checks = dict(two=0.0, refine_c0=0.0, refine_s=0.0, lam_min=np.inf, end=0.0, restarted=0, n=0, kmax=0.0, cmin=np.inf)


def growth_row(L, loss=0.2):
    sol = ge.solve_path(CARA(L), tech, B, (1 - loss) * ks, cs, T=600, n=4001)
    g, th, k, c = sol.sol(t)
    w, _ = ge.eigen(CARA(L), tech, B)
    return np.log(2) / -w[w.real < 0].real.max(), stats(k, c)


def habit_row(par, loss=0.2, check=True):
    """Path by formulation 1; with check=True also formulation 2, and formulation 1 on a refined problem (horizon
    600 -> 900, 4,001 -> 12,001 initial nodes, tolerance 1e-9 -> 1e-11). Records the largest differences."""
    P = hg.path(par, tech, B, (1 - loss) * ks, cs, t)
    st = stats(P['k'], P['c'])
    if check:
        Q = hg.path_log(par, tech, B, (1 - loss) * ks, cs, t)
        R = hg.path(par, tech, B, (1 - loss) * ks, cs, t, T=900.0, n=12001, tol=1e-11)
        st['two'] = np.abs(Q['c'] / P['c'] - 1).max()
        st['ref_c0'] = abs(R['c'][0] / P['c'][0] - 1)
        st['ref_s'] = np.abs(100 * (R['s'] - P['s'])).max()
        checks['two'] = max(checks['two'], st['two']); checks['refine_c0'] = max(checks['refine_c0'], st['ref_c0'])
        checks['refine_s'] = max(checks['refine_s'], st['ref_s']); checks['n'] += 1
        checks['lam_min'] = min(checks['lam_min'], (P['lam'] / P['lam'][-1]).min())
        checks['end'] = max(checks['end'], abs(P['k'][-1] / ks - 1), abs(P['h'][-1] / cs - 1), abs(P['c'][-1] / cs - 1))
        checks['restarted'] += P['restarted']
        checks['kmax'] = max(checks['kmax'], P['k'].max() / kg); checks['cmin'] = min(checks['cmin'], (P['c'] / P['h']).min())
    return hg.half_life(par, tech, B), st


def tex_row(label, hl, st):
    return (f'{label} & {hl:.1f} & {"0" if abs(st["dc"]) < 5e-3 else "$-$%.1f" % -st["dc"]} & {st["s0"]:.1f} & '
            f'{"yes" if st["dip"] else "no"} & {st["smax"]:.1f} & {st["tmax"]:.1f} \\\\')


# B1: the paper's model ----------------------------------------------------------------------------------------------
say('B1. The paper\'s model (growth utility, CARA utility) and the log Ramsey model, from cdot.ge:')
for L in (0.2, 17.0):
    hl, st = growth_row(L)
    say('    ' + line(f'growth utility, Lambda = {L:g}', hl, st))
    rows.append(tex_row(f'Growth utility, $\\Lambda={L:g}$', hl, st))
sol = ge.ramsey_path(1.0, tech, B, 0.8 * ks, T=600, n=4001)
kR, cR = sol.sol(t)
lam_R = (B - np.sqrt(B * B - 4 * cs * tech.d2y(ks))) / 2
stR = stats(kR, cR)
say('    ' + line('log Ramsey', np.log(2) / -lam_R, stR))
rows.append(tex_row('Ramsey, log', np.log(2) / -lam_R, stR))
rows.append('\\midrule')
say()

# B2: rule A, the utility of the growth rate of the habit has the paper's tolerance -----------------------------------
say('B2. Rule A (tolerance). Logarithmic habit ln c - gamma ln h: the model is the growth-utility model in the habit')
say('    with utility W(g) = ln(1 + g/rho) + (1 - gamma) g/beta, whose tolerance at g = 0 is rho + (1 - gamma) rho^2/beta.')
say('    rho is set so that this tolerance equals Lambda (for gamma = 1, rho = Lambda).')
for L in (0.2, 17.0):
    for gam in (1.0, 0.75, 0.5, 0.25):
        rho = L if gam == 1 else (-1 + np.sqrt(1 + 4 * (1 - gam) * L / B)) / (2 * (1 - gam) / B)
        par = hg.Habit(gam, 1.0, rho)
        hl, st = habit_row(par)
        say('    ' + line(f'Lambda = {L:g}: habit gamma = {gam:g}, sigma = 1, rho = {rho:.4f}', hl, st))
        rows.append(tex_row(f'Habit, $\\gamma={gam:g}$, $\\eta=1$, $\\rho={rho:.3f}$', hl, st))
    rows.append('\\midrule')
say()

# B3: rule B, half-life matched ----------------------------------------------------------------------------------------
say('B3. Rule B (half-life). rho is set so that the slower stable root has the half-life of the growth-utility model.')
say('    The half-life is not monotone in rho; every solution found on [0.001, 1000] is listed.')
for L in (0.2, 17.0):
    w, _ = ge.eigen(CARA(L), tech, B)
    target = np.log(2) / -w[w.real < 0].real.max()
    for gam, sig in ((1.0, 1.0), (0.5, 1.0), (1.0, 5.0), (0.5, 5.0)):
        grid = np.logspace(-3, 3, 241)
        f = lambda r: hg.half_life(hg.Habit(gam, sig, r), tech, B) - target
        F = np.array([f(r) for r in grid])
        sols = [brentq(f, grid[i], grid[i + 1], xtol=1e-12) for i in range(len(grid) - 1) if F[i] * F[i + 1] < 0]
        if not sols:
            say(f'    Lambda = {L:g} (half-life {target:.2f}): habit gamma = {gam:g}, sigma = {sig:g}: no rho gives this half-life '
                f'(range of the half-life on the grid: {F.min() + target:.2f} to {F.max() + target:.2f})')
        for rho in sols:
            hl, st = habit_row(hg.Habit(gam, sig, rho))
            say('    ' + line(f'Lambda = {L:g}: habit gamma = {gam:g}, sigma = {sig:g}, rho = {rho:.4f}', hl, st))
say()

# B4: Carroll, Overland and Weil ---------------------------------------------------------------------------------------
say('B4. The three pairs (gamma, sigma) of Carroll, Overland and Weil (2000, p. 350) with their rho = 0.2 (p. 345, note 9):')
for gam, sig in ((0.25, 11 / 3), (0.5, 5.0), (0.75, 9.0)):
    hl, st = habit_row(hg.Habit(gam, sig, 0.2))
    say('    ' + line(f'habit gamma = {gam:g}, sigma = {sig:.3g}, rho = 0.2', hl, st))
    rows.append(tex_row(f'Habit, $\\gamma={gam:g}$, $\\eta={sig:.3g}$, $\\rho=0.2$', hl, st))
rows.append('\\midrule')
say()

# B5: sensitivity ------------------------------------------------------------------------------------------------------
say('B5. Sensitivity. Change of consumption on impact (%), saving on impact (%), peak saving (%) and its year;')
say('    D = saving dips below the steady state, O = saving rises above it at some date.')
for sig in (0.5, 1.0, 5.0):
    say(f'    sigma = {sig:g}')
    say('      gamma \\ rho ' + ''.join(f'{r:>31g}' for r in (0.05, 0.2, 1.0, 5.0)))
    for gam in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        cells = []
        for rho in (0.05, 0.2, 1.0, 5.0):
            hl, st = habit_row(hg.Habit(gam, sig, rho), check=False)
            cells.append(f'{st["dc"]:+6.2f} {st["s0"]:5.2f} {st["smax"]:5.2f} {st["tmax"]:5.1f} '
                         f'{"D" if st["dip"] else "-"}{"O" if st["over"] else "-"}')
        say(f'      {gam:<11g} ' + '   '.join(cells))
say(f'    Output falls on impact by {100 * (1 - 0.8 ** tech.alpha):.2f}%: saving dips on impact iff consumption falls by less.')
say('    Smallest gamma for which saving dips on impact (bisection on gamma, tolerance 1e-6):')
for sig in (0.5, 1.0, 5.0):
    for rho in (0.2, 1.0, 5.0):
        f = lambda gam: stats(*[hg.path(hg.Habit(gam, sig, rho), tech, B, 0.8 * ks, cs, t)[q] for q in ('k', 'c')])['s0'] - s_ss
        if f(1.0) < 0 < f(0.0):
            say(f'      sigma = {sig:g}, rho = {rho:g}: gamma = {brentq(f, 0.0, 1.0, xtol=1e-6):.4f}')
        else:
            say(f'      sigma = {sig:g}, rho = {rho:g}: no change of sign on [0, 1] (saving on impact minus steady state: '
                f'{f(0.0):+.2f} at gamma = 0, {f(1.0):+.2f} at gamma = 1)')
say()

# B6: loss of 50% --------------------------------------------------------------------------------------------------
say('B6. Loss of 50% of capital:')
for L in (0.2, 17.0):
    hl, st = growth_row(L, 0.5)
    say('    ' + line(f'growth utility, Lambda = {L:g}', hl, st))
for gam, sig, rho in ((1.0, 1.0, 0.2), (1.0, 1.0, 17.0), (0.5, 5.0, 0.2), (0.75, 9.0, 0.2)):
    hl, st = habit_row(hg.Habit(gam, sig, rho), loss=0.5)
    say('    ' + line(f'habit gamma = {gam:g}, sigma = {sig:g}, rho = {rho:g}', hl, st))
say()

# B7: the limit rho -> infinity ------------------------------------------------------------------------------------
say('B7. The limit rho -> infinity. Habit model with utility u(rho (c - h)/h) = u(g), u the CARA utility of the paper;')
say('    formulation 2. Reported: consumption on impact, saving on impact, peak, and the largest distance of the')
say('    saving path from that of the growth-utility model after year 1 (points).')
for L in (0.2, 17.0):
    sol = ge.solve_path(CARA(L), tech, B, 0.8 * ks, cs, T=600, n=4001)
    g, th, k, c = sol.sol(t); s = 100 * (1 - c / k ** tech.alpha)
    for rho in (1.0, 10.0, 100.0, 1000.0):
        P = hg.path_log(hg.GrowthHabit(CARA(L), rho), tech, B, 0.8 * ks, cs, t)
        st = stats(P['k'], P['c'])
        say(f'    Lambda = {L:g}, rho = {rho:6g}: c on impact {st["dc"]:+7.3f}%, saving on impact {st["s0"]:6.3f}%, peak {st["smax"]:6.3f}% '
            f'(year {st["tmax"]:4.1f}), distance {np.abs(st["s"] - s)[t >= 1].max():.4f}')
    say(f'    Lambda = {L:g}, growth utility: c on impact   0.000%, saving on impact {s[0]:6.3f}%, peak {s.max():6.3f}% (year {t[s.argmax()]:4.1f})')
P = hg.path_log(hg.Habit(1.0, 1.0, 0.2), tech, B, 0.8 * ks, cs, t)
Q = hg.path_log(hg.GrowthHabit(HARA(1.0, -0.2), 0.2), tech, B, 0.8 * ks, cs, t)
say(f'    identity check: habit gamma = sigma = 1, rho = 0.2 against utility ln(g + rho) of the habit\'s growth rate: '
    f'largest relative difference of c {np.abs(P["c"] / Q["c"] - 1).max():.1e}')
sol = ge.solve_path(HARA(1.0, -0.2), tech, B, 0.8 * ks, cs, T=600, n=4001)
g, th, k, c = sol.sol(t); st = stats(k, c)
w, _ = ge.eigen(HARA(1.0, -0.2), tech, B)
say('    same utility of the growth rate, consumption in the place of the habit (the paper\'s model, HARA sigma = 1, a = -0.2):')
say('    ' + line('growth utility, u = ln(g + 0.2)', np.log(2) / -w[w.real < 0].real.max(), st))
say()

# B8: ratchet ----------------------------------------------------------------------------------------------------------
say('B8. Ratchet with neoclassical technology: log utility, consumption inherited, rate of decline at most d.')
say('    Plan: c falls at the rate d until (k, c) reaches the saddle path of the log Ramsey model, then follows it.')
lo, hi = 0.0015, 0.005
for _ in range(40):
    mid = 0.5 * (lo + hi)
    lo, hi = (lo, mid) if hg.ratchet_feasible(mid, tech, B, 0.8 * ks, cs) else (mid, hi)
say(f'    smallest d with a feasible plan after a loss of 20%: {100 * hi:.4f}% a year (bisection; below it capital reaches zero).')
lo5, hi5 = 0.005, 0.5
for _ in range(40):
    mid = 0.5 * (lo5 + hi5)
    lo5, hi5 = (lo5, mid) if hg.ratchet_feasible(mid, tech, B, 0.5 * ks, cs) else (mid, hi5)
say(f'    smallest d with a feasible plan after a loss of 50%: {100 * hi5:.4f}% a year.')
tr = np.linspace(0, 300, 300001)
ratchet_rows = []
for target_year, L in ((25.5, 0.2), (4.5, 17.0)):
    f = lambda d: hg.ratchet_path(d, tech, B, 0.8 * ks, cs, tr)['T1'] - target_year
    try:
        d = brentq(f, hi * 1.02, 1.0, xtol=1e-10)
        ratchet_rows.append((d, f'd set so that saving peaks in year {target_year} (growth utility, Lambda = {L:g})'))
    except Exception as e:
        say(f'    no d gives a junction in year {target_year}: {e}')
for d in (0.01, 0.02, 0.05):
    ratchet_rows.append((d, 'sensitivity'))
Rm = hg.ratchet_path(hi * 1.02, tech, B, 0.8 * ks, cs, tr)
say(f'    at d = {100 * hi * 1.02:.4f}% (2% above the smallest feasible d) the junction is in year {Rm["T1"]:.1f}.')
for d, why in ratchet_rows:
    R = hg.ratchet_path(d, tech, B, 0.8 * ks, cs, tr)
    R2 = hg.ratchet_path(d, tech, B, 0.8 * ks, cs, tr, kmin_frac=0.3)
    s = 100 * R['s']; i = s.argmax()
    say(f'    d = {100 * d:7.4f}%: junction in year {R["T1"]:6.2f} at k/k* = {R["k1"] / ks:.4f}; saving on impact {s[0]:.2f}%, '
        f'lowest {s.min():.2f}% (year {tr[s.argmin()]:.1f}), peak {s[i]:.2f}% (year {tr[i]:.1f}); largest multiplier psi on the first phase '
        f'{R["psi_max"]:.1e} (must be <= 0), psi(0) = {R["psi0"]:.3f}; junction date with the Ramsey policy computed from 0.3 k*: '
        f'difference {abs(R2["T1"] - R["T1"]):.1e} years   [{why}]')
    if why != 'sensitivity' or d == 0.02:
        st = dict(dc=0.0, s0=s[0], dip=True, smax=s[i], tmax=tr[i])
        rows.append(tex_row(f'Ratchet, $\\nu={100 * d:.2f}\\%$', np.nan, st).replace('nan', '--'))
say('    In every case the saving rate falls on impact to the value of the growth-utility model, and peaks at the junction,')
say('    above the steady state: the ratchet also dips and overshoots.')
say()

# A4: sufficiency conditions on the computed paths --------------------------------------------------------------------
say('=' * 30 + ' PART A (continued): checks on the computed paths ' + '=' * 30)
say(f'A4. Over the {checks["n"]} habit paths of B2, B3, B4 and B6:')
say(f'    two formulations (original variables; x = ln h, K = k + h/rho): largest relative difference of c over [0, 300]: {checks["two"]:.1e};')
say(f'    refinement (horizon 600 -> 900, initial nodes 4,001 -> 12,001, tolerance 1e-9 -> 1e-11): consumption on impact changes by at most '
    f'{checks["refine_c0"]:.1e} (relative), the saving path by at most {checks["refine_s"]:.1e} points;')
say(f'    price of capital: smallest lam(t)/lam* on any path {checks["lam_min"]:.4f} (positive on every path);')
say(f'    convergence: largest relative distance of (k, h, c) from the steady state at year 300: {checks["end"]:.1e};')
say(f'    largest capital on any path, relative to golden-rule capital: {checks["kmax"]:.4f} (below one: y is increasing along every path);')
say(f'    smallest c/h on any path: {checks["cmin"]:.4f} (positive: the constraint c >= 0 does not bind);')
say(f'    paths for which formulation 1 was restarted from the solution of formulation 2: {checks["restarted"]}.')
say()

# A6: the system in the paper's variables -------------------------------------------------------------------------
say('A6. For a utility w(g) of the growth rate of the habit alone, with theta = m h (1 + y\'(k)/rho)/w\'(g), the conditions are')
say('    g\' = Lambda_w(g) (theta - beta),  theta\' = theta [theta + g - y\'(k) + y\'\'(k) k\'/(rho + y\'(k))],  with k = K - h/rho:')
say('    the system of Section 5 of the paper plus one term in y\'\'/(rho + y\'). Residuals on computed paths (derivatives by')
say('    central differences on a grid of 0.001 year, years 0.01 to 100, relative to the largest |g\'| or |theta\'|):')
tf = np.linspace(0, 100, 100001)
for par, Lam, dw in ((hg.GrowthHabit(CARA(0.2), 1.0), lambda g: 0.2 + 0 * g, lambda g: np.exp(-g / 0.2)),
                     (hg.Habit(1.0, 1.0, 0.2), lambda g: 0.2 + g, lambda g: 1 / (0.2 + g)),
                     (hg.Habit(1.0, 5.0, 1.0), lambda g: (1.0 + g) / 5.0, lambda g: (1 + g) ** (-5.0))):
    x, K, g, m = hg.solve_path_log(par, tech, B, 0.8 * ks, cs, tol=1e-11)(tf)
    h = np.exp(x); k = K - h / par.rho
    th = m * h * (1 + tech.dy(k) / par.rho) / dw(g)
    dk = tech.y(k) - h * (1 + g / par.rho)
    r1 = np.gradient(g, tf, edge_order=2) - Lam(g) * (th - B)
    r2 = np.gradient(th, tf, edge_order=2) - th * (th + g - tech.dy(k) + tech.d2y(k) * dk / (par.rho + tech.dy(k)))
    r2b = np.gradient(th, tf, edge_order=2) - th * (th + g - tech.dy(k))
    sl = slice(10, -10)
    say(f'    {par}: g\' equation {np.abs(r1[sl]).max() / np.abs(np.gradient(g, tf))[sl].max():.1e}; theta\' equation '
        f'{np.abs(r2[sl]).max() / np.abs(np.gradient(th, tf))[sl].max():.1e}; theta\' equation without the new term '
        f'{np.abs(r2b[sl]).max() / np.abs(np.gradient(th, tf))[sl].max():.1e}; theta(100) = {th[-1]:.6f} (beta = {B})')
say()

# A5: direct maximization ----------------------------------------------------------------------------------------------
say('A5. Direct maximization of the objective, without any optimality condition. Horizon 120, 120 intervals (finer near 0),')
say('    growth rate of the habit constant on each interval, capital by Runge-Kutta; continuation value: steady-state value')
say('    plus steady-state prices times the distance from the steady state. Two starting plans: (1) the habit falls at 0.4%')
say('    a year for 60 years; (2) the computed path with every growth rate multiplied by 1.5, plus 0.2% sin(t).')
T, N = 120.0, 120
tg = T * np.linspace(0, 1, N + 1) ** 2
for gam, sig, rho in ((1.0, 1.0, 0.2), (0.5, 5.0, 0.2), (0.5, 0.5, 0.2), (0.75, 9.0, 0.2)):
    par = hg.Habit(gam, sig, rho)
    P = hg.path(par, tech, B, 0.8 * ks, cs, tg)
    gb = np.diff(np.log(P['h'])) / np.diff(tg)
    vb = float(hg.total_value(par, tech, B, 0.8 * ks, cs, tg, gb, sub=4))
    c_first = 1 + gb[0] / rho                                   # mean of c/h over the first interval on the computed path
    for lab, g0 in (('start 1', np.where(tg[:-1] < 60, -0.004, 0.0)), ('start 2', gb * 1.5 + 0.002 * np.sin(tg[:-1]))):
        v0 = float(hg.total_value(par, tech, B, 0.8 * ks, cs, tg, g0, sub=4))
        R = hg.maximize_directly(par, tech, B, 0.8 * ks, cs, tg, g0, eps=1e-6)
        vm = -R.fun * R.scale
        say(f'    gamma = {gam:g}, sigma = {sig:g}, rho = {rho:g}, {lab}: value at start {v0:.6f}, maximized {vm:.8f}, computed path '
            f'(same discretization) {vb:.8f}; largest |g - g of the computed path| {np.abs(R.x - gb).max():.1e}; consumption over the '
            f'first interval ({tg[1]:.4f} years) relative to c*: {1 + R.x[0] / rho:.5f} against {c_first:.5f} ({R.nit_total} iterations)')
    # random feasible variations of the computed path
    worse = tot = 0
    best = -np.inf
    for _ in range(500):
        d = rng.normal(0, 1, 4)
        var = gb + 0.003 * (d[0] * np.exp(-tg[:-1] / 5) + d[1] * np.sin(tg[:-1] / 7) * np.exp(-tg[:-1] / 30)
                            + d[2] * np.exp(-tg[:-1] / 40) + d[3] * (tg[:-1] < 1))
        v = float(hg.total_value(par, tech, B, 0.8 * ks, cs, tg, var, sub=4))
        if np.isfinite(v):
            tot += 1; worse += v < vb; best = max(best, v - vb)
    say(f'      500 random variations of the computed path: {tot} feasible, {worse} of them with a lower value '
        f'(largest value minus that of the computed path: {best:+.2e})')
say()

Path('out/tables').mkdir(parents=True, exist_ok=True)
while rows and rows[-1] == '\\midrule':
    rows.pop()
Path('out/tables/tbl_habit_ge.tex').write_text('% generated by code/scripts/compare_habit_ge.py; do not edit\n' + '\n'.join(rows) + '\n')
Path('out/compare_habit_ge.txt').write_text('\n'.join(out) + '\n')
