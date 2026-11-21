"""The uncertainty extension of Section 6: Table 2 and Figure 7 of the paper.

Solves the HJB equation of the extension on a grid in ln(c/k) for two return volatilities and five
tolerances, and writes:
    out/tables/tbl_stochastic.tex    Table 2: the mean of z, the dispersion of ln z, mean consumption
                                        growth against the log benchmark, the ratio of the standard
                                        deviation of consumption growth to that of wealth growth, and the
                                        slope of consumption growth on the previous year's wealth growth.
    out/figures/fig_stochastic.pdf   Figure 7: the stationary density of z (left) and the policy
                                        function g(z) (right), at a volatility of 15%.
    out/data/stochastic.csv             every moment computed, on each grid and extrapolated.
    out/stochastic_checks.txt           the grid, boundary, penalty and Monte Carlo checks quoted in the
                                        notes to Table 2, and the convergence evidence for every entry.
See the header of scripts/figures.py for the correspondence between file names and figure numbers.

The fifth tolerance is the calibration of the wealth section, the value at which the quarterly persistence of
consumption growth with linear technology is 0.73: Lambda = e + e^2/beta with e = -4 ln 0.73 (54.08, printed 54.1).

Method of the table (changed on 21 November 2026). The finite-difference scheme is of first order in the grid step,
and on the grid of 800 points the standard deviation of ln z was not converged to the two decimals printed (for
example 0.0872 at sigma = 10%, Lambda = 17, against a limit of 0.0846). Every computed entry is now the limit as the
grid step goes to zero, by Richardson extrapolation over three grids of 800, 1600 and 3200 points
(cdot.stochastic.richardson3: the value at a zero step of the quadratic in the step through the three values). The
script stops if, for any entry, the difference between that limit and the first-order extrapolation from the two
finer grids is not smaller than the distance from the limit to the nearest rounding boundary of the printed value.

The ratio of standard deviations and the lag slope were taken from one simulated path of 4,000 years with a weekly
Euler step. That left a sampling error of up to 0.01 and, at high tolerances, a bias from the weekly step of about
0.003 in the ratio and 0.006 in the slope. They are now computed from the generator of the stationary process
(cdot.stochastic.annual_moments), which has neither a sampling error nor a time step, and extrapolated over the
three grids like the other moments. A simulation remains as a check: on the grid of 3200 points, 2,000 paths of
1,000 years (1,598,000 annual observations after the first 200 years of each path are dropped), with steps of a
week and of half a week on the same Brownian paths, extrapolated linearly to a zero step, for seeds 1, 2 and 3.

The figure uses the solutions on the grid of 800 points, as before.
Run from code/:  PYTHONPATH=. python3 scripts/stochastic.py     (about 20 minutes; the simulations take most of it)
"""
from pathlib import Path
OUTDIR = Path(__file__).resolve().parents[1] / 'out'
for _d in ('tables', 'figures', 'data'):
    (OUTDIR / _d).mkdir(parents=True, exist_ok=True)
import numpy as np
from cdot.style import (setup, BLUE, BLUE_LIGHT, BLUE_DARK, INK, INK2, ANNOT, TICK, TITLE,
                        MODEL_LW)  # selects the pgf backend; must precede pyplot
import matplotlib.pyplot as plt
from cdot.utility import CARA
from cdot import stochastic as S

R, BETA = 0.05, 0.03
SIGMAS = (0.10, 0.15)
E_CAL = -4 * np.log(0.73)
LAM_CAL = E_CAL + E_CAL ** 2 / BETA                 # 54.08: quarterly persistence 0.73 with linear technology
LAMS = (0.2, 1.0, 5.0, 17.0, LAM_CAL)
GRIDS = (800, 1600, 3200)                           # Richardson extrapolation over these three grids
X_HI = np.log(BETA) + 3.0
SEEDS = (1, 2, 3)
SIM = dict(T=1000.0, burn=200.0, paths=2000)        # Monte Carlo check: 2,000 paths of 1,000 years
QUANT = ('mean_z', 'sd_lnz', 'mean_g', 'sd_ratio', 'lag_slope')
SCALE = dict(mean_z=100.0, sd_lnz=1.0, mean_g=100.0, sd_ratio=1.0, lag_slope=1.0)   # printed units (per cent or pure)


def lam_label(L):
    return f'{L:.1f}' if L == LAM_CAL else f'{L:g}'


def solve(L, sig, n, x_hi=X_HI, v0=None, **kw):
    """solve_hjb with a convergence test. On the grid of 800 points the tolerance is the absolute 1e-10 used since
    the first version. On finer grids the value function, of the order of |u(r - beta)|/beta (1,800 at the
    calibration), cannot always be iterated to an absolute change of 1e-10 in double precision, so the tolerance
    there is 1e-10 relative to that order, and the iteration starts from the solution on the coarser grid."""
    ut = CARA(L)
    tol = 1e-10 if n == GRIDS[0] or 'g_pen' in kw or x_hi != X_HI else 1e-10 * max(1.0, abs(float(ut.u(R - BETA))) / BETA)
    sol = S.solve_hjb(ut, R, BETA, sig, n=n, x_hi=x_hi, tol=tol, v0=v0, **kw)
    assert sol['err'] < tol, ('HJB iteration did not converge', L, sig, n, sol['it'], sol['err'])
    return sol


def all_moments(sol, sig):
    m = S.moments(sol, R, BETA, sig)
    a = S.annual_moments(sol, sig)
    assert abs(a['sd_lnz'] - m['sd_lnz']) < 1e-9 and a['p_err'] < 1e-9, (a, m)
    return dict(mean_z=float(m['mean_z']), sd_lnz=float(m['sd_lnz']), mean_g=float(m['mean_g']),
                sd_ratio=a['sd_ratio'], lag_slope=a['lag_slope'])


def margin(v):
    """Distance from v, in printed units, to the nearest value at which its second decimal changes."""
    return abs(v * 100 - np.floor(v * 100) - 0.5) / 100


rows = []
sols = {}
checks = []
for sig in SIGMAS:
    for L in LAMS:
        grid = {}
        prev = None
        for n in GRIDS:
            grid[n] = solve(L, sig, n, v0=None if prev is None else (prev['x'], prev['v']))
            prev = grid[n]
        sol = grid[GRIDS[0]]
        hs = [grid[n]['x'][1] - grid[n]['x'][0] for n in GRIDS]
        mg = {n: all_moments(grid[n], sig) for n in GRIDS}
        lim, conv = {}, {}
        for q in QUANT:
            s0, lin = S.richardson3(hs, [mg[n][q] for n in GRIDS])
            lim[q] = s0
            conv[q] = dict(lin_coarse=lin[0], lin_fine=lin[1], diff=abs(s0 - lin[1]) * SCALE[q],
                           margin=margin(s0 * SCALE[q]), from800=abs(s0 - mg[GRIDS[0]][q]) * SCALE[q])
            assert conv[q]['diff'] < conv[q]['margin'], ('not converged to two decimals', sig, L, q, s0, conv[q])
        # checks on the grid of 800 points, as before: (i) a grid twice as fine; (ii) the top of the grid moved up by
        # 0.5 in ln z (same spacing); (iii) a harsher penalty at the top (consumption falls at 300% a year, not 100%)
        m = mg[GRIDS[0]]
        alt = dict(fine=mg[GRIDS[1]],
                   top=all_moments(solve(L, sig, 857, x_hi=X_HI + 0.5), sig),
                   penalty=all_moments(solve(L, sig, GRIDS[0], g_pen=-3.0), sig))
        dev = {name: {k: abs(m[k] - m2[k]) for k in QUANT} for name, m2 in alt.items()}
        # Monte Carlo check on the finest grid: weekly and half-weekly steps on the same Brownian paths
        fine = grid[GRIDS[-1]]
        mc = []
        for seed in SEEDS:
            w = S.panel_stats(*S.simulate_panel(fine, R, BETA, sig, seed=seed, steps_per_week=1, **SIM))
            hw = S.panel_stats(*S.simulate_panel(fine, R, BETA, sig, seed=seed, steps_per_week=2, **SIM))
            mc.append(dict(seed=seed, week=w, half=hw, zero=(2 * hw[0] - w[0], 2 * hw[1] - w[1])))
        rows.append(dict(sigma=sig, Lam=L, mean_z=lim['mean_z'], sd_lnz=lim['sd_lnz'], mean_g=lim['mean_g'],
                         log_g=R - BETA - 0.5 * sig ** 2, sd_ratio=lim['sd_ratio'], lag_slope=lim['lag_slope'],
                         **{f'{q}_n{n}': mg[n][q] for q in QUANT for n in GRIDS},
                         top_mass=sol['p'][-20:].sum()))
        checks.append(dict(sigma=sig, Lam=L, dev=dev, conv=conv, mg=mg, lim=lim, mc=mc,
                           it={n: (grid[n]['it'], grid[n]['err']) for n in GRIDS}))
        sols[(sig, L)] = sol
        print({k: rows[-1][k] for k in ('sigma', 'Lam') + QUANT}, mc, flush=True)
with open(OUTDIR / 'data' / 'stochastic.csv', 'w') as fh:
    keys = list(rows[0])
    fh.write(','.join(keys) + '\n')
    for r_ in rows:
        fh.write(','.join(f'{r_[k]:.6g}' for k in keys) + '\n')
L = ['% generated by code/scripts/stochastic.py; do not edit']
for r_ in rows:
    L.append(f"{100*r_['sigma']:.0f} & {lam_label(r_['Lam'])} & {100*r_['mean_z']:.2f} & {r_['sd_lnz']:.2f} & {100*r_['mean_g']:.2f} & "
             f"{100*r_['log_g']:.2f} & {r_['sd_ratio']:.2f} & {r_['lag_slope']:.2f}\\\\")
(OUTDIR / 'tables' / 'tbl_stochastic.tex').write_text('\n'.join(L) + '\n')

# summary of the numerical checks, quoted in the notes to Table 2 of the paper
NAME = dict(mean_z='E z (points)', sd_lnz='s.d. ln z', mean_g='E g (points)', sd_ratio='s.d. ratio', lag_slope='lag slope')
with open(OUTDIR / 'stochastic_checks.txt', 'w') as fh:
    fh.write('Richardson extrapolation over grids of %s points. For each entry, in printed units: the values on the three\n'
             'grids, the limit (printed in the table), the first-order extrapolation from the two finer grids, the\n'
             'difference between the two, and the distance from the limit to the nearest rounding boundary.\n' % ', '.join(map(str, GRIDS)))
    for c in checks:
        fh.write(f"sigma = {100*c['sigma']:.0f}%, Lambda = {lam_label(c['Lam'])}: HJB sweeps and final change "
                 + ', '.join(f"n={n}: {c['it'][n][0]}, {c['it'][n][1]:.1e}" for n in GRIDS) + '\n')
        for q in QUANT:
            k = SCALE[q]
            fh.write(f"  {NAME[q]:13s} " + ' '.join(f"{k*c['mg'][n][q]:.5f}" for n in GRIDS)
                     + f" | limit {k*c['lim'][q]:.5f} | two finer grids {k*c['conv'][q]['lin_fine']:.5f}"
                     + f" | difference {c['conv'][q]['diff']:.1e} | to rounding boundary {c['conv'][q]['margin']:.5f}\n")
    for q in QUANT:
        fh.write(f"{NAME[q]}: max over the cells of |limit - value on {GRIDS[0]} points| {max(c['conv'][q]['from800'] for c in checks):.5f}, "
                 f"of |limit - extrapolation from the two finer grids| {max(c['conv'][q]['diff'] for c in checks):.1e}\n")
    for name, lab in (('fine', 'grid twice as fine (1600 points)'), ('top', 'top of the grid 0.5 higher in ln z'),
                      ('penalty', 'penalty at the top: g = -300% instead of -100%')):
        d = {q: max(c['dev'][name][q] for c in checks) for q in QUANT}
        fh.write(f"{lab}, against {GRIDS[0]} points: max |change| in E z {100*d['mean_z']:.5f} points, s.d. ln z {d['sd_lnz']:.5f}, "
                 f"E g {100*d['mean_g']:.5f} points, s.d. ratio {d['sd_ratio']:.5f}, lag slope {d['lag_slope']:.5f}\n")
    fh.write(f"Monte Carlo check on the grid of {GRIDS[-1]} points: {SIM['paths']} paths of {SIM['T']:.0f} years, first {SIM['burn']:.0f} dropped "
             f"({SIM['paths'] * (int(SIM['T']) - int(SIM['burn']) - 1)} annual observations), seeds {SEEDS}; steps of a week and of half a week on the\n"
             'same Brownian paths, and their linear extrapolation to a zero step; generator: cdot.stochastic.annual_moments on the same grid.\n')
    worst = dict(ratio=0.0, slope=0.0, ratio_week=0.0, slope_week=0.0, ratio_seed=0.0, slope_seed=0.0)
    for c in checks:
        gen = c['mg'][GRIDS[-1]]
        fh.write(f"sigma = {100*c['sigma']:.0f}%, Lambda = {lam_label(c['Lam'])}: generator s.d. ratio {gen['sd_ratio']:.4f}, lag slope {gen['lag_slope']:.4f}\n")
        for m_ in c['mc']:
            fh.write(f"  seed {m_['seed']}: s.d. ratio week {m_['week'][0]:.4f}, half week {m_['half'][0]:.4f}, zero step {m_['zero'][0]:.4f}; "
                     f"lag slope week {m_['week'][1]:.4f}, half week {m_['half'][1]:.4f}, zero step {m_['zero'][1]:.4f}\n")
            worst['ratio'] = max(worst['ratio'], abs(m_['zero'][0] - gen['sd_ratio']))
            worst['slope'] = max(worst['slope'], abs(m_['zero'][1] - gen['lag_slope']))
            worst['ratio_week'] = max(worst['ratio_week'], abs(m_['week'][0] - gen['sd_ratio']))
            worst['slope_week'] = max(worst['slope_week'], abs(m_['week'][1] - gen['lag_slope']))
        worst['ratio_seed'] = max(worst['ratio_seed'], max(m_['zero'][0] for m_ in c['mc']) - min(m_['zero'][0] for m_ in c['mc']))
        worst['slope_seed'] = max(worst['slope_seed'], max(m_['zero'][1] for m_ in c['mc']) - min(m_['zero'][1] for m_ in c['mc']))
    fh.write(f"Monte Carlo, zero step against generator: max |difference| in s.d. ratio {worst['ratio']:.4f}, in lag slope {worst['slope']:.4f}\n")
    fh.write(f"Monte Carlo, weekly step against generator: max |difference| in s.d. ratio {worst['ratio_week']:.4f}, in lag slope {worst['slope_week']:.4f}\n")
    fh.write(f"Monte Carlo, zero step, range over the seeds: max in s.d. ratio {worst['ratio_seed']:.4f}, in lag slope {worst['slope_seed']:.4f}\n")
    fh.write('Lambda/(sigma^2/2): ' + ', '.join(f"{L_ / (0.5 * s_ ** 2):.0f}" for s_ in SIGMAS for L_ in LAMS) + '\n')
    fh.write('beta - E z, points: ' + ', '.join(f"{100 * (BETA - r_['mean_z']):.4f}" for r_ in rows) + '\n')
    fh.write('reference line in Figure 7 (right): log benchmark r - beta - sigma^2/2 = '
             f'{100*(R - BETA - 0.5*0.15**2):.3f}%\n')
print((OUTDIR / 'stochastic_checks.txt').read_text())

# Figure 7 carries a grid, like the other five figures that keep one; see the note at setup() in
# scripts/figures.py. In short: the grid was lost on 25 October 2026, when code/cdot/style.py was
# replaced by the house master Styles/figstyle.py, which deliberately leaves `axes.grid` unset,
# and every figure of this paper lost its grid silently. It is put back in the figure scripts and
# not in the style, because the style says how a grid looks and the figure decides whether it has
# one; the colour and weight therefore stay with the master and are not set here.
setup(**{'axes.grid': True})
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
# One hue per family, as cdot.style sets it out. The three curves are one family, growth utility
# at three tolerances, so lightness orders them; and because nothing here may be distinguished by
# colour alone on a page printed in black and white, the dash pattern orders them as well. The
# dotted reference lines below are furniture and take neither.
for L_, col, ls in zip((0.2, 1.0, 17.0), (BLUE_LIGHT, BLUE, BLUE_DARK),
                       ('-', (0, (5, 2)), (0, (4, 1.5, 1, 1.5)))):
    s_ = sols[(0.15, L_)]
    dens = s_['p'] / np.diff(s_['x'])[0]
    ax[0].plot(s_['z'], dens, color=col, ls=ls, lw=MODEL_LW, label=rf'$\Lambda={L_:g}$')
    ax[1].plot(s_['z'], s_['g'], color=col, ls=ls, lw=MODEL_LW)
for a_ in ax:
    a_.axvline(BETA, color=INK2, lw=0.8, ls=':')
    a_.set_xlim(0, 0.09); a_.set_xlabel(r'$z=c/k$')
ax[0].set_ylabel(r'density of $\ln z$'); ax[0].legend(frameon=False)
g_log = R - BETA - 0.5 * 0.15 ** 2          # log benchmark: mean growth r - beta - sigma^2/2
ax[1].axhline(g_log, color=INK2, lw=0.8, ls=':')
ax[1].text(0.089, g_log, r'log benchmark $r-\beta-\varsigma^2/2$', ha='right', va='bottom', fontsize=ANNOT, color=INK)
ax[1].set_ylim(-0.3, 0.3); ax[1].set_ylabel(r'growth rate $g$')
fig.tight_layout(); fig.savefig(OUTDIR / 'figures' / 'fig_stochastic.pdf', bbox_inches="tight")
print('done')
