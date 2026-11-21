"""Model moments for the table of evidence (audit/review_2026-11-16/EVIDENCE_NEEDED_2026-11-16.md).

For the risky-return model of Section 6 (same calibration and grid as scripts/stochastic.py) this script adds
one moment that scripts/stochastic.py does not compute: the first-order autocorrelation of annual consumption
growth, which is what a regression of consumption growth on its own lag estimates. It also repeats the two
moments of Table 2 (ratio of standard deviations, lag slope on wealth growth) from the same simulations, so
that the three can be read together, and reports each with three seeds.

Annual growth is the change in ln c between two dates one year apart (point in time, not a time average), as
in cdot.stochastic.simulate.

A second block reports the first-order autocorrelation of QUARTERLY consumption growth, the frequency of most
of the estimates collected by Havranek, Rusnak and Sokolova (2017), in two forms: growth between two dates
one quarter apart, and growth of consumption averaged over the quarter (national accounts measure a flow
over the quarter, and time averaging raises the measured autocorrelation). The simulation is that of
cdot.stochastic.simulate with ln c recorded every week. This block includes tolerances above the grid of
Table 2, with a grid-refinement check of the autocorrelation for each.

Writes out/evidence_moments.txt.   Run from code/:  PYTHONPATH=. python3 scripts/evidence_moments.py
"""
from pathlib import Path
import numpy as np
from cdot.utility import CARA
from cdot import stochastic as S

R, BETA = 0.05, 0.03
SIGMAS = (0.10, 0.15)
LAMS = (0.2, 1.0, 5.0, 17.0)
OUT = Path(__file__).resolve().parents[1] / 'out'
lines = ['Risky return, CARA utility, r = 5%, beta = 3%. Simulation of 4,000 years, first 200 discarded, three seeds.',
         'sd ratio: s.d. of annual consumption growth over s.d. of annual wealth growth (Table 2).',
         'lag slope: annual consumption growth on the previous year\'s wealth growth (Table 2).',
         'autocorr: first-order autocorrelation of annual consumption growth (not in Table 2).',
         'Each cell: seed 1 (the seed of Table 2), then the range over seeds 1 to 3 in brackets.',
         f'{"sigma":>6s} {"Lambda":>7s} {"sd ratio":>22s} {"lag slope":>22s} {"autocorr":>22s}']
for sig in SIGMAS:
    for L in LAMS:
        sol = S.solve_hjb(CARA(L), R, BETA, sig, n=800, x_hi=np.log(BETA) + 3.0)
        res = []
        for seed in (1, 2, 3):
            dc, dk = S.simulate(sol, R, BETA, sig, T=4000.0, dt=1 / 52, seed=seed)
            X = np.column_stack([np.ones(len(dc) - 1), dk[:-1]])
            slope = np.linalg.lstsq(X, dc[1:], rcond=None)[0][1]
            res.append((dc.std() / dk.std(), slope, np.corrcoef(dc[1:], dc[:-1])[0, 1]))
        res = np.array(res)
        cells = [f'{res[0, j]:.3f} [{res[:, j].min():.3f}, {res[:, j].max():.3f}]' for j in range(3)]
        lines.append(f'{100*sig:6.0f} {L:7g} {cells[0]:>22s} {cells[1]:>22s} {cells[2]:>22s}')
        print(lines[-1], flush=True)


def simulate_weekly(sol, sigma, T=4000.0, dt=1 / 52, seed=1, burn=200.0):
    """The simulation of cdot.stochastic.simulate, returning ln c at every weekly step after the burn-in."""
    rng = np.random.default_rng(seed)
    xg, gg = sol['x'], sol['g']
    n = int(T / dt)
    x = np.log(BETA); lc = 0.0; lk = lc - x
    LC = np.empty(n)
    sq = np.sqrt(dt)
    for i in range(n):
        g = np.interp(x, xg, gg)
        z = np.exp(x)
        lc += g * dt
        lk += (R - z - 0.5 * sigma ** 2) * dt + sigma * sq * rng.standard_normal()
        x = min(max(lc - lk, xg[0]), xg[-1])
        LC[i] = lc
    return LC[int(burn / dt):]


def quarterly_autocorr(LC):
    q = 13
    m = (len(LC) // q) * q
    point = np.diff(LC[:m][q - 1::q])                                  # growth between quarter ends
    avg = np.diff(np.log(np.exp(LC[:m]).reshape(-1, q).mean(axis=1)))   # growth of the quarterly average
    ac = lambda v: np.corrcoef(v[1:], v[:-1])[0, 1]
    return ac(point), ac(avg)


lines += ['', 'Quarterly consumption growth, sigma = 10%: first-order autocorrelation.',
          'point: growth between quarter ends. average: growth of consumption averaged over the quarter.',
          'Each cell: seed 1, then the range over seeds 1 to 3. fine grid: seed 1 on a grid twice as fine (1600 points).',
          f'{"Lambda":>7s} {"half-life":>10s} {"point":>22s} {"average":>22s} {"fine grid (point, average)":>28s}']
for L in (1.0, 5.0, 17.0, 50.0, 150.0):
    sol = S.solve_hjb(CARA(L), R, BETA, 0.10, n=800, x_hi=np.log(BETA) + 3.0)
    res = np.array([quarterly_autocorr(simulate_weekly(sol, 0.10, seed=seed)) for seed in (1, 2, 3)])
    fine = quarterly_autocorr(simulate_weekly(S.solve_hjb(CARA(L), R, BETA, 0.10, n=1600, x_hi=np.log(BETA) + 3.0), 0.10, seed=1))
    hl = np.log(2) / abs((BETA - np.sqrt(BETA ** 2 + 4 * BETA * L)) / 2)
    cells = [f'{res[0, j]:.3f} [{res[:, j].min():.3f}, {res[:, j].max():.3f}]' for j in range(2)]
    lines.append(f'{L:7g} {hl:10.2f} {cells[0]:>22s} {cells[1]:>22s} {fine[0]:>13.3f}, {fine[1]:.3f}')
    print(lines[-1], flush=True)
(OUT / 'evidence_moments.txt').write_text('\n'.join(lines) + '\n')
