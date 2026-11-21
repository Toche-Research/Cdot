"""The numbers on the calibration Lambda = 54.1 that are quoted in the running text and appear in no table.

Writes out/calibration_lambda.txt with:
    the map between the tolerance Lambda, the stable eigenvalue with linear technology
        eps = (beta - sqrt(beta^2 + 4 beta Lambda))/2 (cdot.habit.eigen), the half-life of the consumption-wealth
        ratio ln 2/|eps| and the quarterly persistence of consumption growth exp(-|eps|/4), for the values of
        Lambda used in the paper and for the calibration Lambda = e + e^2/beta, e = -4 ln 0.73;
    the tolerances that give the persistences 0.45 to 0.76 quoted in the wealth section;
    the ratio Lambda/(varsigma^2/2) quoted in the section on a risky return;
    with neoclassical technology (f(k) = k^(1/3), delta = 5%, beta = 3%) and a loss of 20% or 50% of capital at
        Lambda = 17 and at the calibration: the roots, the saving rate on impact and at its peak, the date at which
        the saving rate is back at its steady-state value, the largest distance from the saving rate of the log
        Ramsey model from the peak onwards, and the cost d of the transition against that of the log Ramsey model
        (scripts/welfare_cost.py, as in scripts/make_tables.py).

Merged on 21 November 2026 from the former x_lambda_map.py and the text numbers of x_lambda_rows.py; the table rows
that x_lambda_rows.py computed are now written by make_tables.py and stochastic.py.
Run from code/:  PYTHONPATH=. python3 scripts/calibration_lambda.py
"""
from pathlib import Path
import numpy as np
from cdot.utility import CARA
from cdot import ge
from cdot import habit as H
from scripts.welfare_cost import HORIZONS, loss_growth, loss_ramsey, d_growth, d_ramsey

BETA = 0.03


def lam_for_chi(chi, beta=BETA):
    """The tolerance at which the quarterly persistence exp(-|eps|/4) is chi (as in scripts/wealth_dynamics.py)."""
    e = -4 * np.log(chi)
    return e + e * e / beta


LAM_CAL = lam_for_chi(0.73)
out = ['Lambda -> eigenvalue, half-life (years), quarterly persistence; linear technology, beta = 0.03']
for L in (0.02, 0.05, 0.2, 1.0, 2.0, 5.0, 17.0, LAM_CAL):
    e = H.eigen(L, BETA)
    out.append('  Lambda = %8.3f: eps = %.5f, half-life %.3f, persistence %.4f' % (L, e, np.log(2) / -e, np.exp(e / 4)))
out.append('persistence chi -> Lambda')
for chi in (0.45, 0.6, 0.71, 0.73, 0.75, 0.76):
    L = lam_for_chi(chi)
    out.append('  chi = %.2f: Lambda = %.2f, half-life %.3f years' % (chi, L, np.log(2) / -H.eigen(L, BETA)))
e = np.log(2)
out.append('Lambda for a half-life of one year: %.2f' % (e + e * e / BETA))
out.append('Lambda/(varsigma^2/2): ' + ', '.join('Lambda=%.4g, varsigma=%.2f: %.0f' % (L, s, L / (0.5 * s * s))
                                               for L in (0.2, 17.0, LAM_CAL) for s in (0.10, 0.15)))

tech = ge.Tech(A=1.0, alpha=1 / 3, delta=0.05)
ss = ge.steady_state(tech, BETA)
c0 = ss[3]
t = np.linspace(0, 300, 30001)
srate = lambda k, c: 100 * (1 - c / (tech.A * k ** tech.alpha))
s_ss = srate(ss[2], ss[3])
out.append('neoclassical technology: steady-state gross saving rate %.3f%%' % s_ss)
w, _ = ge.eigen(CARA(LAM_CAL), tech, BETA)
out.append('  Lambda = %.3f: roots of the linearised system %s' % (LAM_CAL, np.array2string(np.sort_complex(w), precision=5)))
st = w[w.real < 0].real
out.append('  quarterly persistence exp(root/4): fast stable root %.4f, slow stable root %.4f (half-life %.2f years)'
           % (np.exp(st.min() / 4), np.exp(st.max() / 4), np.log(2) / -st.max()))
for L in (17.0, LAM_CAL):
    for loss in (0.2, 0.5):
        sol = ge.solve_path(CARA(L), tech, BETA, (1 - loss) * ss[2], c0, T=600, n=4001)
        g, th, k, c = sol.sol(t)
        s = srate(k, c)
        solR = ge.ramsey_path(1.0, tech, BETA, (1 - loss) * ss[2], T=600, n=4001)
        kR, cR = solR.sol(t); sR = srate(kR, cR)
        i = int(np.argmax(s))
        back = t[np.argmax(s >= s_ss)]                  # first date at which saving is back at its steady-state value
        d, _ = d_growth(L, loss_growth(L, loss, HORIZONS[-1]))
        dR, _ = d_ramsey(1.0, loss_ramsey(1.0, loss, HORIZONS[-1]))
        out.append('  Lambda = %.3f, loss %d%%: impact saving %.2f%%, peak %.2f%% (%.2f points above the steady state) after %.2f years; '
                   'back at the steady-state rate after %.2f years; log Ramsey on impact %.2f%%; from the peak onwards within %.2f points '
                   'of log Ramsey; capital overshoot %.4f%%; cost d %.4f points, log Ramsey %.4f'
                   % (L, 100 * loss, s[0], s[i], s[i] - s_ss, t[i], back, sR[0], np.abs(s - sR)[t >= t[i]].max(),
                      100 * max(k.max() / ss[2] - 1, 0), 100 * d, 100 * dR))
Path('out').mkdir(exist_ok=True)
Path('out/calibration_lambda.txt').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
