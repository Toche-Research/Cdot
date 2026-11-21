"""The numbers quoted in the running text of Sections 4 and 5 that appear in no table.

Writes out/calibration.txt, line by line, with:
    the steady-state gross saving rate (20.8% in the paper);
    half-lives of c/k under linear technology at three tolerances, and the tolerance that gives a
        half-life of one year (about 17);
    half-lives of the slower stable root under neoclassical technology against Lambda, including the
        oscillation threshold Lambda_0 and the limit as Lambda grows;
    the saving rate on impact and at its peak after losses of 20% and 50% of capital;
    how far consumption drifts down, and for how long, on the paths of Figure 3 of the paper;
    the Lambda that minimizes the neoclassical half-life, and the Lambda at which that half-life equals
        the one of the log Ramsey model;
    the overshooting of capital after a loss of 20%, and how close the saving path at Lambda = 17 stays
        to the log Ramsey path after its peak.

The lines about the time paths are labelled "Figure 4" in the output, after the file name
fig_paths_linear; that figure is numbered 3 in the paper. See the header of scripts/figures.py.
Run from code/:  PYTHONPATH=. python3 scripts/calibration.py
"""
from pathlib import Path
import numpy as np
from cdot.utility import CARA
from cdot import ge

B = 0.03
tech = ge.Tech(A=1.0, alpha=1 / 3, delta=0.05)
ss = ge.steady_state(tech, B)
s_ss = 100 * (1 - ss[3] / ss[2] ** tech.alpha)                 # gross saving: 1 - c/f(k), f(k) = k^alpha
lines = [f'steady-state gross saving rate {s_ss:.2f}%']
for L in (0.2, 1.0, 17.0):
    eps = (B - np.sqrt(B * B + 4 * B * L)) / 2
    lines.append(f'linear technology, Lambda = {L}: half-life of c/k {np.log(2) / -eps:.2f} years')
e = np.log(2)
lines.append(f'Lambda giving a one-year half-life (linear): {(e * e + B * e) / B:.2f}')
cy = (1 - tech.alpha) * (B + tech.delta) * ((B + tech.delta) / tech.alpha - tech.delta)
for L in (0.2, 0.5, 1.0, 4 * cy / B, 2.0, 17.0, 1e4):
    disc = complex(B * L * (B * L - 4 * cy))
    roots = [B / 2 - np.sqrt(0.5 * (B * L + B * B / 2 + sgn * np.sqrt(disc))) for sgn in (1, -1)]
    slow = max(r.real for r in roots)
    lines.append(f'neoclassical, Lambda = {L:.3f}: half-life of the slower stable root {np.log(2) / -slow:.2f} years')
t = np.linspace(0, 300, 30001)
for L in (0.2, 17.0):
    for loss in (0.2, 0.5):
        sol = ge.solve_path(CARA(L), tech, B, (1 - loss) * ss[2], ss[3], T=600, n=4001)
        g, th, k, c = sol.sol(t)
        s = 100 * (1 - c / k ** tech.alpha)
        i = np.argmax(s)
        lines.append(f'Lambda = {L}, loss {int(100 * loss)}%: impact saving {s[0]:.2f}%, peak {s[i]:.2f}% after {t[i]:.1f} years')

# Section 4, Figure 4: the drift of consumption before it accelerates (linear technology, r = 5%, c/k = 5% at t = 0)
from cdot import pe
R = 0.05
for L in (0.02, 0.2):
    P = pe.path(CARA(L), R, B, 0.05, T=120, n=12001)
    lc = np.log(P['c'] / P['c'][0]); i = np.argmin(lc)
    lines.append(f'Figure 4, Lambda = {L}: consumption falls by {100 * (1 - np.exp(lc[i])):.1f}% over {P["t"][i]:.1f} years')
# Section 5: half-life of the slower stable root on a fine grid of Lambda
def half_life(L):
    """Half-life in years of the slower of the two stable roots, neoclassical technology, CARA tolerance L."""
    w, _ = ge.eigen(CARA(L), tech, B)
    return np.log(2) / -w[w.real < 0].real.max()
lam_R = (B - np.sqrt(B * B - 4 * ss[3] * tech.d2y(ss[2]))) / 2
hR = np.log(2) / -lam_R
Ls = np.logspace(-2, 3, 4001); H = np.array([half_life(L) for L in Ls])
lines.append(f'log Ramsey half-life {hR:.2f} years; threshold Lambda {4 * cy / B:.3f}; '
             f'half-life minimized at Lambda = {Ls[H.argmin()]:.3f} ({H.min():.2f} years)')
cross = Ls[:-1][np.diff(np.sign(H - hR)) != 0]
lines.append('Lambda at which the half-life equals that of log Ramsey: ' + ', '.join(f'{x:.3f}' for x in cross))
# Section 5: overshooting of capital after a 20% loss, and the Lambda = 17 saving path against log Ramsey
for L in (0.02, 0.05, 0.2, 1.0, 2.0):
    sol = ge.solve_path(CARA(L), tech, B, 0.8 * ss[2], ss[3], T=600, n=4001)
    k = sol.sol(t)[2] / ss[2]
    lines.append(f'Lambda = {L}, loss 20%: capital overshoots its steady state by {100 * max(k.max() - 1, 0):.3f}%')
sol = ge.solve_path(CARA(17.0), tech, B, 0.8 * ss[2], ss[3], T=600, n=4001)
_, _, k, c = sol.sol(t); s17 = 100 * (1 - c / k ** tech.alpha)
solR = ge.ramsey_path(1.0, tech, B, 0.8 * ss[2], T=600, n=4001)
kR, cR = solR.sol(t); sR = 100 * (1 - cR / kR ** tech.alpha)
after = t >= t[np.argmax(s17)]
lines.append(f'Lambda = 17, loss 20%: after the peak, saving within {np.abs(s17 - sR)[after].max():.2f} points of log Ramsey')
Path('out').mkdir(exist_ok=True)
Path('out/calibration.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
