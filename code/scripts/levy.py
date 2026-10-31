"""Appendix C: the cost of a levy on initial wealth with growth utility (linear technology, CARA felicity), against the
log benchmark measured in the units of Proposition 1 with psi0 = u'(r - beta).

A levy at rate ell leaves consumption unchanged and raises z = c/k from z0 to z1 = z0/(1 - ell). The growth consumer
loses V(z0) - V(z1), where V(z) is the value of the optimal plan from z; the log consumer, in units of psi0, loses
psi0 * (-ln(1 - ell)) = psi0 * ln(z1/z0). From the steady state (z0 = beta) the growth consumer loses more; when the
levy moves z toward beta (z0 < z1 <= beta) she can lose less.

Writes out/levy.txt. The two comparisons quoted in Appendix C are the rows for Lambda = 0.2: a levy of
25% from the steady state costs 7.4% more than the level effect (ratio 1.074), and a levy of 50% that
raises z from 1.5% to beta costs 13.5% less (ratio 0.865). The accuracy check in the first line of each
block compares the computed value at the steady state with its exact value u(r - beta)/beta.
Run from code/:  PYTHONPATH=. python3 scripts/levy.py
"""
from pathlib import Path
import numpy as np
from cdot.utility import CARA
from cdot import pe

R, BETA = 0.05, 0.03
T, N = 1500.0, 150001


def value(ut, z0):
    """V(z0) = int_0^T e^{-beta t} u(g_t) dt along the optimal path, plus the tail u(r-beta) e^{-beta T}/beta."""
    P = pe.path(ut, R, BETA, z0, T=T, n=N)
    return pe.welfare(ut, BETA, P['t'], P['g']) + np.exp(-BETA * T) * float(ut.u(R - BETA)) / BETA


lines = ['CARA felicity, r = 5%, beta = 3%; cost of a levy that moves z = c/k from z0 to z1 = z0/(1 - ell)',
         'columns: Lambda, z0 (%), z1 (%), levy rate ell (%), growth-utility loss V(z0) - V(z1), '
         'log loss psi0*ln(z1/z0) with psi0 = u\'(r - beta), ratio']
for L in (0.2, 1.0):
    ut = CARA(L)
    psi0 = float(ut.du(R - BETA))
    exact = float(ut.u(R - BETA)) / BETA
    lines.append(f'Lambda = {L}: accuracy check V(beta) = {value(ut, BETA):.6f} against u(r-beta)/beta = {exact:.6f}')
    for z0, z1 in ((0.03, 0.04), (0.03, 0.06), (0.015, 0.03), (0.02, 0.025), (0.04, 0.05)):
        loss = value(ut, z0) - value(ut, z1)
        logloss = psi0 * np.log(z1 / z0)
        lines.append(f'  Lambda = {L:g}: z0 = {100*z0:.1f}, z1 = {100*z1:.1f}, ell = {100*(1 - z0/z1):.1f}%: '
                     f'growth loss {loss:.4f}, log loss {logloss:.4f}, ratio {loss/logloss:.3f}')
Path('out').mkdir(exist_ok=True)
Path('out/levy.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
