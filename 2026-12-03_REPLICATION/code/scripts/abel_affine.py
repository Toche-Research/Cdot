"""Verification, not an output script: it produces no figure, table or out/ file.

Establishes the last sentence of the Remark on an exact benchmark at the end of Section 4 of the paper: a straight
saddle path is never optimal under the paper's Assumption on utility. If a line g = A + b z through the
steady state is invariant under eq. (pe), then Lambda(g) = (1 + b)(g - A) along it; stability forces
b < -1, so Lambda(g) = sigma (A - g) with sigma = -(1 + b) > 0 and u'(g) proportional to (A - g)^(1/sigma),
which vanishes at the bliss growth rate A and so violates the Assumption. The two edge cases b = 0 and
b = -1 are ruled out separately, and the quadratic case sigma = 1 is worked through as an illustration.
The closing block confirms numerically that pe.saddle_path returns exactly that line when such a
tolerance function is supplied.
Uses the policy ODE dg/dz = Lambda(g) (z - beta) / (z (g - r + z)) derived in abel_hjb.py.
Run from code/:  PYTHONPATH=. python3 scripts/abel_affine.py
"""
import sys
import sympy as sp

z, r, beta = sp.symbols('z r beta', positive=True)
A, b, gg = sp.symbols('A b g', real=True)

# Line g = A + b z is invariant for the flow (zdot, gdot) = (z (z+g-r), Lambda(g)(z-beta)) iff
# gdot = b zdot on it:  Lambda(A + b z) (z - beta) = b z (A + b z - r + z).
lam_on_line = b * z * (A + b * z - r + z) / (z - beta)
# Lambda must be finite at z = beta (the line must pass through the steady state when b != 0):
cond = sp.solve(sp.Eq((b * z * (A + b * z - r + z)).subs(z, beta), 0), A)
print('regularity at z = beta forces A =', cond)
Asol = r - (1 + b) * beta
lam = sp.factor(sp.simplify(lam_on_line.subs(A, Asol)))
lam_g = sp.factor(lam.subs(z, (gg - Asol) / b))
print('Lambda along the line, as a function of g:', lam_g, '  i.e. (1+b)(g - A)')
zdot = sp.factor((z * (z + Asol + b * z - r)))
print('zdot on the line:', zdot, '  -> stable at beta iff 1 + b < 0')
gstar = r - beta
print('Lambda(g*) =', sp.factor(lam_g.subs(gg, gstar)), '  = b(1+b) beta  > 0 when b < -1')

# Utility with Lambda = (1+b)(g - A) = sigma (A - g), sigma = -(1+b) > 0:  (ln u')' = -1/Lambda
sig = sp.symbols('sigma', positive=True)
up = sp.Function('up')
sol = sp.dsolve(sp.Eq(up(gg).diff(gg) / up(gg), -1 / (sig * (A - gg))), up(gg))
print('u\'(g) =', sol.rhs, '  (bliss-point HARA: u\' -> 0 at g = A; sigma = 1 is quadratic)')

# Quadratic example: u = -(A - g)^2/2, sigma = 1, b = -2, A = r + beta. Policy g = r + beta - 2 z; zdot = beta z - z^2.
sigma = 1
bq, Aq = -1 - sigma, r + sigma * beta
print('quadratic: policy g =', Aq + bq * z, '; zdot =', sp.expand(z * (z + Aq + bq * z - r)), '(logistic)')
L = sp.Symbol('L', positive=True)
eps = (beta - sp.sqrt(beta**2 + 4 * beta * L)) / 2
Lstar = sigma * (Aq - gstar)
print('  check stable slope Lambda*/eps = -(1+sigma):', sp.simplify((L / eps).subs(L, Lstar)))

# Edge cases
print('b = 0: invariance needs Lambda(A)(z - beta) = 0 for all z, so Lambda(A) = 0: excluded (u\'\' < 0 finite)')
print('b = -1: Lambda = 0 identically; the line is the zdot = 0 locus g = r - z, no convergence: excluded')
print('-1 < b, b != 0: Lambda = sigma (g - A) with sigma = 1 + b > 0, i.e. the paper\'s HARA with a = A = r - sigma beta;'
      ' the line g = a + (sigma - 1) z is then the UNSTABLE manifold (zdot = sigma z (z - beta)).')

# Numerical check: saddle path of cdot/pe.py for Lambda = sigma (A - g) is the line g = A - (1+sigma) z
import numpy as np
from cdot import pe


class Bliss:
    def __init__(self, sigma, A):
        self.sigma, self.A, self.g_min = sigma, A, -np.inf

    def Lam(self, g):
        return self.sigma * (self.A - np.asarray(g))


R, B = 0.05, 0.03
for s_ in (0.5, 1.0, 2.0):
    ut = Bliss(s_, R + s_ * B)
    Z, G = pe.saddle_path(ut, R, B, zlim=(1e-3, 0.2), glim=(-0.5, ut.A - 1e-4))
    print(f'Bliss sigma={s_}: max |G(z) - (A - (1+sigma) z)| on saddle path = '
          f'{np.max(np.abs(G - (ut.A - (1 + s_) * Z))):.2e}  (z in [{Z.min():.3f}, {Z.max():.3f}])')
