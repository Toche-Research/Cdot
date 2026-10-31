"""Verification, not an output script: it produces no figure, table or out/ file.

Derives the characterization of Section 4 from first principles and checks it: homogeneity of the value
function in (k, c), the HJB equation in z = c/k, the first-order condition u'(g) = -z V'(z), the envelope
condition, and hence the policy ODE dg/dz = Lambda(g) (z - beta) / (z (g - r + z)), which is the ratio
gdot/zdot of eq. (pe) in Proposition 4. It also recovers the slopes of the separatrices at the steady
state and confirms that the stable one is Lambda*/eps.

Written against an earlier note by the author, whose envelope condition had p (z - beta)/z where the
correct expression is p (beta - z)/z. The script prints both, so that the sign is on the record; the
paper carries the corrected version. The last block compares the policy ODE with the numerical saddle
path of cdot/pe.py for one CARA and one HARA felicity.
Run from code/:  PYTHONPATH=. python3 scripts/abel_hjb.py
"""
import sys
import sympy as sp
import numpy as np

z, r, b, k, c = sp.symbols('z r beta k c', positive=True)
g = sp.Function('g')(z)
V = sp.Function('V')
u = sp.Function('u')

# 1. Homogeneity: W(k, c) = V(c/k). Drift terms W_c * g c + W_k * (r k - c), written in z.
W = V(c / k)
drift = sp.diff(W, c) * sp.Symbol('G') * c + sp.diff(W, k) * (r * k - c)
drift_z = sp.simplify(drift.subs(c, z * k))
target = sp.Derivative(V(z), z) * z * (sp.Symbol('G') - r + z)
print('HJB drift = V\'(z) z (g - r + z):', sp.simplify(drift_z - target) == 0, '  drift in z:', drift_z)

# 2. Envelope. With the maximizing g(z), d/dz of the HJB (the g-derivative term vanishes by the FOC):
#    beta V' = d/dz[V'(z) z] (g - r + z) + V'(z) z.   With p = -z V'(z):  V' = -p/z,  (zV')' = -p'.
p = sp.Function('p')(z)
Vp = -p / z
env = sp.Eq(r * 0 + sp.Symbol('b') * Vp, -sp.diff(p, z) * (g - r + z) + Vp * z)
sol_pprime = sp.solve(env, sp.diff(p, z))[0]
print('envelope: p\'(z) (g - r + z) =', sp.factor(sp.simplify(sol_pprime * (g - r + z))))
print('   claim was p (z - beta)/z; correct is p (beta - z)/z  (sign error in the claim)')

# 3. Policy ODE: p = u'(g(z)), p' = u''(g) g'(z), Lambda = -u'/u''.
Lam = sp.Symbol('Lambda', positive=True)
gp = sp.Symbol('gp')
# p' = -(p/Lambda) g'  ->  -(p/Lambda) gp (g - r + z) = p (beta - z)/z
gp_sol = sp.solve(sp.Eq(-(1 / Lam) * gp * (sp.Symbol('gg') - r + z), (sp.Symbol('b') - z) / z), gp)[0]
print('dg/dz =', sp.factor(gp_sol), '  (= Lambda (z - beta) / (z (g - r + z)), i.e. gdot/zdot of eq. (pe))')

# 4. Slope of the separatrices at (beta, r - beta): s = Lambda* / (beta (1 + s))  (l'Hopital)
s, L, bb = sp.symbols('s L b', real=True)
roots = sp.solve(sp.Eq(bb * s * (1 + s), L), s)
print('slopes at steady state (correct sign):', roots)
eps = (bb - sp.sqrt(bb**2 + 4 * bb * L)) / 2
print('  stable slope = Lambda*/eps ?', [sp.simplify(rt - L / eps) for rt in roots])
print('  with the claim\'s sign: beta s (1+s) = -Lambda*, roots', sp.solve(sp.Eq(bb * s * (1 + s), -L), s),
      '(complex when Lambda* > beta/4)')

# 5. Numerical check on the saddle path of cdot/pe.py
from cdot.utility import CARA, HARA
from cdot import pe
for ut in (CARA(0.02), HARA(0.5, -0.02)):
    R, B = 0.05, 0.03
    Z, G = pe.saddle_path(ut, R, B)
    m = (Z > 0.005) & (Z < 0.06) & (np.abs(Z - B) > 1e-3)
    Zm, Gm = Z[m], G[m]
    dG = np.gradient(Gm, Zm)
    rhs = ut.Lam(Gm) * (Zm - B) / (Zm * (Gm - R + Zm))
    print(f'{ut}: max |dG/dz - Lam(z-beta)/(z(g-r+z))| / max|dG/dz| =',
          f'{np.max(np.abs(dG - rhs)) / np.max(np.abs(dG)):.2e};  with claim sign: '
          f'{np.max(np.abs(dG + rhs)) / np.max(np.abs(dG)):.2e}')
