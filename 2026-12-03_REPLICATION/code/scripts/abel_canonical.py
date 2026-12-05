"""Verification, not an output script: it produces no figure, table or out/ file.

Checks the exact benchmark of the Remark at the end of Section 4 of the paper. The policy ODE is reduced to the
canonical Abel form y y' - y = f(x), by two routes, for CARA utility and for the paper's HARA utility.
Neither reduction yields an elementary f in general, which is why the paper offers a closed form only on
the knife edge a = r - sigma beta. On that family the substitution w = (g - a)/z makes the equation linear
in z(w), and the script verifies that the closed form
    z = beta (1 + v) F(v),  g = a + (sigma - 1) beta F(v),  F(v) = 2F1(1, m; m+1; -v),  m = sigma/(sigma-1)
solves it, that it agrees with the numerical saddle path of cdot/pe.py to about 1e-13, that the stable
eigenvalue is -(sigma - 1) beta, and that the elementary sigma = 2 form matches the hypergeometric one.
Run from code/:  PYTHONPATH=. python3 scripts/abel_canonical.py
"""
import sys
import sympy as sp
import numpy as np
from scipy.special import hyp2f1
from scipy.integrate import quad

z, r, beta, psi, sigma = sp.symbols('z r beta psi sigma', positive=True)
a, x = sp.symbols('a x', real=True)
Y = sp.Function('y')

print('=== Route 1: x = z, y = z + g - r (g as a function of z) ===')
for name, Lam in (('CARA', lambda g: psi), ('HARA', lambda g: sigma * (g - a))):
    y = Y(z)
    g = y - z + r
    dgdz = Lam(g) * (z - beta) / (z * (g - r + z))
    # y' = 1 + g'  ->  y y' = y + y g'
    rhs = sp.expand(sp.simplify(y * dgdz))
    print(f'{name}: y y\' = y + {sp.factor(rhs)}')
    if name == 'CARA':
        print('   canonical directly: y y\' - y = f(z),  f(z) = psi (1 - beta/z) = psi - psi beta / z')
        lam = sp.sqrt(psi * beta)
        t = sp.Symbol('t', positive=True)
        print('   scaling z = lam t, y = lam eta, lam = sqrt(psi beta): f ->',
              sp.simplify((psi - psi * beta / (lam * t)) / lam), '  (one parameter, kappa = sqrt(psi/beta))')
    else:
        F1 = sp.factor(sp.expand(rhs).coeff(y, 1) + 1)
        F0 = sp.factor(sp.expand(rhs).coeff(y, 0))
        xi = sp.integrate(sp.expand(F1), z)
        print(f'   y y\' = F1 y + F0 with F1 = {F1}, F0 = {F0};  xi = int F1 dz = {xi}')
        print('   z(xi) requires Lambert W, so f(xi) = F0/F1 is not elementary: no table entry can match.')

print('\n=== Route 2: z as a function of g, u = z - beta, u u_g = (u+beta)(u+beta+g-r)/Lambda(g) ===')
gs = sp.Symbol('g', real=True)
h = sp.Symbol('h', positive=True)                     # h = g - a for HARA
for name, Lam, var in (('CARA', psi, gs), ('HARA', sigma * h, h)):
    gg = var if name == 'CARA' else h + a
    f2 = 1 / Lam
    E = sp.exp(sp.integrate(f2, var))                 # u = E v removes the u^2 term
    F1 = sp.simplify((2 * beta + gg - r) / Lam / E)
    F0 = sp.simplify(beta * (beta + gg - r) / Lam / E**2)
    xi = sp.simplify(sp.integrate(sp.expand(F1), var))
    print(f'{name}: v v\' = F1 v + F0,  F1 = {F1},  F0 = {F0}\n   xi = int F1 = {xi}')

print('\nHARA special case d = 2 beta + a - r = 0 and sigma = 2 (i.e. a = r - 2 beta):')
s2 = 2
E = h**sp.Rational(1, s2)
F1 = (h) / (s2 * h) / E                               # (2 beta + g - r) = h when a = r - 2 beta
F0 = beta * (h - beta) / (s2 * h) / E**2
xi_h = sp.integrate(F1, h)
print('   xi(h) =', xi_h, ' -> h = xi^2')
X = sp.Symbol('X', positive=True)
fX = sp.simplify((F0 / F1).subs(h, X**2))
print('   canonical f(xi) =', sp.expand(fX), '= A/xi - A^2/xi^3 with A = beta: Table 2 of the EqWorld/Polyanin-Zaitsev list,',
      'row p=-1, q=-3, s=0, alpha=1, beta=-1, eq. 1.3.1.7')
print('HARA, sigma = 1 and a = r - 2 beta: f(xi) =',
      sp.expand(sp.simplify((beta * (h - beta) / h / h) / (h / h / h)).subs(h, sp.exp(X))),
      '-> Table 4, eq. 1.3.1.73 (particular solution only; it is z = 0)')

print('\n=== Integrable family a = r - sigma beta: w = (g - a)/z makes the ODE linear in z(w) ===')
w, c = sp.symbols('w c', positive=True)
Z = sp.Function('Z')(w)
hh = w * Z
zdot = Z * (Z + hh + (r - sigma * beta) - r)
hdot = sigma * hh * (Z - beta)
wdot = sp.simplify(w * (hdot / hh - zdot / Z))
print('   wdot =', sp.factor(wdot), ';  dz/dw =', sp.factor(sp.simplify(zdot / wdot)), '(linear in z)')
# Closed form: v = (sigma-1)/w - 1, z = beta (1+v) 2F1(1, m; m+1; -v), g = a + (sigma-1) beta 2F1(1, m; m+1; -v),
# m = sigma/(sigma-1).  Check that it solves the linear ODE.
v = sp.Symbol('v', positive=True)
m = sigma / (sigma - 1)
Fh = sp.hyper([1, m], [m + 1], -v)
zv = beta * (1 + v) * Fh
wv = (sigma - 1) / (1 + v)
res = sp.diff(zv, v) / sp.diff(wv, v) - (zv * (1 + wv) - sigma * beta) / (wv * (sigma - 1 - wv))
for sv, vv in ((2, 0.4), (3, 1.7), (sp.Rational(5, 2), 0.3), (4, 3.0)):
    val = sp.N(res.subs({sigma: sv, beta: sp.Rational(3, 100), v: vv}), 20)
    print(f'   residual of closed form in dz/dw ODE, sigma={sv}, v={vv}: {sp.N(val, 3)}')

print('\n=== Numerical comparison with cdot/pe.py saddle path ===')
from cdot.utility import HARA
from cdot import pe
R, B = 0.05, 0.03
for S in (2.0, 2.5, 3.0):
    A_ = R - S * B
    ut = HARA(S, A_)
    Zs, Gs = pe.saddle_path(ut, R, B, zlim=(1e-3, R - A_ - 1e-4), glim=(A_ + 1e-6, 0.6))
    mm = S / (S - 1)
    V = np.concatenate([-1 + np.logspace(-8, 0, 400)[:-1], np.logspace(-6, 4, 600)])
    Fv = hyp2f1(1.0, mm, mm + 1.0, -V)
    zc, gc = B * (1 + V) * Fv, A_ + (S - 1) * B * Fv
    o = np.argsort(zc)
    from scipy.optimize import brentq
    zof = lambda q: B * (1 + q) * hyp2f1(1, mm, mm + 1, -q)
    msk = (Zs > zc.min()) & (Zs < zc.max())
    gint = np.full_like(Zs, np.nan)
    for i in np.flatnonzero(msk):                          # exact inversion z -> v at each saddle-path point
        q = brentq(lambda q: zof(q) - Zs[i], -1 + 1e-12, 1e8, xtol=1e-15, rtol=1e-15)
        gint[i] = A_ + (S - 1) * B * hyp2f1(1, mm, mm + 1, -q)
    eps = -(S - 1) * B
    print(f'HARA sigma={S}, a=r-sigma*beta={A_:+.3f}: max |G_pe - G_closed| = {np.max(np.abs(Gs[msk] - gint[msk])):.2e}'
          f' over z in [{Zs[msk].min():.4f}, {Zs[msk].max():.4f}];  eps = -(sigma-1) beta = {eps:.4f},'
          f' pe.stable_eigen = {pe.stable_eigen(ut, R, B)[0]:.4f}')
    # initial growth for c0/k0 = 5%: closed form (solve z(v) = 0.05) vs bisection
    from scipy.optimize import brentq
    vz = brentq(lambda q: B * (1 + q) * hyp2f1(1, mm, mm + 1, -q) - 0.05, 1e-12, 1e6)
    print(f'    g0 at c0/k0 = 5%: closed form {A_ + (S - 1) * B * hyp2f1(1, mm, mm + 1, -vz):.10f}, '
          f'bisection {pe.g0_on_saddle(ut, R, B, 0.05):.10f}')

print('\nsigma = 2 elementary form: z(w) = 2 beta (1 - w + w ln w)/(1 - w)^2, g = r - 2 beta + w z(w), w in (0, inf)')
W_ = np.array([0.05, 0.3, 0.9, 1.5, 4.0, 30.0])
zel = 2 * B * (1 - W_ + W_ * np.log(W_)) / (1 - W_)**2
vv_ = 1 / W_ - 1
print('   max diff elementary vs 2F1 form:', np.max(np.abs(zel - B * (1 + vv_) * hyp2f1(1, 2, 3, -vv_))))
