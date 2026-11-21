"""Linear technology: scaling reduction of the policy ODE and the closed-form HARA saddle path.

This script writes no file of its own: it prints to standard output, and out/scaling.txt is that output
saved by redirection,
    PYTHONPATH=. python3 scripts/scaling.py > out/scaling.txt
Run from code/. It prints the symbolic checks and every number quoted in article/tex/scaling_section.tex, which is
input into article/tex/cdot.tex at the end of Section 4 and carries the scaling paragraph and the Remark on the
exact benchmark. (That insert was drafted under the name draft_scaling.tex, which survives in _archive/.)

(1) Scaling. With x = z/beta, Y = (z + g - r)/beta, tau = beta t, system (pe) becomes
        dx/dtau = x Y,   dY/dtau = x Y + (Lam/beta)(x - 1),   so   Y Y' - Y = (Lam/beta)(1 - 1/x),
    and g = r + beta (Y - x).  CARA: one parameter Lam/beta.  HARA: Lam/beta = sigma (Y - x + (r - a)/beta),
    two parameters sigma and (r - a)/beta.
(2) HARA with a = r - sigma beta, sigma > 1: w = (g - a)/z gives a linear equation for z(w); saddle path
        z = beta (1 + v) F(v),  g = a + (sigma - 1) beta F(v),  v = (sigma - 1)/w - 1 > -1,
        F(v) = m int_0^1 t^(m-1)/(1 + v t) dt,  m = sigma/(sigma - 1).
(3) A straight stable manifold requires Lam(g) = sigma (A - g): marginal utility vanishes at A.
"""
import sys
import sympy as sp
import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp
from cdot.utility import CARA, HARA
from cdot import pe

mp.mp.dps = 30


# ------------------------------------------------- closed form: numerical helpers, used by main() below
# The test suite checks the same closed form independently, with scipy quadrature rather than mpmath,
# in tests/test_cdot.py: test_hara_closed_form.
def F_closed(v, sigma):
    """F(v) = m int_0^1 t^(m-1)/(1 + v t) dt, m = sigma/(sigma - 1); real and finite for every v > -1."""
    m = mp.mpf(sigma) / (sigma - 1)
    return m * mp.quad(lambda t: t ** (m - 1) / (1 + v * t), [0, 1])


def F_hyp(v, sigma):
    """The same F evaluated by mpmath's analytic continuation (2F1(1, m; m+1; -v)); used for root finding."""
    m = mp.mpf(sigma) / (sigma - 1)
    return mp.hyp2f1(1, m, m + 1, -v)


def closed_point(v, sigma, r, beta):
    """(z, g) on the saddle path at parameter v > -1 (HARA, a = r - sigma beta)."""
    a = r - sigma * beta
    F = F_closed(mp.mpf(v), sigma)
    return float(beta * (1 + v) * F), float(a + (sigma - 1) * beta * F)


def closed_g_of_z(z0, sigma, r, beta):
    """g on the closed-form saddle path at z = z0, by solving z(v) = z0 with v = e^q - 1."""
    f = lambda q: beta * mp.e ** q * F_hyp(mp.expm1(q), sigma) - z0      # z is increasing in q = ln(1 + v)
    lo, hi = mp.mpf(-80), mp.mpf(80)
    for _ in range(200):                                                     # bisection: z(q) - z0 increasing
        mid = (lo + hi) / 2
        if f(mid) > 0: hi = mid
        else: lo = mid
    q = (lo + hi) / 2
    return float(r - sigma * beta + (sigma - 1) * beta * F_hyp(mp.expm1(q), sigma))


def z_closed_sigma2(w, beta):
    """sigma = 2: z = 2 beta (1 - w + w ln w)/(1 - w)^2, w = (g - a)/z in (0, inf)."""
    return 2 * beta * (1 - w + w * np.log(w)) / (1 - w) ** 2


def halflife_scaled(kappa):
    """beta x half-life = ln 2/(|eps|/beta), |eps|/beta = (sqrt(1 + 4 kappa) - 1)/2, kappa = Lam*/beta."""
    return 2 * np.log(2) / (np.sqrt(1 + 4 * np.asarray(kappa)) - 1)


def main():
    """Run the three blocks of checks in turn and print them, in the order of the module docstring."""
    print('=== (1) Scaling reduction: symbolic ===')
    z, g, r, beta, Lam, sig, t = sp.symbols('z g r beta Lambda sigma t', positive=True)
    a = sp.Symbol('a', real=True)
    zdot = z * (g - r + z)
    gdot = Lam * (z - beta)
    xs, Ys = z / beta, (z + g - r) / beta
    dx_dtau = sp.simplify(zdot / beta / beta)            # d(z/beta)/d(beta t)
    dY_dtau = sp.simplify((zdot + gdot) / beta / beta)
    x, Yv, k = sp.symbols('x Y kappa', positive=True)
    sub = {z: beta * x, g: r + beta * (Yv - x), Lam: k * beta}
    print('dx/dtau - x Y              =', sp.simplify(dx_dtau.subs(sub) - x * Yv))
    print('dY/dtau - [xY + k(x-1)]    =', sp.simplify(dY_dtau.subs(sub) - (x * Yv + k * (x - 1))))
    dYdx = sp.simplify((dY_dtau / dx_dtau).subs(sub))
    print("Y Y' - Y - k(1 - 1/x)      =", sp.simplify(Yv * dYdx - Yv - k * (1 - 1 / x)))
    # policy ODE dg/dz in scaled form: g = r + beta (Y - x) => dg/dz = Y' - 1
    dgdz = Lam * (z - beta) / (z * (g - r + z))
    print("dg/dz - (Y' - 1)           =", sp.simplify(dgdz.subs(sub) - (dYdx - 1)))
    hara = sp.simplify((sig * (g - a) / beta).subs({g: r + beta * (Yv - x)}))
    print('HARA: Lam/beta             =', sp.factor(hara), '  [= sigma (Y - x + (r - a)/beta)]')
    eps = (beta - sp.sqrt(beta ** 2 + 4 * beta * Lam)) / 2
    print('eps/beta with Lam = k beta =', sp.simplify((eps / beta).subs(Lam, k * beta)))

    print('\n=== (1) Scaling reduction: numerical, pe.py ===')
    # CARA: equal Lam/beta
    for kappa in (0.5, 2.0):
        print(f'CARA, Lam/beta = {kappa}:  z0/beta = 1.5 and 0.5')
        for (rr, bb) in ((0.05, 0.03), (0.08, 0.02), (0.03, 0.01), (0.12, 0.05)):
            ut = CARA(kappa * bb)
            out = []
            for x0 in (1.5, 0.5):
                g0 = pe.g0_on_saddle(ut, rr, bb, x0 * bb)
                out.append((g0 - rr) / bb)
            eps, _ = pe.stable_eigen(ut, rr, bb)
            print(f'   r={rr:.2f} beta={bb:.2f} Lam={kappa*bb:.3f}: (g0-r)/beta = {out[0]:.9f}, {out[1]:.9f};'
                  f'  beta*halflife = {bb*np.log(2)/-eps:.9f}')
    # paths in scaled time
    print('CARA, Lam/beta = 0.5, z0/beta = 1.5: x(tau) at tau = 0.5, 1, 2, 4')
    for (rr, bb) in ((0.05, 0.03), (0.08, 0.02), (0.12, 0.05)):
        ut = CARA(0.5 * bb)
        g0 = pe.g0_on_saddle(ut, rr, bb, 1.5 * bb)
        taus = np.array([0.5, 1, 2, 4])
        sol = solve_ivp(lambda tt, y: pe.rhs(tt, y, ut, rr, bb), [0, 4 / bb], [1.5 * bb, g0], t_eval=taus / bb,
                        rtol=1e-12, atol=1e-15)
        print(f'   r={rr:.2f} beta={bb:.2f}: x =', ' '.join(f'{v:.7f}' for v in sol.y[0] / bb),
              ' (g-g*)/beta =', ' '.join(f'{v:.7f}' for v in (sol.y[1] - (rr - bb)) / bb))
    # HARA: equal sigma and (r - a)/beta
    for sigma, ra in ((0.5, 7 / 3), (2.0, 3.0)):
        print(f'HARA, sigma = {sigma}, (r-a)/beta = {ra:.4f}:  z0/beta = 1.5 and 0.5')
        for (rr, bb) in ((0.05, 0.03), (0.02, 0.01), (0.10, 0.05)):
            a_ = rr - ra * bb
            ut = HARA(sigma, a_)
            out = [(pe.g0_on_saddle(ut, rr, bb, x0 * bb) - rr) / bb for x0 in (1.5, 0.5)]
            eps, _ = pe.stable_eigen(ut, rr, bb)
            print(f'   r={rr:.2f} beta={bb:.2f} a={a_:+.5f}: (g0-r)/beta = {out[0]:.9f}, {out[1]:.9f};'
                  f'  beta*halflife = {bb*np.log(2)/-eps:.9f}')
    print('beta x half-life against Lam*/beta (formula): ',
          ', '.join(f'{kk}: {halflife_scaled(kk):.3f}' for kk in (0.1, 0.5, 2 / 3, 1, 10, 100)))
    print('Calibration beta = 3%: Lam = 0.02 -> half-life', f'{halflife_scaled(0.02/0.03)/0.03:.2f}',
          'years; Lam = 1 ->', f'{halflife_scaled(1/0.03)/0.03:.2f}', 'years')

    print('\n=== (2) Closed form, HARA with a = r - sigma beta: symbolic ===')
    h, w, v, m, Fv, dF = sp.symbols('h w v m F dF', real=True)
    zz = sp.Symbol('z', positive=True)
    a2 = r - sig * beta
    # w = h/z with h = g - a
    hdot = sig * h * (zz - beta)
    zdot2 = zz * (zz + h + a2 - r)
    wdot = sp.simplify((hdot * zz - h * zdot2) / zz ** 2)
    print('wdot - w z (sigma-1-w)     =', sp.simplify(wdot.subs(h, w * zz) - w * zz * (sig - 1 - w)))
    dzdw = sp.simplify((zdot2 / wdot).subs(h, w * zz))
    print('dz/dw                      =', sp.factor(dzdw), '  (linear in z)')
    lin = sp.simplify(sp.diff(dzdw, zz, 2))
    print('d2(dz/dw)/dz2              =', lin)
    # parametrization: v = (sigma-1)/w - 1, z = beta (1+v) F, F' = m(1/(1+v) - F)/v, m = sigma/(sigma-1)
    mm = sig / (sig - 1)
    Fp = mm * (1 / (1 + v) - Fv) / v
    zv = beta * (1 + v) * Fv
    dzdv = beta * Fv + beta * (1 + v) * Fp
    wv = (sig - 1) / (1 + v)
    dwdv = sp.diff(wv, v)
    res = sp.simplify(dzdv / dwdv - dzdw.subs({zz: zv, w: wv}))
    print('residual of dz/dw on z = beta(1+v)F(v)  =', res)
    print('h = w z = (sigma-1) beta F ? ', sp.simplify(wv * zv - (sig - 1) * beta * Fv) == 0)
    vdot = sp.simplify(-(sig - 1) * wdot / w ** 2)
    print('vdot + (sigma-1) z v       =', sp.simplify(vdot.subs(h, w * zz).subs(w, wv) + (sig - 1) * zz * v))
    tt = sp.Symbol('t', positive=True)
    Fint = mm * sp.Integral(tt ** (mm - 1) / (1 + v * tt), (tt, 0, 1))
    # check v F' + m F = m/(1+v) for the integral form: integrand identity
    integrand_check = sp.simplify(v * sp.diff(tt ** (mm - 1) / (1 + v * tt), v) + mm * tt ** (mm - 1) / (1 + v * tt)
                                  - sp.diff(tt ** mm / (1 + v * tt), tt))
    print('v d/dv + m applied to the integrand equals d/dt[t^m/(1+vt)] :', integrand_check == 0,
          ' => v F\' + m F = m [t^m/(1+vt)]_0^1 = m/(1+v)')
    Ls = sig * (r - beta - a2)
    sp_ = sp.Symbol('s', positive=True)
    disc = sp.factor(sp.expand((beta ** 2 + 4 * beta * Ls).subs(sig, sp_ + 1)))
    eps2 = sp.simplify((beta - sp.sqrt(disc)) / 2).subs(sp_, sig - 1)
    print('Lam* = sigma(sigma-1)beta  :', sp.simplify(Ls - sig * (sig - 1) * beta) == 0,
          ';  eps (sigma = 1 + s) =', eps2, ';  slope Lam*/eps =', sp.simplify(Ls / (-(sig - 1) * beta)))
    # sigma = 2 elementary
    ww = sp.Symbol('w', positive=True)
    z2 = 2 * beta * (1 - ww + ww * sp.log(ww)) / (1 - ww) ** 2
    print("sigma = 2: residual of dz/dw for z = 2beta(1-w+w ln w)/(1-w)^2 =",
          sp.simplify(sp.diff(z2, ww) - dzdw.subs({sig: 2, w: ww, zz: z2})))
    F2 = 2 * (v - sp.log(1 + v)) / v ** 2
    print('sigma = 2: F(v) = 2(v - ln(1+v))/v^2 matches the integral:',
          sp.simplify(sp.integrate(2 * tt / (1 + v * tt), (tt, 0, 1)).subs(v, sp.Rational(3, 7)) - F2.subs(v, sp.Rational(3, 7))) == 0)

    print('\n=== (2) Closed form against pe.py (mpmath) ===')
    for (rr, bb) in ((0.05, 0.03), (0.04, 0.01)):
        for sigma in (2.0, 2.5, 3.0, 6.0):
            ut = HARA(sigma, rr - sigma * bb)
            Z, G = pe.saddle_path(ut, rr, bb)
            idx = np.unique(np.linspace(5, len(Z) - 5, 40).astype(int))
            err = max(abs(closed_g_of_z(Z[i], sigma, rr, bb) - G[i]) for i in idx)
            eps, slope = pe.stable_eigen(ut, rr, bb)
            z0 = 0.05 if 0.05 < sigma * bb else 1.5 * bb      # feasibility: z0 < r - a = sigma beta
            g0b = pe.g0_on_saddle(ut, rr, bb, z0)
            g0c = closed_g_of_z(z0, sigma, rr, bb)
            print(f'   r={rr:.2f} beta={bb:.2f} sigma={sigma}: a={rr-sigma*bb:+.3f}, z in [{Z[0]:.4f},{Z[-1]:.4f}],'
                  f' max|dg|={err:.1e}; eps={eps:.6f} vs -(sigma-1)beta={-(sigma-1)*bb:.6f}; slope={slope:.6f};'
                  f' g0(z0={100*z0:.1f}%): closed {g0c:.10f}, bisection {g0b:.10f}')
    print('F on -1 < v < 0 (sigma = 2.5), integral vs 2F1 continuation:')
    for vv in (-0.999, -0.9, -0.5, 0.5, 5.0):
        m_ = 2.5 / 1.5
        print(f'   v={vv}: {mp.nstr(F_closed(mp.mpf(vv), 2.5), 15)}  {mp.nstr(mp.hyp2f1(1, m_, m_ + 1, -vv), 15)}')
    print('sigma = 2 formula vs general integral at w = 0.3, 1.7 (beta = 3%):',
          [f'{z_closed_sigma2(ww_, 0.03):.12f} / {closed_point(1/ww_ - 1, 2.0, 0.05, 0.03)[0]:.12f}' for ww_ in (0.3, 1.7)])

    print('\n=== (3) Straight stable manifold ===')
    A, b = sp.symbols('A b', real=True)
    gl = A + b * zz
    Abar = r - (1 + b) * beta                         # line through the steady state
    LamOnLine = sp.solve(sp.Eq(b, sp.Symbol('L') * (zz - beta) / (zz * (gl.subs(A, Abar) - r + zz))), sp.Symbol('L'))[0]
    print('Lam on the line g = A + b z =', sp.factor(LamOnLine), ' = (1+b)(g - A):',
          sp.simplify(LamOnLine - (1 + b) * (gl - A).subs(A, Abar)) == 0)
    print('zdot on the line =', sp.factor(zdot.subs(g, gl.subs(A, Abar))), ' -> stable iff 1 + b < 0, then Lam = sigma (A - g),'
          ' sigma = -(1+b): u\'(g) ~ (A - g)^(1/sigma) vanishes at A')
    for s_ in (0.5, 1.0, 2.0):           # numerical: bliss-point HARA gives an exact line
        class Bliss:
            g_min = -np.inf
            def __init__(self, s, A): self.s, self.A = s, A
            def Lam(self, g): return self.s * (self.A - np.asarray(g))
        rr, bb = 0.05, 0.03
        A_ = rr + s_ * bb
        Z, G = pe.saddle_path(Bliss(s_, A_), rr, bb, zlim=(0.005, 0.07), glim=(-0.3, A_ - 1e-4))
        print(f'   bliss sigma={s_}: max |G - (A - (1+sigma) z)| = {np.max(np.abs(G - (A_ - (1 + s_) * Z))):.1e}')


if __name__ == '__main__':
    main()
