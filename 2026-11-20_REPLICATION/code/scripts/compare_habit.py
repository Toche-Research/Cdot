"""Growth utility against an internal-habit model and a ratchet: the response to a loss of capital.

Linear technology with the paper's values r = 5% and beta = 3% (the R, BETA of scripts/figures.py and
scripts/levy.py). The consumer is on the balanced path (c = beta k, growth r - beta) and loses a fraction of
capital at date 0. Four consumers, all with the long run of log utility (cdot/habit.py):
    log     log utility of levels, consumption free to jump (the Ramsey benchmark of the paper);
    G       growth utility, CARA utility with tolerance Lambda (the paper);
    H       internal habit, utility ln c - gamma ln h, dh/dt = rho (c - h);
    R       ratchet: log utility of levels, consumption may not fall faster than at the rate delta.

Rule for the parameters of H and R. For each Lambda and each gamma, rho is set so that H has the stable
eigenvalue of G, hence the same asymptotic half-life (rho solves y + (1 - gamma) y^2/beta = Lambda with
y = rho + r - beta). R reaches c/k = beta in finite time and has no eigenvalue; delta is set so that, after a
loss of 25%, the gap c/k - beta is halved at the same date as in G.

A further block solves the habit model with utility (c h^{-gamma})^{1-sigma}/(1-sigma) at the three pairs
(gamma, sigma) = (0.25, 11/3), (0.5, 5), (0.75, 9) with rho = 0.2 used by Carroll, Overland and Weil (2000, p. 350
and footnote 9), again with r = 5% and beta = 3%. Their own values of the technology and discount parameters
are not in the text read for this script, so their Figure 3 is not reproduced; long-run growth is here
(r - beta)/3, not r - beta, and no welfare cost is computed for these rows.

Reported for each consumer: the response of consumption on impact, the half-life, the saving rate
1 - c/(r k) on impact and whether it ever exceeds its balanced-path value, and two measures of the loss of value.
(1) The normalised value loss chi, defined by
        -ln(1 - chi) = [V(before) - V(after)] / (k V_k),
with k V_k each model's own marginal value of log wealth on the balanced path, the inherited state held fixed. For
log utility chi equals the fraction of capital lost at every size of loss. chi above the fraction lost means that
the value is concave in ln k at a fixed inherited state, and nothing more: chi is NOT a permanent proportional
fall in consumption.
(2) The consumption equivalent CE: the proportional cut of the whole consumption path of the balanced path, the
inherited state held fixed, that lowers the value by as much as the loss of capital. It is defined for log utility
(CE = the fraction lost) and for the habit model (cdot.habit.habit_lucas_equivalent, logarithmic case), where it is
at most the fraction lost because the cut path is feasible after the loss. It is not defined for growth utility
or for the ratchet, where a cut of the path at date 0 is a downward jump of consumption (n/d).

Writes  out/compare_habit.txt                 every number, the sensitivity blocks and the numerical checks
        out/tables/tbl_compare_habit.tex      body of the table
        out/figures/fig_compare_habit.pdf     the figure
Run from code/:  PYTHONPATH=. python3 scripts/compare_habit.py
"""
import sys
from pathlib import Path
import numpy as np
from cdot.style import setup, BLUE, ORANGE, DARKORANGE, AQUA, BENCH, TICK, MODEL_LW, BENCH_LW  # before pyplot
import matplotlib.pyplot as plt
from cdot.utility import CARA, HARA
from cdot import habit as H

R, BETA = 0.05, 0.03
GS = R - BETA
LAMBDAS = (0.2, 1.0, 17.0)          # tolerances of Table 1 with half-lives of about eleven, four and one years
GAMMAS = (1.0, 0.75, 0.5, 0.25)
LOSSES = (0.10, 0.25, 0.50)
MAIN_LOSS = 0.25
T, N = 400.0, 40001
OUT = Path(__file__).resolve().parents[1] / 'out'
(OUT / 'tables').mkdir(parents=True, exist_ok=True)
(OUT / 'figures').mkdir(parents=True, exist_ok=True)

lines = []


def say(s=''):
    lines.append(s)
    print(s, flush=True)


def summary(P):
    s = H.saving_rate(P['c_over_k'], R)
    return dict(impact=100 * (np.exp(P['impact']) - 1), half=H.half_time(P['t'], P['c_over_k'], BETA),
                s0=100 * s[0], smax=100 * s.max(), over=100 * (s.max() - (1 - BETA / R)), chi=100 * P['chi'])


def fmt_chi(x):
    return '   n/f' if not np.isfinite(x) else f'{x:6.2f}'


say('Comparison of growth utility (G), internal habit (H) and ratchet (R); linear technology, r = 5%, beta = 3%.')
say('Balanced path: c/k = 3%, growth 2%, saving rate 1 - c/(rk) = 40%. Loss of a fraction of capital at date 0.')
say('impact: change of consumption at date 0, per cent. half: years until c/k - beta is half its value just after')
say('the loss. s0: saving rate just after the loss, per cent. over: largest excess of the saving rate over 40%,')
say('points (zero means that the saving rate never exceeds its balanced-path value). chi: normalised value loss, per cent,')
say('-ln(1 - chi) = [V(before) - V(after)]/(k V_k), k V_k the model\'s own marginal value of log wealth; for log utility chi')
say('is the fraction lost. chi is not a consumption equivalent. CE: consumption equivalent, per cent: the proportional cut of')
say('the balanced consumption path, inherited state fixed, with the same loss of value; n/d: not defined (the cut would be a')
say('downward jump of consumption). n/f: no feasible plan.')
say()

rows = {}          # (Lambda, label) -> dict for the table
store = {}         # responses kept for the figure
for L in LAMBDAS:
    ut = CARA(L)
    eps = H.eigen(L, BETA)
    say(f'Lambda = {L:g}: stable eigenvalue {eps:.5f}, asymptotic half-life {np.log(2)/abs(eps):.2f} years')
    say(f'  {"model":34s} {"loss":>5s} {"impact":>8s} {"half":>7s} {"s0":>7s} {"over":>9s} {"chi":>7s} {"chi-loss":>9s} {"CE":>7s}')
    # log benchmark
    for loss in LOSSES:
        S = summary(H.log_response(R, BETA, loss, T, N))
        say(f'  {"log utility, consumption jumps":34s} {100*loss:5.0f} {S["impact"]:8.2f} {0.0:7.2f} {S["s0"]:7.2f} {S["over"]:9.2e} {S["chi"]:7.2f} {S["chi"]-100*loss:9.2f} {100*loss:7.2f}')
    # growth utility
    manG = H.Manifold(ut, R, BETA, BETA / (1 - 0.56))
    chis = []
    for loss in LOSSES:
        P = H.growth_response(ut, R, BETA, loss, T, N, man=manG)
        S = summary(P); chis.append(S['chi'])
        if loss == MAIN_LOSS:
            main = S; store[(L, 'G')] = P; half_G = S['half']
        say(f'  {"G, CARA":34s} {100*loss:5.0f} {S["impact"]:8.2f} {S["half"]:7.2f} {S["s0"]:7.2f} {S["over"]:9.2e} {S["chi"]:7.2f} {S["chi"]-100*loss:9.2f} {"n/d":>7s}')
    rows[(L, 'G')] = dict(label=rf'Growth utility, $\Lambda={L:g}$', hl=np.log(2) / abs(eps), **main, chis=chis, bound=None)
    store[(L, 'manG')] = manG
    # habit
    for gam in GAMMAS:
        rho = H.rho_matching(L, gam, R, BETA)
        lab = f'H, gamma = {gam:g}, rho = {rho:.4f}'
        if not np.isfinite(rho):
            say(f'  {lab:34s} no positive rho matches this half-life'); continue
        hk = H.habit_balanced(rho, R, BETA)[1]
        zt_max = hk * (rho + R) / (rho * (1 - 0.56) + hk)                     # h/Ktilde after a 56% loss
        man = H.Manifold(H.LogHabit(gam, rho, BETA), R, BETA, zt_max)
        chis = []
        for loss in LOSSES:
            P = H.habit_response(gam, rho, R, BETA, loss, T, N, man=man)
            S = summary(P); chis.append(S['chi'])
            ce = 100 * H.habit_lucas_equivalent(gam, rho, R, BETA, P['dV'])
            if loss == MAIN_LOSS:
                main = S; store[(L, 'H', gam)] = P; ce_main = ce
            say(f'  {lab:34s} {100*loss:5.0f} {S["impact"]:8.2f} {S["half"]:7.2f} {S["s0"]:7.2f} {S["over"]:9.2e} {S["chi"]:7.2f} {S["chi"]-100*loss:9.2f} {ce:7.2f}')
        rows[(L, 'H', gam)] = dict(label=rf'Habit, $\gamma={gam:g}$, $\rho={rho:.3f}$', hl=np.log(2) / abs(eps), **main, chis=chis, bound=None, ce=ce_main)
        store[(L, 'manH', gam)] = (man, rho)
    # ratchet
    delta = H.ratchet_delta_matching(half_G, MAIN_LOSS, R, BETA)
    lab = f'R, delta = {delta:.4f}'
    chis = []
    for loss in LOSSES:
        if BETA / (1 - loss) >= R + delta:
            chis.append(np.nan)
            say(f'  {lab:34s} {100*loss:5.0f}   no feasible plan: c/k after the loss, {100*BETA/(1-loss):.2f}%, is not below r + delta = {100*(R+delta):.2f}%')
            continue
        P = H.ratchet_response(delta, R, BETA, loss, T, N)
        S = summary(P); chis.append(S['chi'])
        if loss == MAIN_LOSS:
            main = S; store[(L, 'R')] = P; Ts = P['Ts']
        say(f'  {lab:34s} {100*loss:5.0f} {S["impact"]:8.2f} {S["half"]:7.2f} {S["s0"]:7.2f} {S["over"]:9.2e} {S["chi"]:7.2f} {S["chi"]-100*loss:9.2f} {"n/d":>7s}')
    bound = 100 * (1 - BETA / (R + delta))
    say(f'  ratchet: the constraint binds for {Ts:.2f} years after a 25% loss; largest feasible loss 1 - beta/(r + delta) = {bound:.1f}%')
    say(f'  ratchet: as the loss approaches that bound, chi tends to 1 - exp(-(r - beta + delta)/beta) = {100*(1-np.exp(-(GS+delta)/BETA)):.1f}%')
    rows[(L, 'R')] = dict(label=rf'Ratchet, $\nu={100*delta:.2f}\%$', hl=Ts, **main, chis=chis, bound=bound)
    store[(L, 'delta')] = delta
    say()

# ------------------------------------------------------------------------- habit with sigma above one
COW = ((0.25, 11 / 3), (0.5, 5.0), (0.75, 9.0))
RHO_COW = 0.2
say('Habit model with sigma above one: (gamma, sigma) and rho = 0.2 of Carroll, Overland and Weil (2000), r = 5%, beta = 3%.')
say('  Long-run growth (r - beta)/(gamma(1 - sigma) + sigma) = 0.67%, balanced saving rate 13.33%. Boundary-value solution')
say('  of the necessary conditions. half-life: ln 2/|stable eigenvalue|; half: years until the saving rate has closed half')
say('  of its gap. No welfare cost is computed: the long run differs from that of log utility.')
say(f'  {"gamma":>6s} {"sigma":>6s} {"loss":>5s} {"half-life":>10s} {"impact":>8s} {"half":>7s} {"s0":>7s} {"over":>9s} {"n doubled":>10s}')
cow_rows = []
for gam, sig in COW:
    for loss in LOSSES:
        B = H.habit_bvp(gam, RHO_COW, R, BETA, loss, n=8001, sigma=sig)
        B2 = H.habit_bvp(gam, RHO_COW, R, BETA, loss, n=16001, sigma=sig)
        sv = 100 * H.saving_rate(B['c_over_k'], R); ss = 100 * (1 - B['zs'] / R)
        ht = H.half_time(B['t'], B['c_over_k'], B['zs'])
        imp = 100 * (np.exp(B['impact']) - 1)
        say(f'  {gam:6.2f} {sig:6.2f} {100*loss:5.0f} {np.log(2)/abs(B["eps"]):10.2f} {imp:8.2f} {ht:7.2f} {sv[0]:7.2f} {sv.max()-ss:9.2e} {abs(B["impact"]-B2["impact"]):10.1e}')
        if loss == MAIN_LOSS:
            cow_rows.append(dict(label=rf'Habit, $\gamma={gam:g}$, $\eta={sig:.3g}$, $\rho=0.2$', hl=np.log(2) / abs(B['eps']),
                                 half=ht, impact=imp, s0=sv[0], over=sv.max() - ss))
say()
say('The experiment of Carroll, Overland and Weil (2000, p. 350): destruction of 10% of capital, balanced growth of 2%,')
say('  that is r - beta = 6% at their three pairs, rho = 0.2. They report that saving returns halfway after 11.6, 6.8 and')
say('  5.2 years (gamma = 0.75, 0.5, 0.25). Their discount and depreciation rates are not stated with the figure, so beta is')
say('  varied here. half: years until c/k (hence the saving rate) has closed half of its gap. half-life: ln 2/|eigenvalue|.')
for b_ in (0.01, 0.03, 0.09):
    msg = f'  beta = {b_:.2f}, r = {b_+0.06:.2f}:'
    for gam, sig in ((0.75, 9.0), (0.5, 5.0), (0.25, 11 / 3)):
        B = H.habit_bvp(gam, RHO_COW, b_ + 0.06, b_, 0.10, n=8001, sigma=sig)
        msg += f' gamma = {gam:g}: half {H.half_time(B["t"], B["c_over_k"], B["zs"]):.2f}, half-life {np.log(2)/abs(B["eps"]):.2f};'
    say(msg)
say('  The published half-times are not reproduced: the computed ones are about one year shorter.')
say()

# ----------------------------------------------------------------------------------------- sensitivity
say('Sensitivity 1. Habit model with gamma and rho set freely (not matched), loss 25%.')
say(f'  {"gamma":>6s} {"rho":>6s} {"half-life":>10s} {"impact":>8s} {"first-order":>12s} {"s0":>7s} {"chi":>7s}')
for gam in (1.0, 0.75, 0.5, 0.25):
    for rho in (0.05, 0.2, 1.0, 5.0):
        P = H.habit_response(gam, rho, R, BETA, MAIN_LOSS, T, N)
        S = summary(P)
        lin = 100 * (np.exp(H.habit_impact_linear(gam, rho, R, BETA) * MAIN_LOSS) - 1)
        say(f'  {gam:6.2f} {rho:6.2f} {np.log(2)/abs(P["eps"]):10.2f} {S["impact"]:8.2f} {lin:12.2f} {S["s0"]:7.2f} {S["chi"]:7.2f}')
say('  first-order: exp[(Lam*/eps) beta/(rho + r) * loss] - 1, the closed form to first order in the loss.')
say()
say('Sensitivity 2. Ratchet with delta at half and twice the matched value (Lambda = 0.2), loss 25%.')
d0 = store[(0.2, 'delta')]
for d in (0.5 * d0, d0, 2 * d0):
    if BETA / (1 - MAIN_LOSS) >= R + d:
        say(f'  delta = {d:.4f}: no feasible plan'); continue
    P = H.ratchet_response(d, R, BETA, MAIN_LOSS, T, N); S = summary(P)
    say(f'  delta = {d:.4f}: binds {P["Ts"]:.2f} years, half {S["half"]:.2f}, s0 {S["s0"]:.2f}, chi {S["chi"]:.2f}, largest feasible loss {100*(1-BETA/(R+d)):.1f}%')
say()
say('Sensitivity 3. Normalised value loss minus the fraction lost, chi - loss in points, by size of loss (Lambda = 0.2 block).')
say(f'  {"loss":>5s} {"G":>7s} {"H g=1":>7s} {"H g=.5":>7s} {"R":>7s}')
for loss in (0.05, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50):
    g = 100 * H.growth_response(CARA(0.2), R, BETA, loss, T, N, man=store[(0.2, 'manG')])['chi']
    h1 = 100 * H.habit_response(1.0, store[(0.2, 'manH', 1.0)][1], R, BETA, loss, T, N, man=store[(0.2, 'manH', 1.0)][0])['chi']
    h5 = 100 * H.habit_response(0.5, store[(0.2, 'manH', 0.5)][1], R, BETA, loss, T, N, man=store[(0.2, 'manH', 0.5)][0])['chi']
    rr = 100 * H.ratchet_response(d0, R, BETA, loss, T, N)['chi'] if BETA / (1 - loss) < R + d0 else np.nan
    say(f'  {100*loss:5.0f} {g-100*loss:7.2f} {h1-100*loss:7.2f} {h5-100*loss:7.2f} {fmt_chi(rr-100*loss)}')
say()

# ---------------------------------------------------------------------------------------------- checks
say('NUMERICAL CHECKS')
say('Check 1. Value of the optimal plan by three methods, at the ratio reached after a 25% and a 50% loss.')
say('  A: backward integration from the steady state with V as a third variable (used). B: quadrature of')
say('  V\'(z) = -u\'(G(z))/z on the manifold. C: g0 by bisection without the manifold, forward integration, quadrature.')
worst = dict(AB=0.0, AC=0.0, g0=0.0)
for L in LAMBDAS:
    cases = [('G', CARA(L), None, store[(L, 'manG')])]
    for gam in (1.0, 0.5):
        man, rho = store[(L, 'manH', gam)]
        cases.append((f'H gamma={gam:g}', man.ut, rho, man))
    for name, ut, rho, man in cases:
        for loss in (0.25, 0.50):
            if rho is None:
                z1 = BETA / (1 - loss)
            else:
                hk = H.habit_balanced(rho, R, BETA)[1]
                z1 = hk * (rho + R) / (rho * (1 - loss) + hk)
            VA, VB = float(man.V(z1)), man.V_quadrature(z1)
            VC, g0 = H.value_forward(ut, R, BETA, z1)
            dAB, dAC, dg = abs(VA - VB), abs(VA - VC), abs(float(man.G(z1)) - g0)
            worst = dict(AB=max(worst['AB'], dAB), AC=max(worst['AC'], dAC), g0=max(worst['g0'], dg))
            say(f'  Lambda = {L:g}, {name:14s} loss {100*loss:.0f}%: V = {VA:.8f}, |A-B| = {dAB:.1e}, |A-C| = {dAC:.1e}, |G(z) - g0 by bisection| = {dg:.1e}')
say(f'  largest differences: |A-B| {worst["AB"]:.1e}, |A-C| {worst["AC"]:.1e}, g0 {worst["g0"]:.1e}')
say()
say('Check 2. Refinement of the manifold: start offset 1e-7 -> 1e-8 and largest step 0.25 -> 0.05; change in chi (points)')
say('  and in the impact response (points), loss 25%.')
for L in LAMBDAS:
    base = H.growth_response(CARA(L), R, BETA, MAIN_LOSS, T, N, man=store[(L, 'manG')])['chi']
    fine = H.growth_response(CARA(L), R, BETA, MAIN_LOSS, T, N,
                             man=H.Manifold(CARA(L), R, BETA, BETA / (1 - 0.56), h=1e-8, max_step=0.05))['chi']
    msg = f'  Lambda = {L:g}: G chi {100*abs(base-fine):.1e}'
    for gam in (1.0, 0.5):
        man, rho = store[(L, 'manH', gam)]
        P0 = H.habit_response(gam, rho, R, BETA, MAIN_LOSS, T, N, man=man)
        P1 = H.habit_response(gam, rho, R, BETA, MAIN_LOSS, T, N,
                              man=H.Manifold(man.ut, R, BETA, man.zmax, h=1e-8, max_step=0.05))
        msg += f'; H gamma={gam:g} chi {100*abs(P0["chi"]-P1["chi"]):.1e}, impact {100*abs(np.exp(P0["impact"])-np.exp(P1["impact"])):.1e}'
    say(msg)
say()
say('Check 3. Habit model solved a second time in the original variables (k, h, c) from the maximum principle,')
say('  as a boundary-value problem, without the change of variables. Differences from the solution above, loss 25% and 50%:')
say('  impact response of ln c; largest gap in c/k over the common horizon; value loss V(before) - V(after) computed')
say('  from the boundary-value path as int e^{-beta t}[ln c - gamma ln h] dt against the manifold value.')
w3 = dict(i=0.0, z=0.0, v=0.0)
for L in LAMBDAS:
    for gam in GAMMAS:
        rho = H.rho_matching(L, gam, R, BETA)
        if not np.isfinite(rho):
            continue
        for loss in (0.25, 0.50):
            P = H.habit_response(gam, rho, R, BETA, loss, T, N)
            B = H.habit_bvp(gam, rho, R, BETA, loss, n=8001)
            B2 = H.habit_bvp(gam, rho, R, BETA, loss, n=16001)
            di = abs(P['impact'] - B['impact'])
            dz = np.max(np.abs(np.interp(B['t'], P['t'], P['c_over_k']) - B['c_over_k'])[B['t'] <= T])
            # value along the BVP path: with h0 = 1, ln h_t = int rho (x - 1); utility ln x + (1 - gamma) ln h
            from scipy.integrate import cumulative_trapezoid
            t, x = B2['t'], B2['x']
            lnh = cumulative_trapezoid(rho * (x - 1), t, initial=0.0)
            xs = 1 + GS / rho
            fel = np.log(x) + (1 - gam) * lnh
            tail = np.exp(-BETA * t[-1]) * (np.log(xs) / BETA + (1 - gam) * (lnh[-1] / BETA + GS / BETA ** 2))
            U_after = np.trapezoid(np.exp(-BETA * t) * fel, t) + tail
            U_before = np.log(xs) / BETA + (1 - gam) * GS / BETA ** 2
            dv = abs((U_before - U_after) - P['dV'])
            w3 = dict(i=max(w3['i'], di), z=max(w3['z'], dz), v=max(w3['v'], dv / P['dV']))
            say(f'  Lambda = {L:g}, gamma = {gam:g}, loss {100*loss:.0f}%: impact {di:.1e} (n doubled: {abs(B["impact"]-B2["impact"]):.1e}), c/k {dz:.1e}, value loss {P["dV"]:.6f}, relative difference {dv/P["dV"]:.1e}; BVP converged: {B["success"] and B2["success"]}')
say(f'  largest differences: impact {w3["i"]:.1e}, c/k {w3["z"]:.1e}, value loss (relative) {w3["v"]:.1e}')
say()
say('Check 4. Ratchet: closed-form value loss against the trapezoid rule on the path (with the log tail), and the')
say('  budget identity int e^{-rt} c dt = k0 on the path, loss 25%.')
for L in LAMBDAS:
    d = store[(L, 'delta')]
    P = H.ratchet_response(d, R, BETA, MAIN_LOSS, T=3000.0, n=3000001)
    t = P['t']
    U_after = np.trapezoid(np.exp(-BETA * t) * P['lnc'], t) + np.exp(-BETA * t[-1]) * (P['lnc'][-1] / BETA + GS / BETA ** 2)
    U_before = GS / BETA ** 2
    pv = np.trapezoid(np.exp(-R * t) * np.exp(P['lnc']), t) + np.exp(-R * t[-1]) * np.exp(P['lnc'][-1]) / BETA
    say(f'  delta = {d:.4f}: value loss closed form {P["dV"]:.8f}, quadrature {U_before-U_after:.8f}; present value of consumption / k0 = {pv*BETA/(1-MAIN_LOSS):.8f}')
say()
say('Check 5. The consumption equivalent CE of the habit model on a finer quadrature (horizon 8000 years, 800001 points')
say('  against 4000 and 400001). CE is below the loss by construction, since the cut path is feasible after the loss. Loss 25%.')
for L in (0.2, 1.0):
    for gam in (1.0, 0.5):
        rho = H.rho_matching(L, gam, R, BETA)
        P = H.habit_response(gam, rho, R, BETA, MAIN_LOSS, T, N)
        ce0 = 100 * H.habit_lucas_equivalent(gam, rho, R, BETA, P["dV"]); ce1 = 100 * H.habit_lucas_equivalent(gam, rho, R, BETA, P["dV"], T=8000.0, n=800001)
        say(f'  Lambda = {L:g}, gamma = {gam:g}: CE {ce0:.4f}%, finer quadrature {ce1:.4f}%, against chi = {100*P["chi"]:.2f}%')
say()
say('Check 6. Appendix C of the paper (out/levy.txt): ratio of the growth-utility loss to psi0 ln(z1/z0), Lambda = 0.2,')
for loss, ref in ((0.25, 1.074), (0.50, 1.205)):
    P = H.growth_response(CARA(0.2), R, BETA, loss, T, N, man=store[(0.2, 'manG')])
    say(f'  loss {100*loss:.0f}%: {P["dV"]/(P["kVk"]*-np.log(1-loss)):.4f} here against {ref} in out/levy.txt')

say()
say('Check 7. The ratchet as a limit of growth utility: HARA utility u\'(g) = (g - a)^(-1/sigma) with floor a = -delta and')
say('  sigma rising. Loss 25%, delta matched in the Lambda = 1 block. Columns: sigma, chi (per cent), growth rate on impact (per cent).')
d1 = store[(1.0, 'delta')]
PR = H.ratchet_response(d1, R, BETA, MAIN_LOSS, T, N)
for sig in (5, 20, 100, 400, 1600):
    P = H.growth_response(HARA(sig, -d1), R, BETA, MAIN_LOSS, T, N)
    say(f'  sigma = {sig:5d}: chi {100*P["chi"]:.3f}, g0 {100*P["g"][0]:.4f}, largest gap in c/k from the ratchet path {np.max(np.abs(P["z"]-PR["z"])):.1e}')
say(f'  ratchet     : chi {100*PR["chi"]:.3f}, g0 {-100*d1:.4f}')

(OUT / 'compare_habit.txt').write_text('\n'.join(lines) + '\n')

# ----------------------------------------------------------------------------------------------- table
def cell(x, d=1):
    if x is None or not np.isfinite(x):
        return '--'
    t = f'{abs(x):.{d}f}'
    return ('$-$' + t) if x < 0 and float(t) != 0 else t


tex = ['% generated by code/scripts/compare_habit.py; do not edit']
for i, L in enumerate((0.2, 1.0)):
    if i:
        tex.append(r'\midrule')
    keys = [(L, 'G')] + [(L, 'H', g) for g in GAMMAS if (L, 'H', g) in rows] + [(L, 'R')]
    for k in keys:
        rw = rows[k]
        imp = '0' if abs(rw['impact']) < 5e-13 else cell(rw['impact'])
        over = 'no' if rw['over'] < 1e-6 else 'yes'
        hl = cell(rw['hl']) + (r'$^{\dagger}$' if k[1] == 'R' else '')
        tex.append(' & '.join([rw['label'], hl, cell(rw['half']), imp, cell(rw['s0']), over]
                              + [cell(c, 2) if np.isfinite(c) else 'n/f' for c in rw['chis']]
                              + [cell(rw['ce'], 2) if rw.get('ce') is not None else 'n/d']
                              + [cell(rw['bound'])]) + r' \\')
tex.append(r'\midrule')
for rw in cow_rows:
    tex.append(' & '.join([rw['label'], cell(rw['hl']), cell(rw['half']), cell(rw['impact']), cell(rw['s0']) + r'$^{\ddagger}$',
                           'no' if rw['over'] < 1e-6 else 'yes', '--', '--', '--', '--', '--']) + r' \\')
tex.append(r'\midrule')
tex.append(' & '.join(['Log utility, consumption jumps', '--', '0.0', cell(-100 * MAIN_LOSS), cell(100 * (1 - BETA / R)), 'no',
                       '10.00', '25.00', '50.00', '25.00', '--']) + r' \\')
(OUT / 'tables' / 'tbl_compare_habit.tex').write_text('\n'.join(tex) + '\n')
print('\n'.join(tex))

# ---------------------------------------------------------------------------------------------- figure
setup(**{'axes.grid': True})
L = 0.2
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
curves = [((L, 'G'), BLUE, '-', MODEL_LW, 'growth utility'),
          ((L, 'H', 1.0), ORANGE, '-', MODEL_LW, r'habit, $\gamma=1$'),
          ((L, 'H', 0.5), DARKORANGE, '-', MODEL_LW, r'habit, $\gamma=0.5$'),
          ((L, 'R'), AQUA, '-', MODEL_LW, 'ratchet')]
Q = H.log_response(R, BETA, MAIN_LOSS, T, N)
tt = Q['t']; m = tt <= 40
axs[0].plot(tt[m], 100 * (np.exp(Q['lnc'] - GS * tt) - 1)[m], color=BENCH, ls='--', lw=BENCH_LW, label='log utility')
axs[1].plot(tt[m], 100 * H.saving_rate(Q['c_over_k'], R)[m], color=BENCH, ls='--', lw=BENCH_LW)
for key, col, ls, lw, lab in curves:
    P = store[key]
    axs[0].plot(P['t'][m], 100 * (np.exp(P['lnc'] - GS * P['t']) - 1)[m], color=col, ls=ls, lw=lw, label=lab)
    axs[1].plot(P['t'][m], 100 * H.saving_rate(P['c_over_k'], R)[m], color=col, ls=ls, lw=lw)
ell = np.linspace(0.01, 0.55, 109)
manG = store[(L, 'manG')]
chiG = 1 - np.exp(-(manG.Vstar - manG.V(BETA / (1 - ell))) / float(CARA(L).du(GS)))
axs[2].plot(100 * ell, 100 * (chiG - ell), color=BLUE, lw=MODEL_LW)
for gam, col in ((1.0, ORANGE), (0.5, DARKORANGE)):
    man, rho = store[(L, 'manH', gam)]
    hk = H.habit_balanced(rho, R, BETA)[1]
    zt = hk * (rho + R) / (rho * (1 - ell) + hk)
    kVk = float(man.ut.du(GS)) * rho / (rho + hk)
    axs[2].plot(100 * ell, 100 * (1 - np.exp(-(man.Vstar - man.V(zt)) / kVk) - ell), color=col, lw=MODEL_LW)
d = store[(L, 'delta')]
ok = BETA / (1 - ell) < R + d
chiR = np.array([H.ratchet_response(d, R, BETA, e, T=1.0, n=2)['chi'] for e in ell[ok]])
axs[2].plot(100 * ell[ok], 100 * (chiR - ell[ok]), color=AQUA, lw=MODEL_LW)
axs[2].axhline(0, color=BENCH, ls='--', lw=BENCH_LW)
axs[0].set_ylabel('consumption, per cent of the\npath without the loss')
axs[1].set_ylabel('saving rate, per cent')
axs[2].set_ylabel(r'$\chi-\ell$, points')
axs[0].set_xlabel('years'); axs[1].set_xlabel('years'); axs[2].set_xlabel(r'loss of capital $\ell$, per cent')
axs[2].set_ylim(-0.3, 7)
axs[1].legend(*axs[0].get_legend_handles_labels(), loc='lower right', fontsize=TICK - 1.5, labelspacing=0.3, handlelength=1.8, borderpad=0.35, framealpha=0.95)
fig.tight_layout()
fig.savefig(OUT / 'figures' / 'fig_compare_habit.pdf', bbox_inches='tight'); plt.close(fig)
print('wrote fig_compare_habit')
