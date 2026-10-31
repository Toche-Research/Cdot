"""Every figure of the paper except the one for the uncertainty extension, which scripts/stochastic.py draws.

Writes a PDF per figure, which is the only form the paper uses, to the directory given on the
command line (default out/figures):
    fig_fisher          Figure 1: the three-date Fisher diagram in the (g1, g2) plane.
    fig_phase_cara      Figure 2, left panel: phase diagram, linear technology, CARA felicity.
    fig_phase_hara      Figure 2, right panel: the same with HARA felicity and a growth floor.
    fig_paths_linear    Figure 3: time paths against Ramsey, linear technology.
    fig_speed           Figure 4: half-life of the adjustment against tolerance, and its scaled form.
    fig_ge_capital_loss Figure 5: the neoclassical economy after a loss of capital.
    fig_ge_kc           Figure 6: the same paths projected on the (k, c) plane.

The file names were fixed before Figures 2 and 3 were merged into a single two-panel figure, so from
fig4 onwards the number in the file name is one ahead of the number in the paper.

Run from code/:  PYTHONPATH=. python3 scripts/figures.py [outdir]
"""
import sys
import numpy as np
from pathlib import Path
from cdot.style import (setup, BLUE, ORANGE, AQUA, INK, INK2, BENCH, GRID, ANNOT, TICK, TITLE,
                        BLUE_LIGHT, BLUE_DARK, GREY_LIGHT, GREY_DARK, MODEL_LW, BENCH_LW)  # selects the pgf backend; must precede pyplot
import matplotlib.pyplot as plt
from cdot.utility import CARA, HARA
from cdot import pe, ge, fisher

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'out' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
# The grid is switched on here, for the whole script, and switched off again inside phase().
#
# These figures carried a grid until 25 October 2026, when code/cdot/style.py was replaced by the
# house master Styles/figstyle.py. The old copy set 'axes.grid': True in rcParams; the master
# deliberately leaves `axes.grid` unset, so every figure of this paper lost its grid silently. It
# was never a decision to drop it. (The old setting is in _archive/pre_style_2026-10-25/.)
#
# The right place to put it back is here rather than in the style, by the house rule: the style
# module says how a thing looks, the figure decides whether it appears. So the colour and the
# weight of the grid stay with the master (grid.color, grid.linewidth) and are not set here, and
# only the decision to have one is made in this file.
setup(**{'axes.grid': True})
R, BETA = 0.05, 0.03                 # partial equilibrium: interest rate and rate of time preference


def save(fig, name):
    """Write one figure to OUT as a PDF, which is the only form the paper uses.

    No PNG. sync_to_paper.sh copies only *.pdf, so a PNG here was never published; it merely sat
    in out/figures/ beside the PDF it duplicated. PNGs also carry generator provenance metadata
    in their headers, which PDFs do not, which is the reason the house style writes one only when
    it is explicitly asked for.
    """
    fig.savefig(OUT / f'{name}.pdf', bbox_inches="tight"); plt.close(fig)
    print('wrote', name)


# ---------------------------------------------------------------- fig_fisher: Figure 1 of the paper
def fig_fisher():
    """Three dates, two growth decisions: budget lines and indifference curves for two values of r2.

    HARA felicity with a growth floor a = -50%. The annotated points are the numerical optima on each
    budget line, and illustrate that a higher r2 raises both growth rates (Section 2).
    """
    a, s = -0.5, 1 / 3                          # u'(g) = (g - a)^(-1/s)
    ut = HARA(s, a)
    u = ut.u
    uinv = lambda v: a + ((1 - 1 / s) * v) ** (1 / (1 - 1 / s))
    beta, r1, m = 0.10, 0.10, 1.75
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    g1 = np.linspace(-0.3, 0.4, 600)
    # One hue per family, as cdot.style sets it out: the budget line is solid and its indifference
    # curve dashed, so the dash pattern says which kind of curve it is, and lightness says which
    # value of r2, the lighter being the lower.
    for (r2, col, lab), off in zip(((0.10, BLUE_LIGHT, r'$r_2=10\%$'), (0.21, BLUE_DARK, r'$r_2=21\%$')), ((-62, -14), (8, 4))):
        g2b = fisher.budget_g2(g1, r1, r2, m)
        ax.plot(g1, g2b, color=col, lw=1.8, label=f'budget, {lab}')
        x1, x2 = fisher.optimum(u, beta, r1, r2, m, lo=a + 1e-6)
        lev = u(x1) + u(x2) / (1 + beta)
        gg = np.linspace(-0.3, 0.4, 600)
        with np.errstate(invalid='ignore', over='ignore'):
            ic = fisher.indifference_g2(uinv, u, gg, lev, beta)
        ax.plot(gg, ic, color=col, lw=1.0, ls='--')
        ax.plot(x1, x2, 'o', color=col, ms=5, mec='white', mew=0.8)
        ax.annotate(f'({x1:.3f}, {x2:.3f})', (x1, x2), xytext=off, textcoords='offset points', fontsize=ANNOT,
                    color=INK)
    ax.axhline(0, color=INK2, lw=0.6); ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlim(-0.3, 0.4); ax.set_ylim(-0.3, 0.4)
    ax.set_xlabel(r'growth between dates 0 and 1, $g_1$'); ax.set_ylabel(r'growth between dates 1 and 2, $g_2$')
    ax.legend(loc='upper right'); ax.set_aspect('equal')
    save(fig, 'fig_fisher')


# ------------------------------------------- fig_phase_cara and fig_phase_hara: the two panels of Figure 2
def phase(ut, name, title, glim=(-0.06, 0.10), zlim=(0.005, 0.07), z0s=(0.015, 0.05)):
    """Phase diagram of the reduced system (eq. pe) in the (z, g) plane for one felicity.

    Draws the nullclines, the flow, the saddle path of pe.saddle_path, the steady state (beta, r - beta)
    and the initial growth rates at the ratios z0s. When the felicity has a finite floor g_min, the
    inadmissible region below it is shaded.
    """
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    # The two phase diagrams are the exception to the grid switched on at setup() above. Their
    # content is the flow: the streamlines, the two dotted nullclines and the saddle path. A grid
    # behind all of that reads as a fourth set of lines and competes with the trajectories, so it
    # is dropped here rather than being left to the reader to disentangle.
    ax.grid(False)
    zz, gg = np.meshgrid(np.linspace(*zlim, 40), np.linspace(*glim, 40))
    with np.errstate(invalid='ignore'):
        U_ = (zz + gg - R) * zz
        V_ = ut.Lam(gg) * (zz - BETA)
    if np.isfinite(ut.g_min):
        V_ = np.where(gg > ut.g_min, V_, np.nan); U_ = np.where(gg > ut.g_min, U_, np.nan)
        ax.axhspan(glim[0], ut.g_min, facecolor='none', edgecolor='#a9a8a3',
                   hatch='////', lw=0.0, zorder=0)
        ax.axhline(ut.g_min, color='#a9a8a3', lw=0.8, zorder=1)
        ax.text(zlim[0] + 0.035 * (zlim[1] - zlim[0]), ut.g_min,
                r'$g<a$: intolerable', ha='left', va='top',
                # the fractional sizes here are squeezed to fit this figure; ANNOT is the default
                fontsize=7.5, color=INK, zorder=6, clip_on=True,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.4, alpha=0.92))
    ax.streamplot(zz, gg, U_, V_, color='#b9b8b3', density=1.0, linewidth=0.5, arrowsize=0.6)
    ax.axvline(BETA, color=INK2, lw=0.9, ls=':'); ax.text(BETA, glim[1], r' $\dot g=0$', va='top', fontsize=7.5, color=INK, zorder=6,
            bbox=dict(facecolor='white', edgecolor='none', pad=1.2, alpha=0.92))
    zl = np.linspace(*zlim, 50)
    ax.plot(zl, R - zl, color=INK2, lw=0.9, ls=':')
    zt = zlim[0] + 0.75 * (zlim[1] - zlim[0])
    ax.text(zt, R - zt + 0.002, r'$\dot z=0$', ha='left', va='bottom', fontsize=7.5,
            color=INK, zorder=6,
            bbox=dict(facecolor='white', edgecolor='none', pad=1.2, alpha=0.92))
    Z, G = pe.saddle_path(ut, R, BETA, zlim=(zlim[0] * 0.9, zlim[1] * 1.1), glim=(glim[0] - 0.05, glim[1] + 0.05))
    ax.plot(Z, G, color=BLUE_DARK, lw=2.0, label='saddle path')
    # The marked initial ratios are points of the saddle path, not a second family, so they carry
    # its hue and are told from it by the white edge rather than by a hue of their own.
    for z0 in z0s:
        g0 = np.interp(z0, Z, G)
        ax.plot(z0, g0, 'o', color=BLUE_DARK, ms=5, mec='white', mew=0.8)
    ax.plot(BETA, R - BETA, 'o', color='black', ms=5)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xlim(*zlim); ax.set_ylim(*glim)
    ax.set_xlabel('consumption–wealth ratio, $z=c/k$'); ax.set_ylabel(r'consumption growth, $g=\dot c/c$')
    ax.set_title(title, loc='left', color=INK)
    save(fig, name)


# -------------------------------------------- fig_paths_linear: Figure 3 of the paper (linear technology)
def fig_paths():
    """Time paths of c/k, of consumption growth and of log consumption, from c0/k0 = 5%.

    Two CARA tolerances against the Ramsey benchmarks with log and with CRRA (gamma = 2) utility in
    levels. Log consumption is measured relative to the inherited c0 in both cases, so the Ramsey jump
    at date zero is visible in the right-hand panel.
    """
    z0, T = 0.05, 120
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    # One hue per family, as in fig_ge below: the two paths of the model are solid and separated by
    # lightness, the two Ramsey benchmarks dashed and separated by lightness, the lighter of each
    # pair being the lower parameter value. The benchmark that used to be dash-dotted is dashed,
    # because under this scheme the dash pattern says only that a curve is a benchmark.
    cases = [(CARA(0.02), BLUE_LIGHT, r'growth utility, $\Lambda=0.02$'),
             (CARA(0.2), BLUE_DARK, r'growth utility, $\Lambda=0.2$')]
    for ut, col, lab in cases:
        P = pe.path(ut, R, BETA, z0, T=T, n=1201)
        axs[0].plot(P['t'], P['z'], color=col, lw=MODEL_LW)
        axs[1].plot(P['t'], 100 * P['g'], color=col, lw=MODEL_LW, label=lab)
        axs[2].plot(P['t'], np.log(P['c'] / P['c'][0]), color=col, lw=MODEL_LW)
    for gam, col, lab in ((1.0, GREY_LIGHT, r'Ramsey, log'), (2.0, GREY_DARK, r'Ramsey, $\gamma=2$')):
        Q = pe.ramsey_crra(gam, R, BETA, T=T, n=1201)
        c0 = Q['c'][0]
        axs[0].plot(Q['t'], Q['z'], color=col, ls='--', lw=BENCH_LW)
        axs[1].plot(Q['t'], 100 * Q['g'], color=col, ls='--', lw=BENCH_LW, label=lab)
        axs[2].plot(Q['t'], np.log(Q['c'] / (z0 * 1.0)), color=col, ls='--', lw=BENCH_LW)
    axs[0].set_ylabel(r'$c/k$'); axs[1].set_ylabel(r'consumption growth, %'); axs[2].set_ylabel(r'$\ln(c_t/c_0)$')
    for ax in axs: ax.set_xlabel('years')
    axs[1].legend(loc='lower right', fontsize=TICK - 1.5, labelspacing=0.3,
                  handlelength=1.8, borderpad=0.35, framealpha=0.95)
    fig.tight_layout()
    save(fig, 'fig_paths_linear')


# ------------------------------------------------------- fig_speed: Figure 4 of the paper
def fig_speed():
    """Left: half-life ln2/|eps| against Lam. Right: the same curves rescaled, beta x half-life against Lam/beta:
    they coincide, since |eps|/beta = (sqrt(1 + 4 Lam/beta) - 1)/2 depends on Lam/beta only."""
    L = np.logspace(-3, 1, 200)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    styles = ((0.02, BLUE_LIGHT, '-', 2.0), (0.03, BLUE, (0, (5, 2)), 1.5),
              (0.05, BLUE_DARK, (0, (1, 1.5)), 1.5))
    for b, col, ls, lw in styles:
        eps = (b - np.sqrt(b ** 2 + 4 * b * L)) / 2
        hl = np.log(2) / -eps
        axs[0].plot(L, hl, color=col, ls=ls, lw=lw, label=fr'$\beta={100*b:.0f}\%$')
        axs[1].plot(L / b, b * hl, color=col, ls=ls, lw=lw, label=fr'$\beta={100*b:.0f}\%$')
    for ax in axs:
        ax.set_xscale('log'); ax.set_yscale('log')
    axs[0].set_xlabel(r'tolerance, $\Lambda=-u^\prime/u^{\prime\prime}$')
    axs[0].set_ylabel('half-life, years')
    axs[1].set_xlabel(r'scaled tolerance, $\Lambda/\beta$')
    axs[1].set_ylabel(r'$\beta\times$ half-life')
    axs[0].set_title('(a) half-life', loc='left', color=INK)
    axs[1].set_title(r'(b) rescaled: time in units of $1/\beta$', loc='left', color=INK)
    axs[0].legend(loc='upper right')
    fig.tight_layout()
    save(fig, 'fig_speed')


# --------------------- fig_ge_capital_loss and fig_ge_kc: Figures 5 and 6 of the paper
def fig_ge():
    """The neoclassical economy after a loss of 20% of its capital, against the Ramsey benchmarks.

    Four panels: capital, consumption, consumption growth and the gross saving rate, all against years
    (fig_ge_capital_loss, Figure 5). The same two paths are then projected on the (k, c) plane with the
    log Ramsey saddle path for comparison (fig_ge_kc, Figure 6).
    """
    tech = ge.Tech(A=1.0, alpha=1 / 3, delta=0.05)
    ss = ge.steady_state(tech, BETA)
    k0, c0, T = 0.8 * ss[2], ss[3], 250
    t = np.linspace(0, T, 1001)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.8))
    out = {}
    # One hue per family, as cdot.style sets it out: the two paths of the model are solid and
    # separated by lightness, the two Ramsey benchmarks dashed and separated by lightness. The
    # lighter of each pair is the lower parameter value. The benchmark that used to be dash-dotted
    # is dashed here, because under this scheme the dash pattern says only that a curve is a
    # benchmark, and lightness says which benchmark.
    for ut, col, lab in ((CARA(0.05), BLUE_LIGHT, r'growth utility, $\Lambda=0.05$'),
                         (CARA(2.0), BLUE_DARK, r'growth utility, $\Lambda=2$')):
        sol = ge.solve_path(ut, tech, BETA, k0, c0, T=600, n=4001)
        g, th, k, c = sol.sol(t)
        out[lab] = (k, c)
        axs[0, 0].plot(t, k / ss[2], color=col, lw=MODEL_LW, label=lab)
        axs[0, 1].plot(t, c / ss[3], color=col, lw=MODEL_LW)
        axs[1, 0].plot(t, 100 * g, color=col, lw=MODEL_LW)
        axs[1, 1].plot(t, 100 * (1 - c / (tech.A * k ** tech.alpha)), color=col, lw=MODEL_LW)
    for gam, col, lab in ((1.0, GREY_LIGHT, 'Ramsey, log'), (2.0, GREY_DARK, r'Ramsey, $\gamma=2$')):
        sol = ge.ramsey_path(gam, tech, BETA, k0, T=600, n=4001)
        k, c = sol.sol(t)
        gr = np.gradient(np.log(c), t)
        axs[0, 0].plot(t, k / ss[2], color=col, ls='--', lw=BENCH_LW, label=lab)
        axs[0, 1].plot(t, c / ss[3], color=col, ls='--', lw=BENCH_LW)
        axs[1, 0].plot(t, 100 * gr, color=col, ls='--', lw=BENCH_LW)
        axs[1, 1].plot(t, 100 * (1 - c / (tech.A * k ** tech.alpha)), color=col, ls='--', lw=BENCH_LW)
    axs[0, 0].set_ylabel(r'capital, $k/k^*$'); axs[0, 1].set_ylabel(r'consumption, $c/c^*$')
    axs[1, 0].set_ylabel('consumption growth, %'); axs[1, 1].set_ylabel('gross saving rate, %')
    for ax in axs[1]: ax.set_xlabel('years')
    axs[0, 0].legend(fontsize=TICK, loc='lower right')
    fig.tight_layout()
    save(fig, 'fig_ge_capital_loss')
    # (k, c) projection
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    # The two paths keep the hues they have in Figure 5, and the log Ramsey benchmark keeps the
    # lightness it has there, so that a curve looks the same in both figures.
    for lab, (k, c) in out.items():
        col = BLUE_LIGHT if '0.05' in lab else BLUE_DARK
        ax.plot(k / ss[2], c / ss[3], color=col, lw=MODEL_LW, label=lab)
        ax.plot(k[0] / ss[2], c[0] / ss[3], 'o', color=col, ms=4)
    sol = ge.ramsey_path(1.0, tech, BETA, k0, T=600, n=4001)
    k, c = sol.sol(t)
    ax.plot(k / ss[2], c / ss[3], color=GREY_LIGHT, ls='--', lw=BENCH_LW, label='Ramsey, log (saddle path)')
    ax.plot(1, 1, 'ko', ms=4)
    ax.set_xlabel(r'$k/k^*$'); ax.set_ylabel(r'$c/c^*$'); ax.legend(fontsize=TICK, loc='lower right')
    save(fig, 'fig_ge_kc')


if __name__ == '__main__':
    fig_fisher()
    phase(CARA(0.02), 'fig_phase_cara', r'CARA in growth, $\Lambda=0.02$')
    phase(HARA(0.5, -0.02), 'fig_phase_hara', r'HARA in growth, $\sigma=0.5$, $a=-2\%$')
    fig_paths()
    fig_speed()
    fig_ge()
