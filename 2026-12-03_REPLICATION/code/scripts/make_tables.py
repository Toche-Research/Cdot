"""Tables 1 and 3 of the paper, as LaTeX table bodies written into out/tables/.

    tbl_speed.tex  Table 1: adjustment speeds, the saving response and the welfare cost of a loss of
                     capital, for growth utility at seven tolerances and for the Ramsey benchmarks.
                     The seventh tolerance is the calibration of the wealth section, the value at which
                     the quarterly persistence of consumption growth with linear technology is 0.73,
                     Lambda = e + e^2/beta with e = -4 ln 0.73 (54.08, printed 54.1).
                     Columns: the half-life of c/k under linear technology; the half-life of the slower
                     stable root and the period of the oscillation under neoclassical technology; then,
                     for losses of 20% and 50% of capital, the gross saving rate on impact, its peak,
                     the year of the peak and the cost d. The cost d is the permanent reduction in the
                     growth rate of consumption, in percentage points per year, whose discounted
                     utility cost equals the transition's, [u(g*) - u(g* - d)]/beta = W(k*) - W(k0),
                     evaluated at the neoclassical steady state, where g* = 0; it is imported from
                     scripts/welfare_cost.py, where it is metric (b), rather than recomputed here, and
                     is taken at that script's longer horizon. Printed to two decimals.
                     Years of the peak are printed to one decimal, so that every year quoted in the
                     text is traceable to the table: the peak at Lambda = 17 is at 4.5 years, which a
                     whole-year column rounded to 4 against a text reading "four and a half years".
    tbl_mixed.tex  Table 3: the same speed and saving statistics for the variant of Section 7, in which
                     utility is over both the level and the growth rate of consumption. Years of the
                     peak are printed to one decimal here too.

Also prints the steady-state gross saving rate and the oscillation threshold Lambda_0 quoted in the notes
to Table 1 and in Section 5.
Run from code/:  PYTHONPATH=. python3 scripts/make_tables.py
"""
import numpy as np
from pathlib import Path
from cdot.utility import CARA
from cdot import ge

# The cost d of Table 1 is metric (b) of scripts/welfare_cost.py; import it rather than restate it.
# Under `PYTHONPATH=. python3 scripts/make_tables.py` from code/ the first form works, scripts/ being
# a namespace package on the path; the second covers a run with only scripts/ on the path.
try:
    from scripts.welfare_cost import HORIZONS, loss_growth, loss_ramsey, d_growth, d_ramsey
except ImportError:                                 # pragma: no cover - path fallback
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from welfare_cost import HORIZONS, loss_growth, loss_ramsey, d_growth, d_ramsey

HORIZON = HORIZONS[-1]                              # the longer horizon of welfare_cost.py, 600 years

BETA = 0.03
R = 0.05
tech = ge.Tech(A=1.0, alpha=1 / 3, delta=0.05)
ss = ge.steady_state(tech, BETA)
k0, c0 = 0.8 * ss[2], ss[3]
t = np.linspace(0, 300, 30001)
srate = lambda k, c: 100 * (1 - c / (tech.A * k ** tech.alpha))


LOSSES = (0.2, 0.5)


def row_growth(L):
    """One growth-utility row of Table 1 for CARA tolerance L: half-lives, period, saving responses
    and the cost d, in percentage points per year, for each loss."""
    eps_pe = (BETA - np.sqrt(BETA ** 2 + 4 * BETA * L)) / 2
    w, _ = ge.eigen(CARA(L), tech, BETA)
    st = w[w.real < 0]
    dom = st[np.argmax(st.real)]                       # slowest stable root
    period = 2 * np.pi / abs(dom.imag) if abs(dom.imag) > 1e-12 else np.nan
    out = [np.log(2) / -eps_pe, np.log(2) / -dom.real, period]
    for loss in LOSSES:
        sol = ge.solve_path(CARA(L), tech, BETA, (1 - loss) * ss[2], c0, T=600, n=4001)
        g, th, k, c = sol.sol(t)
        s = srate(k, c)
        ip = np.argmax(s)
        d, _ = d_growth(L, loss_growth(L, loss, HORIZON))
        out += [s[0], s[ip], t[ip], 100 * d]
    return out


def row_ramsey(gam):
    """One Ramsey row of Table 1 for CRRA curvature gam. The linear-technology half-life is not defined
    here, because c/k jumps to its steady state at once, so that column is left blank."""
    ks = ss[2]
    lam = (BETA - np.sqrt(BETA ** 2 - 4 * ss[3] * tech.d2y(ks) / gam)) / 2
    out = [np.nan, np.log(2) / -lam, np.nan]
    for loss in LOSSES:
        sol = ge.ramsey_path(gam, tech, BETA, (1 - loss) * ks, T=600, n=4001)
        k, c = sol.sol(t)
        s = srate(k, c)
        ip = np.argmax(s)
        d, _ = d_ramsey(gam, loss_ramsey(gam, loss, HORIZON))
        out += [s[0], s[ip], t[ip], 100 * d]
    return out


fmt = lambda x, d=1: '--' if not np.isfinite(x) else f'{x:.{d}f}'
# Each loss block is four statistics wide: impact, peak, year of the peak to one decimal, cost d to two.
block = lambda v: " & ".join(f"{fmt(v[3 + 4 * j])} & {fmt(v[4 + 4 * j])} & {fmt(v[5 + 4 * j])} & "
                             f"{fmt(v[6 + 4 * j], 2)}" for j in range(2))
# The calibration: quarterly persistence exp(-|eps|/4) = 0.73 with linear technology, |eps| = (sqrt(beta^2 + 4 beta
# Lambda) - beta)/2, so Lambda = e + e^2/beta with e = -4 ln 0.73 (as lam_for_chi in scripts/wealth_dynamics.py).
E_CAL = -4 * np.log(0.73)
LAM_CAL = E_CAL + E_CAL ** 2 / BETA                 # 54.08
lines = []
for L in (0.02, 0.05, 0.2, 1.0, 2.0, 17.0, LAM_CAL):
    v = row_growth(L)
    lab = f'{L:.1f}' if L == LAM_CAL else f'{L:g}'
    lines.append(f"Growth utility, $\\Lambda={lab}$ & {fmt(v[0])} & {fmt(v[1])} & {fmt(v[2],0)} & "
                 + block(v) + " \\\\")
    print(lines[-1])
lines.append('\\midrule')
for gam in (1.0, 2.0):
    v = row_ramsey(gam)
    lab = 'log' if gam == 1 else f'$\\eta={gam:g}$'
    lines.append(f"Ramsey, {lab} & {fmt(v[0])} & {fmt(v[1])} & {fmt(v[2],0)} & "
                 + block(v) + " \\\\")
    print(lines[-1])
s_ss = srate(ss[2], ss[3])
out = Path(__file__).resolve().parents[1] / 'out' / 'tables' / 'tbl_speed.tex'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text('% generated by code/scripts/make_tables.py; do not edit\n' + '\n'.join(lines) + '\n')
print('steady-state saving rate', s_ss, 'Lambda bar', 4 * ss[3] * abs(tech.d2y(ss[2])) / BETA)

# Table 3 of the paper: utility over levels and growth, U = c^(1-gamma)/(1-gamma) + kappa phi(g),
# with CARA phi and psi = 0.2
from cdot.mixed import Mixed
lines2 = []
for gam in (1.0, 2.0):
    for om in (0.05, 0.2, 0.5, 0.9):
        M = Mixed(gam, 0.2, om, tech, BETA)
        w = np.linalg.eigvals(M.jacobian())
        st = w[w.real < 0]; dom = st[np.argmax(st.real)]
        row = [np.log(2) / -dom.real]
        for loss in LOSSES:
            sol = M.solve_path((1 - loss) * ss[2], c0)
            g, lam, k, c = sol.sol(t)
            s = srate(k, c); ip = np.argmax(s)
            row += [s[ip], t[ip]]
        lab = 'log' if gam == 1 else f'{gam:g}'
        lines2.append(f"{lab} & {om:g} & {fmt(row[0])} & {fmt(row[1])} & {fmt(row[2])} & {fmt(row[3])} & {fmt(row[4])} \\\\")
        print(lines2[-1])
out2 = out.parent / 'tbl_mixed.tex'
out2.write_text('% generated by code/scripts/make_tables.py; do not edit\n' + '\n'.join(lines2) + '\n')
