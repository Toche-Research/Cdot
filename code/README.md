# Cdot: Python code

Module-by-module documentation of the code. The repository's top-level `README.md` is the place to
start: it explains what the paper is, how to run everything from a clean checkout, which script
produces which figure and table, and what the code requires. This file records the detail that
belongs at code level and is not repeated there.

This code replaces the earlier MATLAB (`bvp4c`) and Maple worksheets in `_archive/Simulations/`,
which are left untouched. It computes optimal paths when felicity depends on the growth rate of
consumption, `u(ċ/c)`, and consumption is inherited.

## Layout
- **`cdot/utility.py`**: the felicity families. Each provides `u`, `du` and `Lam = -u'/u''`.
  - `CARA(psi)`
  - `HARA(sigma, a)`, with a minimal tolerable growth rate `a`
  - `Linear`, the log benchmark. Provided for reference only: no script instantiates it, and the log
    benchmark drawn in the figures comes from the closed forms in `pe.ramsey_crra`, `ge.ramsey_path`
    and `fisher.optimum_log`.
- **`cdot/pe.py`**: linear technology (constant interest rate `r`).
  - The reduced system in `(z, g)`, with `z = c/k`.
  - The steady state, the Jacobian and the stable eigenvalue.
  - The saddle path, by backward integration along the stable eigenvector. The integration stops at
    `T`, so the branch returned narrows when `|ε|` is very small; every calibration in the paper is
    well inside the range the default `T` covers. See the docstring of `saddle_path`.
  - `g0` by bisection, optimal paths, and the Ramsey CRRA benchmark.
- **`cdot/ge.py`**: neoclassical technology (planner).
  - The system in `(g, θ, k, c)`, its steady state (the modified golden rule) and eigenvalues.
  - Optimal paths by `solve_bvp`, with terminal conditions on the stable subspace.
  - The Ramsey benchmark.
- **`cdot/mixed.py`**: felicity over levels and growth, `U = v(c) + κ φ(g)` (CRRA `v`, CARA `φ`), neoclassical
  technology: steady state, numerical Jacobian, paths by `solve_bvp`.
- **`cdot/fisher.py`**: three dates, two decisions.
  - The budget curve in the `(g1, g2)` plane and the numerical optimum.
  - The closed form for `u = ln(1+g)`.
- **`cdot/stochastic.py`**: the uncertainty extension of Section 6. The HJB equation in `ln(c/k)` by
  implicit upwind finite differences, the stationary density from the same generator, and simulation.
  The iteration returns the number of sweeps and the final change rather than raising, so a caller
  that needs a guarantee of convergence should test them.
- **`cdot/style.py`**: figure style, with colours validated for colour-blind readers.

## Scripts
- **`scripts/figures.py`**: Figures 1 to 6 of the paper, written to `../figures/` as PDF and PNG. The
  file names run from `fig1` to `fig7`, one ahead of the paper's numbering from `fig4` onwards; the
  header of the script gives the mapping.
- **`scripts/make_tables.py`**: Tables 1 and 3 of the paper, written to `out/tables/tbl_speed.tex`
  and `out/tables/tbl_mixed.tex`.
- **`scripts/stochastic.py`**: Table 2 and Figure 7 of the paper, written to
  `out/tables/tbl_stochastic.tex` and `out/figures/fig_stochastic`, together with
  `out/data/stochastic.csv` and `out/stochastic_checks.txt`, which holds the grid, boundary, penalty and
  Monte Carlo checks quoted in the notes to Table 2. The dotted reference line in the figure is the
  log benchmark `r − β − ς²/2`.
- **`scripts/calibration.py`**: the numbers quoted in the text of Sections 4 and 5 that are not in a
  table (the drift of consumption in Figure 3 of the paper, half-lives against Λ and the Λ that
  minimises them, the crossing with log Ramsey, the overshooting of capital, the saving hump at
  Λ = 17 and its path against log Ramsey), written to `out/calibration.txt`.
- **`scripts/levy.py`**: the levy example of Appendix C (cost of a levy against the log benchmark),
  written to `out/levy.txt`.
- **`scripts/scaling.py`**: the scaling reduction and the closed-form HARA saddle path behind the
  scaling paragraph and the Remark on an exact benchmark, both in `../tex/scaling_section.tex`, which
  `cdot.tex` inputs at the end of Section 4. It writes no file of its own: `out/scaling.txt` is its
  standard output, saved by redirection.

## Verification scripts
These produce no figure, table or `out/` file, and no result in the paper depends on running them.
They check derivations and are kept as evidence. The top-level `README.md` says what each one
establishes.
- **`scripts/abel_hjb.py`**: the HJB equation, the first-order and envelope conditions and the policy
  ODE behind eq. (pe) of Proposition 4.
- **`scripts/abel_affine.py`**: that a straight saddle path is never optimal under the paper's
  assumption on felicity.
- **`scripts/abel_canonical.py`**: the reduction to the canonical Abel form and the closed-form saddle
  path on the integrable HARA family, against `cdot/pe.py`.

The symbolic scripts import `sympy` directly. An earlier version carried a fallback to a local
source tree, which has been removed: install `sympy` from `requirements.txt` instead.

## Tests
- **`tests/test_cdot.py`**: fifteen tests, run in the order in which they are defined.
  - Eigenvalue formula.
  - Saddle path against bisection.
  - Lagrange identity `u'(g_t) ∝ e^{(β−r)t} k_t`.
  - Equivalence with log utility (finite horizon).
  - Log limit as `Λ → ∞`.
  - `g0 → −∞` as `β → 0`.
  - Fisher closed form.
  - Convergence and ODE residuals in general equilibrium.
  - Oscillation threshold `βΛ(0) < 4c*|y''(k*)|`.
  - `θ = c/H` in general equilibrium.
  - Log levels plus growth equal the growth model with `Λ(0) = ψ/ω`.
  - Uncertainty: the small-σ limit and the identity behind Section 6.
  - Scaling reduction and the HARA closed form.
  - The levy bound of Appendix C.

Propositions 2 (discounting is necessary) and 3 (jumps) have no numerical content and are not tested.

## Figure files and the paper's numbering
| File | Paper |
|---|---|
| `fig1_fisher` | Figure 1 |
| `fig2_phase_cara`, `fig3_phase_hara` | Figure 2, left and right |
| `fig4_paths_linear` | Figure 3 |
| `fig5_speed` | Figure 4 |
| `fig6_ge_capital_loss` | Figure 5 |
| `fig7_ge_kc` | Figure 6 |
| `fig_stochastic` | Figure 7 |
| `tex/tables/tbl_speed.tex`, `tbl_stochastic.tex`, `tbl_mixed.tex` | Tables 1, 2, 3 |

## Running
```
cd code
PYTHONPATH=. python3 tests/test_cdot.py
PYTHONPATH=. python3 scripts/figures.py
PYTHONPATH=. python3 scripts/make_tables.py
PYTHONPATH=. python3 scripts/calibration.py
PYTHONPATH=. python3 scripts/stochastic.py
PYTHONPATH=. python3 scripts/scaling.py > out/scaling.txt
PYTHONPATH=. python3 scripts/levy.py
```
Every script must be run from `code/`: several refer to `out/tables`, `out/figures` and `out/` by
relative path. Requirements: Python 3.10 or later, numpy, scipy, matplotlib, and sympy with mpmath for
`scripts/scaling.py` and the verification scripts. The top-level `README.md` lists the versions.

## Correspondence with the old code
| Old | New |
|---|---|
| `rg1.m`, `rgopen*.m` (bvp4c, open economy) | `pe.saddle_path`, `pe.path` |
| `rgclosed*.m` (bvp4c, closed economy) | `ge.solve_path` |
| `rgphase*.m`, `phase.ps` | `scripts/figures.py: phase()` |
| `2period*.mws` (Fisher diagram) | `fisher.py`, `scripts/figures.py: fig_fisher()` |
| `rgjacob.mws`, `manifold.mws` | `pe.jacobian`, `ge.jacobian`, `ge.eigen` |
