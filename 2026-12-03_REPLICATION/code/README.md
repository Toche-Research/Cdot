# Cdot: Python code

Module-by-module documentation of the code of "Habit Formation as a Preference for Growth". The repository's
top-level `README.md` is the place to start: it says what the paper is, how to run everything from a clean
copy, which script produces which figure and table, and what the code requires. This file records the detail
that belongs at code level and is not repeated there.

The code computes optimal paths when utility depends on the growth rate of consumption, `u(ċ/c)`, and
consumption is inherited, and compares them with the paths of a consumer with an internal habit and of a consumer
whose consumption may not fall faster than a given rate (a ratchet).

## Layout
```
cdot/         the model (the importable package)
scripts/      the scripts that produce the tables, the figures and the numbers quoted in the text
tests/        the test suite
data/         the published estimates the paper quotes
out/          everything the scripts write: tables/, figures/, data/ and text reports
```
`LICENSE` and `LICENSES.md` give the licences, and `requirements.txt` the versions of the author's environment.

## The package `cdot/`
- **`utility.py`**: the utility functions of the growth rate. Each provides `u`, `du` and `Lam = -u'/u''`,
  the tolerance for fluctuations in the growth rate.
  - `CARA(psi)`
  - `HARA(sigma, a)`, with a minimal tolerable growth rate `a`
  - `Linear`, the log benchmark. Provided for reference only: no script instantiates it, and the log
    benchmark drawn in the figures comes from the closed forms in `pe.ramsey_crra`, `ge.ramsey_path`
    and `fisher.optimum_log`.
- **`pe.py`**: linear technology (constant interest rate `r`).
  - The reduced system in `(z, g)`, with `z = c/k`.
  - The steady state, the Jacobian and the stable eigenvalue.
  - The saddle path, by backward integration along the stable eigenvector. The integration stops at
    `T`, so the branch returned narrows when `|ε|` is very small; every calibration in the paper is
    well inside the range the default `T` covers. See the docstring of `saddle_path`.
  - `g0` by bisection, optimal paths, and the Ramsey CRRA benchmark.
- **`ge.py`**: neoclassical technology (planner).
  - The system in `(g, θ, k, c)`, its steady state (the modified golden rule) and eigenvalues.
  - Optimal paths by `solve_bvp`, with terminal conditions on the stable subspace.
  - The Ramsey benchmark.
- **`mixed.py`**: utility over levels and growth, `U = v(c) + κ φ(g)` (CRRA `v`, CARA `φ`), neoclassical
  technology: steady state, numerical Jacobian, paths by `solve_bvp`.
- **`fisher.py`**: three dates, two decisions.
  - The budget curve in the `(g1, g2)` plane and the numerical optimum.
  - The closed form for `u = ln(1+g)`.
- **`stochastic.py`**: a risky return on wealth. The HJB equation in `ln(c/k)` by implicit upwind finite
  differences, the stationary density and the annual moments from the same generator, Richardson extrapolation
  over three grids, and simulation. The iteration returns the number of sweeps and the final change rather than
  raising, so a caller that needs a guarantee of convergence should test them.
- **`habit.py`**: the comparison with linear technology. The internal habit with utility `ln c - γ ln h` and
  `dh/dt = ρ (c - h)`, written as a growth-rate problem in the habit stock; the ratchet; the habit with relative
  risk aversion above one by a boundary-value solver; the measures of the loss of value.
- **`habit_eta.py`**: the habit with utility `(c/h^γ)^(1-η)/(1-η)` and linear technology, by its stable manifold:
  the response of consumption to a change in wealth.
- **`habit_ge.py`**: the habit and the ratchet with neoclassical technology, in three formulations that are
  checked against one another.
- **`style.py`**: figure style, with colours validated for colour-blind readers.

## Scripts
Each script is run from this directory with `PYTHONPATH=.` set, and its docstring says what it computes.

Scripts that write the tables and figures of the paper:
- **`scripts/figures.py`**: every figure except the two below, as PDFs in `out/figures/`: `fig_fisher`,
  `fig_phase_cara`, `fig_phase_hara`, `fig_paths_linear`, `fig_speed`, `fig_ge_capital_loss`, `fig_ge_kc`.
- **`scripts/make_tables.py`**: `out/tables/tbl_speed.tex` (speed of adjustment and the saving rate after a loss
  of capital) and `out/tables/tbl_mixed.tex` (the variant with utility over levels and growth). It imports the
  cost of the transition from `scripts/welfare_cost.py`.
- **`scripts/stochastic.py`**: the section on a risky return: `out/tables/tbl_stochastic.tex`,
  `out/figures/fig_stochastic.pdf`, `out/data/stochastic.csv` and `out/stochastic_checks.txt`, which holds the
  grid, boundary, penalty and Monte Carlo checks quoted in the notes to the table. This is the long script.
- **`scripts/compare_habit.py`**: growth utility, habit and ratchet after a loss of capital, linear technology:
  `out/tables/tbl_compare_habit.tex`, `out/figures/fig_compare_habit.pdf`, `out/compare_habit.txt`.
- **`scripts/make_article_tables.py`**: reads `out/tables/tbl_compare_habit.tex` and writes the shorter
  `out/tables/tbl_compare_habit_article.tex`. Run it after `compare_habit.py`.
- **`scripts/compare_habit_ge.py`**: the same comparison with neoclassical technology:
  `out/tables/tbl_habit_ge.tex`, `out/compare_habit_ge.txt`.
- **`scripts/wealth_dynamics.py`**: the response of consumption to a change in wealth:
  `out/tables/tbl_wealth.tex`, `out/wealth_dynamics.txt`.

Scripts that write the numbers quoted in the running text:
- **`scripts/calibration.py`**: `out/calibration.txt` (the steady-state saving rate, half-lives against `Λ`, the
  oscillation threshold, the saving rate after a loss of capital, the drift of consumption with linear
  technology).
- **`scripts/calibration_lambda.py`**: `out/calibration_lambda.txt` (the calibration `Λ = 54.1`: the map between
  the tolerance, the half-life and the quarterly persistence of consumption growth).
- **`scripts/cow_halftimes.py`**: `out/cow_halftimes.txt` (the half-times of the experiment of Carroll, Overland
  and Weil, 2000, recomputed).
- **`scripts/levy.py`**: `out/levy.txt` (the cost of a levy on wealth, in the appendix of the working paper).
- **`scripts/scaling.py`**: the scaling reduction and the closed-form HARA saddle path. It writes no file of its
  own: `out/scaling.txt` is its standard output, saved by redirection. It needs `sympy`.

Computations that support the paper but from which it quotes no number:
- **`scripts/welfare_cost.py`**: `out/welfare_cost.txt`, the cost of the transition in three metrics. The paper
  quotes none of the file; `make_tables.py` and `calibration_lambda.py` import its functions, for one column of
  `tbl_speed.tex` and for the same cost at the calibration.
- **`scripts/evidence_moments.py`**: `out/evidence_moments.txt`, the autocorrelation of consumption growth with a
  risky return.
- **`scripts/check_existence.py`**: `out/check_existence.txt`, numerical checks of the existence results for the
  habit model. Its first and last lines carry the date and the running time.
- **`scripts/check_concavity_logvars.py`**: checks of concavity in transformed variables. It prints only;
  `out/check_concavity_logvars.txt` is its standard output, saved by redirection.

## Verification scripts
These produce no figure, table or `out/` file, and no result in the paper depends on running them. They check
derivations and need `sympy`.
- **`scripts/abel_hjb.py`**: the HJB equation, the first-order and envelope conditions and the policy ODE of the
  model with linear technology.
- **`scripts/abel_affine.py`**: that a straight saddle path is never optimal under the paper's assumption on
  utility.
- **`scripts/abel_canonical.py`**: the reduction to the canonical Abel form and the closed-form saddle path on
  the integrable HARA family, against `cdot/pe.py`.

## Tests
**`tests/test_cdot.py`**: twenty-seven tests, run in the order in which they are defined; each prints `ok` and
its name, and a failure stops the run with an `AssertionError`. No pytest is needed.
- Fifteen tests of the results the paper states analytically: the eigenvalue formula; the saddle path against
  bisection; the Lagrange identity `u'(g_t) ∝ e^{(β−r)t} k_t`; the equivalence with log utility over a finite
  horizon; the log limit as `Λ → ∞`; `g0 → −∞` as `β → 0`; the Fisher closed form; convergence and ODE residuals
  with neoclassical technology; the oscillation threshold; `θ = c/H` with neoclassical technology; log levels plus
  growth against the rescaled growth model; a risky return (the small-σ limit and an identity); the scaling
  reduction; the HARA closed form; the bound on the cost of a levy.
- Six tests of the comparison with the habit and the ratchet with linear technology (`cdot/habit.py`).
- Six tests of the habit and the ratchet with neoclassical technology (`cdot/habit_ge.py`).

## Running
```
cd code
export PYTHONPATH=. MPLBACKEND=Agg
python3 tests/test_cdot.py
python3 scripts/figures.py
```
and so on: the top-level `README.md` gives the full list of commands in the order in which they were run. Every
script must be run from `code/`: several refer to `out/tables`, `out/figures` and `out/` by relative path.
Requirements: Python 3.10 or later, numpy, scipy, matplotlib, and sympy with mpmath for `scripts/scaling.py` and
the verification scripts. `requirements.txt` lists the versions.
