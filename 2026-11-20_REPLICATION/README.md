# Habit Formation as a Preference for Growth

Replication package for the paper "Habit Formation as a Preference for Growth", by Patrick Toche. The repository is
at https://github.com/Toche-Research/Cdot.

## What is here

| | |
|---|---|
| `code/` | the code, the data it relies on (`code/data/`) and everything it produces (`code/out/`) |
| `working_paper/` | the working paper version of the paper, as a PDF (`cdot_wp.pdf`) |
| `README.md` | this file |

## The paper and the code

The paper studies a consumer whose utility depends on the growth rate of consumption, `u(ċ/c)`, and who inherits the
level of consumption: this is the limit of habit formation in which the habit stock adjusts instantly. Consumption
is then a state variable, it cannot jump, and the curvature of the utility function, measured by the tolerance
`Λ = -u'/u''`, sets the speed of adjustment. The code solves the model with three technologies. With linear
technology the dynamics reduce to the ratio of consumption to wealth and the growth rate, and the code computes the
saddle path by backward integration from the steady state. With neoclassical technology, `f(k) = k^(1/3)` with
depreciation, there are two state variables, capital and consumption, and the paths after a loss of capital are
solved as boundary-value problems. With a risky return on wealth, the Hamilton-Jacobi-Bellman equation is solved by
finite differences on three grids and extrapolated to a zero grid step. Further scripts compare the model with a
consumer who has an internal habit, with utility `(c/h^γ)^(1-η)/(1-η)`, and with a consumer whose consumption may
not fall faster than a given rate (a ratchet): after a loss of capital, with linear and with neoclassical
technology, and after a gain or a loss of wealth, quarter by quarter. Every model is compared with the Ramsey model
with logarithmic utility, which has the same long run.

## Data

The paper analyses no dataset of its own. The only data it uses are estimates and parameter values published by
other authors, which it quotes and compares with the predictions of the model. They are listed, each with its source
and the table, figure or page where it is found, in `code/data/published_estimates.csv`. The scripts do not read
that file. A few of the published numbers are inputs of the computations and are typed in the scripts that use
them: the calibration, a quarterly persistence of consumption growth of 0.73, is chosen inside the published range
of 0.45 to 0.76 (`E_CAL` in `scripts/make_tables.py` and `scripts/stochastic.py`, `LAM_CAL` in
`scripts/calibration_lambda.py`), and the habit model is solved at the parameter values of Carroll, Overland and
Weil (2000) (`COW` and `RHO_COW` in `scripts/compare_habit.py`). `code/data/README.md` gives the full list.

## Requirements

Python 3.10 or later with numpy, scipy and matplotlib. `code/requirements.txt` pins the versions of the author's
environment (Python 3.13, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2, sympy 1.14.0, mpmath 1.3.0):

```
pip install -r code/requirements.txt
```

sympy, with mpmath, is needed by four scripts only: `scaling.py` and the three verification scripts `abel_*.py`.

LaTeX is needed to draw the figures: their labels are typeset through matplotlib's `pgf` backend, which calls
`pdflatex` with the packages `amsmath` and `amssymb`, so the three scripts that draw (`figures.py`,
`compare_habit.py`, `stochastic.py`) need a TeX installation to save their PDFs. `compare_habit.py` and
`stochastic.py` write their tables and reports before they draw. The tests, the tables, the text reports and the
data need no LaTeX. No compiled extension and no special hardware is needed. The whole package takes about 24 minutes of
computing on one core, of which `stochastic.py` takes 16 and `compare_habit_ge.py` 4.

## How to run it

The scripts import the `cdot` package from `code/`, which is not installed, so `code` must be the working directory
and `PYTHONPATH` must point at it.

```
cd code
export PYTHONPATH=. MPLBACKEND=Agg
python3 tests/test_cdot.py
for s in figures make_tables calibration calibration_lambda levy compare_habit make_article_tables \
         compare_habit_ge cow_halftimes wealth_dynamics welfare_cost evidence_moments; do
    python3 scripts/$s.py
done
python3 scripts/check_concavity_logvars.py > out/check_concavity_logvars.txt
python3 scripts/check_existence.py
python3 scripts/stochastic.py
```

The tests need no pytest: the file runs its twenty-seven checks in turn, prints `ok` and the name of each, and stops
with an `AssertionError` on a failure. `make_article_tables.py` must follow `compare_habit.py`, whose table it
shortens; no other script reads what another writes, so `stochastic.py` can be run alongside the others.

The four scripts that need sympy are run in the same way:

```
python3 scripts/scaling.py > out/scaling.txt
python3 scripts/abel_hjb.py
python3 scripts/abel_affine.py
python3 scripts/abel_canonical.py
```

## What a run reproduces

Everything the scripts write goes to `code/out/`. The outputs shipped here are those of the author's run. On
20 November 2026 the whole package was run again from a clean copy, with the commands of the two blocks above,
Python 3.13 and the versions of numpy, scipy, matplotlib, sympy and mpmath given above:

- the twenty-seven tests passed and every script ended without error;
- all seven table bodies in `code/out/tables/`, `code/out/data/stochastic.csv` and twelve of the thirteen text
  reports, `code/out/scaling.txt` among them, came out byte for byte identical to the shipped files;
- `code/out/check_existence.txt` differs in one line only, which reports the seconds taken by a maximisation;
- the eight figures drawn by `figures.py` and `compare_habit.py` came out with the same size and differ only in the
  creation date, the modification date and the document identifier that a PDF file embeds;
- `code/out/figures/fig_stochastic.pdf` came out 91 bytes longer than the shipped file (92,548 against 92,457): its
  page content and its fonts are identical once decompressed, and the difference is in the compressed length of
  three streams, with the dates and the identifier.

## The scripts

All in `code/scripts/`; each writes under `code/out/`. The time is that of the run of 20 November 2026, in seconds.

| Script | What it computes | Writes | Seconds |
|---|---|---|---|
| `figures.py` | The figures, except the two listed below: the three-date diagram; the phase diagrams with linear technology, for CARA and for HARA utility; the paths of consumption against the Ramsey model; the half-life against the tolerance; the paths after a loss of capital with neoclassical technology, against time and in the plane of capital and consumption | `figures/fig_fisher.pdf`, `fig_phase_cara.pdf`, `fig_phase_hara.pdf`, `fig_paths_linear.pdf`, `fig_speed.pdf`, `fig_ge_capital_loss.pdf`, `fig_ge_kc.pdf` | 7 |
| `make_tables.py` | The speed of adjustment at seven tolerances and for the Ramsey benchmarks, and, after a loss of 20 or 50 per cent of capital, the saving rate on impact and at its peak, the year of the peak and the cost of the transition; the same for the variant in which utility depends on the level of consumption as well as on its growth rate | `tables/tbl_speed.tex`, `tables/tbl_mixed.tex` | 4 |
| `calibration.py` | Numbers quoted in the text: the steady-state saving rate, half-lives against the tolerance, the oscillation threshold, the saving rate after a loss of capital, how far and for how long consumption drifts down with linear technology | `calibration.txt` | 1 |
| `calibration_lambda.py` | Numbers quoted in the text on the calibration: the map between the tolerance, the stable eigenvalue, the half-life and the quarterly persistence of consumption growth; the tolerances that correspond to the published range of persistence; the saving rate after a loss of capital at the calibration | `calibration_lambda.txt` | 2 |
| `levy.py` | The cost of a levy on wealth under growth utility against its cost under logarithmic utility (appendix of the working paper) | `levy.txt` | 2 |
| `compare_habit.py` | Growth utility, internal habit and ratchet after a loss of capital, with linear technology: the response of consumption on impact, the half-life, the saving rate, two measures of the loss of value, and the numerical checks | `tables/tbl_compare_habit.tex`, `figures/fig_compare_habit.pdf`, `compare_habit.txt` | 30 |
| `make_article_tables.py` | Nothing: it cuts the table of `compare_habit.py` down to the rows and columns printed in the article | `tables/tbl_compare_habit_article.tex` | 0 |
| `compare_habit_ge.py` | The same comparison with neoclassical technology, a loss of 20 or 50 per cent of capital at the steady state, with checks of the sufficiency conditions on the computed paths | `tables/tbl_habit_ge.tex`, `compare_habit_ge.txt` | 230 |
| `cow_halftimes.py` | The half-times of the experiment of Carroll, Overland and Weil (2000), recomputed at three rates of time preference and on two grids | `cow_halftimes.txt` | 3 |
| `wealth_dynamics.py` | The response of consumption to a gain or a loss of wealth, on impact and quarter by quarter, as a fraction of the response under logarithmic utility: growth utility, habit, ratchet | `tables/tbl_wealth.tex`, `wealth_dynamics.txt` | 7 |
| `welfare_cost.py` | The cost of the transition after a loss of capital in three metrics. The paper quotes none of this report; `make_tables.py` imports the functions of this script for the last column of `tbl_speed.tex`, and `calibration_lambda.py` for the same cost at the calibration | `welfare_cost.txt` | 5 |
| `evidence_moments.py` | The autocorrelation of annual and of quarterly consumption growth with a risky return, by simulation with three seeds. Not quoted in the paper | `evidence_moments.txt` | 28 |
| `check_concavity_logvars.py` | A check that the habit problem is concave in transformed variables. It prints only; no number of it is used in the paper | `check_concavity_logvars.txt`, by redirection | 8 |
| `check_existence.py` | Checks of the existence results for the habit model: the saddle property, the stable manifold, the conditions of the maximum principle, and direct maximisation. No number of it is used in the paper | `check_existence.txt` | 74 |
| `stochastic.py` | The model with a risky return, at two volatilities and five tolerances: the mean and the dispersion of the ratio of consumption to wealth, mean consumption growth, the volatility of consumption growth relative to that of wealth growth and its slope on lagged wealth growth, each extrapolated over three grids; the stationary density and the policy function; grid, boundary and Monte Carlo checks | `tables/tbl_stochastic.tex`, `figures/fig_stochastic.pdf`, `data/stochastic.csv`, `stochastic_checks.txt` | 940 |
| `scaling.py` | The scaling property of the model with linear technology and the closed-form saddle path for HARA utility, symbolically and numerically. Needs sympy; it prints only | `scaling.txt`, by redirection | 43 |
| `abel_hjb.py`, `abel_affine.py`, `abel_canonical.py` | Verifications of derivations: the policy equation from the Hamilton-Jacobi-Bellman equation; that a straight saddle path is never optimal; the reduction to an Abel equation. Need sympy; they print to the screen | nothing | 1, 1, 3 |

`tests/test_cdot.py` took 13 seconds.

## How the numbers reach the text

The scripts write three kinds of output, and the paper uses each as it is. The files in `code/out/tables/` are the
bodies of the tables printed in the paper, each headed by a line that names the script that wrote it:

```
% generated by code/scripts/wealth_dynamics.py; do not edit
```

The PDFs in `code/out/figures/` are its figures. The numbers quoted in the running text are in the text reports
`code/out/*.txt`, one report per script: for example the calibration `Λ = 54.1`, its half-life of 0.55 years and the
range of tolerances from 41 to 343 are in `calibration_lambda.txt`. This package has no file of LaTeX macros: a
number quoted in the text is checked by finding it in the report of the script that the table above names.

## Layout of `code/`

```
cdot/         the model: linear and neoclassical technology, the risky return, the habit and the ratchet, the figure style
scripts/      the scripts listed above
tests/        the test suite
data/         the published estimates the paper quotes
out/          everything the scripts write: tables/, figures/, data/ and text reports
```

`code/README.md` documents the modules of `cdot/` one by one.

## Licences

The code is released under the MIT Licence (`code/LICENSE`) and the generated output under CC BY 4.0;
`code/LICENSES.md` gives the details. The published estimates in `code/data/` belong to the publications cited.
