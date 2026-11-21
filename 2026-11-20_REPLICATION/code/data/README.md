<!-- Describes what belongs in this directory. -->

# data

The paper analyses no dataset of its own. The only data it uses are estimates and parameter values published by
other authors, which it quotes and sets against the predictions of the model. They are all listed in one file:

| | |
|---|---|
| `published_estimates.csv` | every published number quoted in the article or the working paper: source, where it is found in the source (table, figure, page or footnote), what it measures, the value as quoted, the unit, the sample, and whether the article quotes it (`article`) or only the working paper (`working paper only`) |

The values were transcribed by hand from the cited publications and are reproduced as the paper quotes them
(ranges are entered as a low and a high row; values the paper gives as approximate are marked so in the unit
column; a number the paper writes in words, such as "about twenty-four years", is entered in figures). The
location is the one the paper itself gives; where the paper cites a publication without a table, figure or page,
the entry reads `as cited in the paper`. Every row is quoted in the article, and therefore in the working paper as
well; no row is quoted by the working paper only.

The scripts do not read this file. Some of the published numbers are, however, inputs of the computations, and
are typed in the scripts that use them:

- **The persistence of consumption growth.** The paper's calibration is a quarterly persistence of consumption
  growth of 0.73, chosen by the author inside the range of 0.45 to 0.76 estimated by Carroll, Otsuka and Slacalek
  (2011, Table 4). The value 0.73 is not itself a published estimate and is not in the file. It enters as
  `E_CAL = -4 * np.log(0.73)` in `scripts/make_tables.py` and `scripts/stochastic.py`, as `LAM_CAL = lam_for_chi(0.73)`
  in `scripts/calibration_lambda.py`, and in the list `cases` of `scripts/wealth_dynamics.py`. The two ends of the
  published range, 0.45 and 0.76, are in the loop `for chi in (0.45, 0.6, 0.71, 0.73, 0.75, 0.76)` of
  `scripts/calibration_lambda.py`, which converts each persistence into a tolerance.
- **The parameter values of Carroll, Overland and Weil (2000).** The three pairs (0.25, 11/3), (0.5, 5) and
  (0.75, 9) and the rate 0.2 are the tuple `COW` and the constant `RHO_COW` of `scripts/compare_habit.py`; the pairs
  are also the tuple `COW` of `scripts/wealth_dynamics.py`, and pairs and rate are written out in
  `scripts/cow_halftimes.py`, `scripts/compare_habit_ge.py` and `tests/test_cdot.py`. The destruction of 10 per cent
  of capital and the balanced growth of 2 per cent of their experiment are the arguments `0.10` and `b_ + 0.06`
  (with the three pairs, growth is a third of 6 per cent) in `scripts/compare_habit.py` and `scripts/cow_halftimes.py`.
- **The half-times of Carroll, Overland and Weil (2000).** The published 11.6, 6.8 and 5.2 years appear only in
  text that `scripts/compare_habit.py` and `scripts/cow_halftimes.py` print beside the recomputed values; no
  computation uses them.

No other number of the file enters the code: the remaining rows are evidence with which the paper compares what
the model predicts. The numbers the paper computes come from the model's own parameters and are written to
`../out/`. The file is here so that every number in the paper that is not computed by the code can be traced to
its source in one place.
