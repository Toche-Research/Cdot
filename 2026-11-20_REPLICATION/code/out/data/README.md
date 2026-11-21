<!-- Describes what belongs in this directory. -->

# code/out/data

Generated intermediate data. **This directory is generated** and is safe to delete and rebuild.

| | |
|---|---|
| `stochastic.csv` | written by `scripts/stochastic.py`: every moment of the model with a risky return, on each of the three grids and extrapolated |

It is kept in the repository so that a reader can inspect what the table and the figure were made from without
rerunning a long computation. The published estimates the paper quotes are not here but in `code/data/`.
