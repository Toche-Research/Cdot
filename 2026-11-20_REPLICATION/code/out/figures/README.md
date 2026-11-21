<!-- Describes what belongs in this directory. -->

# code/out/figures

Where the figure scripts write their output. **This directory is generated.** Everything in it is
reproducible from the code, and nothing in it should be edited by hand.

Produced by `figures.py`, `stochastic.py` (`fig_stochastic.pdf`) and `compare_habit.py`
(`fig_compare_habit.pdf`), run from `code/` with `PYTHONPATH=.` set. These PDFs are the figures of the paper.

A PDF file embeds its creation date and a document identifier, so a figure that is regenerated has the same
size as the one kept here and differs from it in those few bytes only.
