<!-- Describes what belongs in this directory. -->

# code/out

Everything the code produces. **This whole tree is generated** and is reproducible by rerunning the
scripts; nothing in it should be edited by hand.

| | what it holds |
|---|---|
| `figures/` | the figures of the paper, as PDFs |
| `tables/` | the bodies of the tables of the paper, as LaTeX fragments |
| `data/` | the moments behind the table and the figure on a risky return, as a CSV file |
| `*.txt` | text reports, one per script: the numbers quoted in the text of the paper, and the numerical checks |

The outputs are kept in the repository deliberately, so that a reader can compare what a run produces with
what the author's run produced, and can inspect a result without rerunning a long computation.
