<!-- Describes what belongs in this directory. -->

# code/scripts

The scripts that produce everything the paper computes: the figures, the table bodies and the text reports
holding the numbers quoted in the text.

They are run from `code/`, not from here, with `PYTHONPATH=.` set, so that the package directory beside them
imports. Each writes into `code/out/`; none writes outside `code/`. Two of them, `scaling.py` and
`check_concavity_logvars.py`, only print, and their reports in `code/out/` are their standard output saved by
redirection; the three `abel_*.py` scripts are verifications that print and write nothing.

The model itself lives in the package directory, not here: these scripts set parameters, call it, and format
the output. The top-level `README.md` lists every script with what it computes and the files it writes.
