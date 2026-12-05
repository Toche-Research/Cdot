<!-- Describes what belongs in this directory. -->

# code/tests

The test suite. It checks the model code against closed forms, limiting cases and independently
computed benchmarks, so that a change to the model that breaks a published number fails here first.

Run from `code/` with `PYTHONPATH=.` set: `python3 tests/test_cdot.py`. Each test prints `ok` and its name, and a
failure stops the run with an `AssertionError`; no pytest is needed. The tests read no data and need no network.
