# Submitted to the Economic Journal, 31 October 2026

A frozen record of exactly what was sent. Nothing in this directory is edited after the day it is
made; a later submission of the same paper gets its own dated directory beside this one.

## What is here

- `sent/` the two documents the editor received, as PDFs, plus the pieces they were made from: the
  cover letter in markdown, because the PDF is generated from it, and the declarations cover page
  as its own file, because it is also a separate document in the project. The Economic Journal
  asks for one manuscript file and one cover letter, so the letter and the cover page were merged
  into `cover_letter_ej_with_cover_page.pdf` before upload. `online-submission-form.md` records
  what was typed into the portal, including the two JEL codes and the choice of handling editor.
- `manuscript/` the LaTeX source behind the anonymous PDF, flattened and self-contained: the
  wrapper, the body, the scaling section it inputs, the style file, the bibliography, the compiled
  `.bbl`, and only the tables and figures the manuscript actually cites. This is what goes to the
  publisher when a journal asks for source at acceptance, and what goes to a coauthor. It was
  compiled from a clean copy of its own directory before being frozen: 24 pages, no errors, no
  undefined citations or references, from the shipped `.bbl` without biber.
- `code/` the replication package as it stood on the day, a copy of the paper's `code/`, with the
  licence files added. All fifteen tests pass.
- `MANIFEST.md` the size and SHA-256 of every file here, with page counts for the PDFs.

## What is deliberately not here

The named version of the paper, the other build variants, and the build clutter.
`make_submission.py` selects rather than zips, so nothing reaches an editor that was not meant to.
Two stale backup files that sit in the paper's working `code/`, `_backup_make_tables.py` and
`_backup_tbl_speed.tex`, were left out: they predate the $\Lambda=17$ row of Table 1 and the cost
column, and restoring either would silently undo both.

## Anonymity

The anonymous build keeps the dedication to James Mirrlees and names Mirrlees and Nikolay Arefiev
in two acknowledgements in the text. It carries no author name, no email address and no repository
URL. This is the author's decision, recorded in the source on 18 October 2026 and re-confirmed
before submission.

## The commit

The replication package is also pushed. Record the commit hash in `MANIFEST.md` once it is pushed:
after that the hash is the better record and `code/` here is only a convenience.
