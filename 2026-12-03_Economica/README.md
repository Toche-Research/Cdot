# Prepared for Economica (not yet submitted)

These are the files to send. Once the paper is submitted, add `SUBMITTED.md` here. From then on nothing in this directory is edited.

## What is here

- `sent/`: the documents to upload.
  - `cdot.pdf`: the manuscript, "Habit Formation as a Preference for Growth", 41 pages, with the author's details.
  - `cdot_titlepage_anon.pdf`: a one-page anonymous title page, for the editor to swap in if wanted.
  - `cover_letter_economica.md` and `.pdf`: the letter (2 pages).
  - `cover_page_cdot.pdf`: the title page with the declarations, including "Data and code availability".
  - `online-submission-form.md`: what to type into the portal (name, title, abstract of 155 words, three JEL codes, five keywords, as Economica asks).
- `manuscript/`: the LaTeX source behind the PDFs (body, sections, wrappers, style file, bibliography, a compiled `.bbl` for each wrapper, tables, figures, the source of the cover page), and the manuscript PDF. The folder was compiled on its own as a check on 3 December 2026: 41 pages, no errors, no undefined references.
- The replication package (code, data and working paper) is not in this directory: it is in `../2026-12-03_REPLICATION/`, which is what is pushed to the repository.
- `MANIFEST.md`: the size and SHA-256 of every file here, with page counts for the PDFs.

## State of the paper

Prepared from `article/tex/`; the paper carries "This version: November 30, 2026". The PDFs in `sent/` are the files in `article/tex/`, byte for byte. The anonymous title page is one page and breaks on the same word as page 1 of the manuscript. The bibliography was compiled with biblatex's bibtex backend.

Checked against the working sources on 3 December 2026: the manuscript sources, the PDFs, the abstract, the working paper and the code are current. A fresh build of `manuscript/` gave 41 pages, no errors, no undefined references or citations, the same `.bbl` and the same text as `sent/cdot.pdf` apart from the build date. Comments in the replication package that recorded the history of the work were rewritten so that only the explanations remain; no code and no output changed.

**Before uploading: push `../2026-12-03_REPLICATION/` to the repository**, since the letter, the cover page and the first footnote refer to the code, the data and the working paper there.
