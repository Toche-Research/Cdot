<!-- Describes what belongs in this directory. -->

# tex/figures

The figures the paper includes, as PDFs. **Nothing here is drawn by hand and nothing here is the
original.** Every file is a copy.

How a figure reaches this directory:

1. A script draws it and writes it to `code/out/figures/`. For this paper those scripts are `figures.py`, `stochastic.py`.
2. `code/sync_to_paper.sh` copies every `.pdf` from `code/out/figures/` into this directory. It
   copies the table bodies, the macro files and the TikZ fragments in the same pass.
3. The paper picks them up through `\graphicspath{{figures/}}`, so `\includegraphics{fig_name}`
   resolves here.

The order is therefore always: edit the script, rerun it, run `code/sync_to_paper.sh`, rebuild the
paper. A PDF edited in this directory, or dropped in by hand, is overwritten the next time the sync
runs.

To check that this directory is in step with its source:

    md5sum code/out/figures/*.pdf tex/figures/*.pdf
