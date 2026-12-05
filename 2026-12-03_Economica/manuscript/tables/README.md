<!-- Describes what belongs in this directory. -->

# tex/tables

The table bodies the paper includes. **Every file here is a copy**, written by
`code/sync_to_paper.sh` from `code/out/tables/`. Nothing here should be edited by hand: the edit
belongs in the script that generates the table, and anything changed here is overwritten by the next
sync.

Each file is the rows only; the `table` environment, caption and label are in the paper, which pulls
the body in with `\input`.
