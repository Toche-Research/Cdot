"""The half-times of the experiment of Carroll, Overland and Weil (2000, p. 350), recomputed.

The lines below repeat, without change, the block of scripts/compare_habit.py that writes the paragraph
"The experiment of Carroll, Overland and Weil (2000, p. 350)" of out/compare_habit.txt: destruction of 10% of
capital on the balanced path, linear technology, balanced growth of 2%, that is r - beta = 6% at the three pairs
(gamma, eta) = (0.75, 9), (0.5, 5), (0.25, 11/3), rho = 0.2; beta = 1%, 3%, 9% (their discount rate is not stated
with the figure). Solver: cdot.habit.habit_bvp; half-time: cdot.habit.half_time (years until c/k has closed half
of its gap). A second run with twice the nodes is added as a check.

Quoted in the footnote on the half-times in the comparison section of the article and in the text of the working
paper. Formerly x_cow_halftimes.py (renamed on 21 November 2026).

Writes out/cow_halftimes.txt.  Run from code/:  PYTHONPATH=. MPLBACKEND=Agg python3 scripts/cow_halftimes.py
"""
import os
import numpy as np
from cdot import habit as H

RHO_COW = 0.2
out = []
for b_ in (0.01, 0.03, 0.09):
    msg = f'beta = {b_:.2f}, r = {b_+0.06:.2f}:'
    for gam, sig in ((0.75, 9.0), (0.5, 5.0), (0.25, 11 / 3)):
        B = H.habit_bvp(gam, RHO_COW, b_ + 0.06, b_, 0.10, n=8001, sigma=sig)
        B2 = H.habit_bvp(gam, RHO_COW, b_ + 0.06, b_, 0.10, n=16001, sigma=sig)
        h1 = H.half_time(B["t"], B["c_over_k"], B["zs"]); h2 = H.half_time(B2["t"], B2["c_over_k"], B2["zs"])
        msg += (f' gamma = {gam:g}: growth {100*B["g"]:.3f}%, half-time {h1:.2f} (n doubled: {h2:.2f}), '
                f'half-life {np.log(2)/abs(B["eps"]):.2f}, bvp ok {B["success"] and B2["success"]};')
    print(msg); out.append(msg)
out.append('Published (Carroll, Overland and Weil 2000, p. 350): 11.6, 6.8 and 5.2 years for gamma = 0.75, 0.5, 0.25.')
print(out[-1])
os.makedirs('out', exist_ok=True)
open('out/cow_halftimes.txt', 'w').write('\n'.join(out) + '\n')
