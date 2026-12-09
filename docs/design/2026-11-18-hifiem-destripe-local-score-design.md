# Step 59 tuner: local (row-block) stripe and broad scores as the objective

Date: 2026-11-18. Finding: the search winner of run 2 scored better than the paper settings on all 12 validation
sections, but at z 4243 it visibly leaves short, tapered curtaining streaks that the paper settings remove. The scores
use one column profile over the full tile height, so partial-height streaks barely count. Measured in 256-row blocks
the paper settings are better at every tested z (`checks/results/check_local_stripe.json`: z 4243 local stripe paper
14.3 / winner 58.1; z 5010 9.2 / 16.6; z 6000 8.8 / 12.2). User choice: add local scores, optimise and validate on
them, re-run the search from the paper settings.

## Scores
- `local_stripe`, `local_broad`: the existing stripe and broad definitions applied to the column profile of each block
  of LOCAL_BLOCK_ROWS = 256 rows (x >= min_x; the last partial block dropped; a tile shorter than a block is one block),
  using the whole tile's p1-p99 range for the units (as now); each is the RMS over blocks of the per-block values.
  `local_stripe_p90`: the 90th percentile over blocks of the per-block stripe (reported, not optimised).
- Objective `local = local_stripe + local_broad` (same units). The full-height stripe and broad stay in stats.json and
  in every table, for reference.
- Stored in stats.json with `local_v: 1`; `run_try` writes them for new tries; for older done tries they are computed
  on demand from result.npy and the raw tile (never under self.lock; written back atomically, as for damage v2).

## Where they are used
- Search and staged runs: the score of a settings set is the mean `local` over the run's z (was mean broad). Gains,
  the 0.5% round threshold, the 0.1% noise floor, the winner and the proposals ranking all use it. Ties: mean
  local_stripe, then mean damage.
- Validate stage: `worse` when the winner's local_stripe or local_broad is higher than the paper's at that section
  (full-height scores no longer decide). The table shows local and full-height scores.
- Gallery, top-10, proposals and tries tables show local_stripe and local_broad next to stripe and broad; sorting
  defaults to local.
- A run's record stores the objective name (`"objective": "local"`); runs created before this change keep
  `"broad"` and are displayed as they were (no re-ranking of finished runs).

## Re-run
- After this change is reviewed and the app restarted (with the user's ok), a new search run starts from the paper
  settings on z 5760, 6000, 6240 (round-0 tries reused; their local scores computed on demand), followed by the
  validate stage on the 12 production sections.

## Testing
- Unit: synthetic streaks covering a quarter of the height raise local_stripe much more than the full-height stripe;
  full-height stripes raise both; block handling (partial block, short tile); objective and tie rules; v1 on-demand
  recompute; validate verdict on local scores; a staged/search record with objective "broad" still loads and displays.
- Live: the winner of the new run must not leave the z 4243 streaks; checked visually against the paper settings.
