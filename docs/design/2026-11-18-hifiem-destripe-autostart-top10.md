# Step 59 tuner: start from paper values, automatic run on start, top-ten proposals

Date: 2026-11-18. User goal: "app should start with the paper values, do an automatic sweep and find the best
conditions for the dataset and propose the top ten". Extends the automatic-run design
(`2026-11-18-hifiem-destripe-autorun-design.md`); everything there holds.

## Paper values at start
- The settings form always opens with the paper values (`info.paper`), even when a saved deband file exists. The
  "Load saved" button still fills the saved settings on request.

## Automatic run on start
- Server option `--autorun` (launcher flag `--autorun`, passed through): after the session loads, if no automatic run is
  active (stage1/stage2) the server starts one on the default sections (5760, 6000, 6240 when present in the stack,
  else the stack's z nearest to those) exactly as `POST /api/autorun` would. If an interrupted run exists, it is
  resumed instead of starting a new one. Logged to the job log; errors are logged and shown in the run panel, never
  fatal to the app.

## Top-ten proposals (settings, not tries)
- A "proposal" is one settings set evaluated on every z of the latest automatic run. Candidates: every distinct
  settings set of that run (stage-1 variants, paper, stage-2 combinations) that is done on all the run's z.
- Ranking: eligible proposals pass the guard at every z (as in the run's winner rule); sorted by mean broad over the
  z (lower is better), ties by mean stripe, then mean damage. Proposals failing the guard are excluded (counted).
- `GET /api/proposals?n=10` -> {"run": id, "state", "proposals": [{rank, settings, diff, mean_broad, mean_stripe,
  mean_damage, per_z: [{z, try, broad, stripe, damage}], is_paper, is_winner}], "excluded_guard": k,
  "incomplete": m, "paper": {mean_broad, ...}} - the paper settings always reported for comparison, also when not in
  the top ten.
- Page: a "Top 10 proposals" section at the top of the results area, filling in while the run progresses (provisional
  until the run state is done; labelled so): rank, changes vs paper, mean broad / stripe / damage, improvement vs
  paper in %, per-z broad; buttons "load settings" (fills the form), "show" (loads that proposal's try at the current z
  as A with B = compare), "save" (existing save path, that z's try).
- The automatic-run winner is proposal rank 1 when the run is done (same rule).

## Testing
- Unit: proposals ranking from synthetic run records/stats (eligibility, guard exclusion, incomplete exclusion,
  ordering and ties, paper always reported, winner == rank 1 when done); `--autorun` starts a run on start, resumes an
  interrupted one, does nothing when one is active; launcher passes --autorun (DRY_RUN); page shows paper values at
  start (static check that the form fill uses info.paper on load).
- Live: restart with `--autorun`; confirm the run starts by itself, the form shows paper values, proposals fill in;
  at the end the top ten are reported to the user.
