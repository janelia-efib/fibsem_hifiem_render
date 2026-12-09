# Step 59 tuner: automatic run with previews - design

Date: 2026-11-18. Approved by the user in chat (questions 1-5 and the design). Extends the step 59 destripe tuning app
(`2026-11-17-hifiem-destripe-tuner-design.md`, `2026-11-17-hifiem-destripe-sweep-design.md`); everything there holds.
Every try still goes through `Session.submit`, so it stays bit-identical to step 56.

## Part A - damage score, previews, gallery, top-10 panels

### Damage score
- For a try with raw tile `raw` and result `out`, over columns x >= min_x: R = raw - out (float64), split into
  blocks of 256 rows (the last partial block is dropped; a tile shorter than 256 rows is one block); c = column mean of
  R within each block (broadcast); damage = sum((R - c)^2) / max(sum(R^2), 1e-12) over the blocks. 0 = everything
  removed is column-shaped (stripes); 1 = nothing column-shaped. Rounded to 4 decimals. Stored with `damage_v: 2`.
- Revision 2026-11-18: the first definition used one column mean over the full tile height. On live data every try
  scored ~0.9 (hifiem's stripes change along y), so the guard could reject nothing. With 256-row blocks the paper
  settings score 0.13 and the strongest coarse try 0.08 (`checks/results/check_damage_blocks.json`). Values without
  `damage_v: 2` are recomputed on demand.
- `run_try` adds `damage` to stats.json for new tries. For a done try without it (older tries), the server computes it
  on demand (needs the raw tile of that z and result.npy) and writes it back to stats.json atomically.
- Guard: a try at z passes when damage <= 1.5 x the damage of the paper-settings try at the same z (the done try whose
  settings equal `paper_settings()` at that z). With no paper try at that z, the guard is "unknown" (shown, not
  filtered). The factor 1.5 is a module constant.
- Revision 2026-11-19 (user): the factor is 1.2. Run 3 (local objective) spent the whole 1.5x allowance (damage
  1.4-1.5x paper) and its winner made clearly stronger white vertical ghosts around small dark particles at z 5846
  than the paper settings; the stripe scores cannot see them, the damage score does.

### Preview spot
- One spot per z (x, y tile pixels, the centre of a 512 x 512 preview), stored in `<store>/spots.json` (atomic).
  Default: the centre of the tile. `POST /api/spot {z, x, y}` sets it; the page sets it by a "set preview spot" mode
  on the overview click (the normal click still places the crop). Changing a spot only changes which crops are drawn.
- Revision 2026-11-18 (user): the spot is drawn on the overview image as a square outline (distinct colour from the
  crop box, labelled "preview"), for the loaded z. The spot has a size: 512, 1024 or 2048 px, default 2048, chosen in
  the page next to the set-spot control and stored with the spot (`POST /api/spot {z, x, y, size}`; spots saved
  without a size are 2048). The window is clamped inside the tile. Spot PNGs are cached per centre and size
  (`<kind>_<x>_<y>_<size>.png`). Gallery cards and Top 10 / proposal rows load a thumbnail
  (`GET /api/preview?...&thumb=1`: the spot PNG block-mean downsampled to at most 512 px, cached as
  `<kind>_<x>_<y>_<size>_t.png`); clicking a thumbnail opens the full-size PNG in a new tab.

### Preview images
- `GET /api/preview?id=<try>&kind=<kind>` returns a PNG (Content-Type image/png):
  - `removed_tile`: whole-tile removed image R (x >= min_x region, others 0), downsampled 8x by block mean, shown with a
    symmetric range +-p99.5(|R|) of the full-resolution R; cached on disk as `try_NNNN/removed_tile.png`.
  - `corrected_spot`, `removed_spot`: 512 px crops of out and R at the try's z spot; corrected uses the raw tile's
    display range; removed uses +-p99.5 of that crop; cached as `try_NNNN/<kind>_<x>_<y>.png` (key includes the spot).
  - `raw_spot` and `compare_spot` (id ignored, `z` param required): the raw and compare-stack crops at the spot.
- Unknown try, not done, or bad kind -> 400.

### Gallery and top-10
- `GET /api/gallery?z=<z or all>` -> {"cards": [...]} for done tries: id, z, broad, stripe, damage, guard (pass / fail /
  unknown), diff (settings_diff), sorted by z then broad ascending; damage computed on demand where missing (this can
  take ~2 s per old try the first time; the page shows the cards as they come back).
- `GET /api/top?z=<z>&n=10` -> the n best by broad among tries passing the guard at that z (unknown-guard tries are
  excluded when a paper try exists at that z).
- Page: a "Gallery" section with a z filter (all / each z with done tries): one card per try with the removed_tile
  image, corrected_spot and removed_spot, scores (broad, stripe, damage; guard fail shown in red), and the changes vs
  paper; clicking a card loads its z if needed and sets it as A with B = compare. A "Top 10" section per z: one row per
  try with raw_spot, corrected_spot, compare_spot and removed_spot side by side plus its scores. Images load lazily
  (loading="lazy"); both sections refresh when tries finish.

## Part B - automatic run (sensitivity scan, then refine)

### Plan
- Sections: 5760, 6000, 6240 by default (the page lets the user edit the list before starting).
- Stage 1 variants, each a single change from the paper settings (plus the paper settings themselves):
  - per scale i = 1..6: bands_len x0.6 and x1.6; mask_len x0.5 and x2; max_angle 2.4 and 9.6; max_ratio 0.15 and 0.6;
  - scale 1 thresh_mul 1.0 and 2.5;
  - details start, end, middle, mul x0.6 and x1.6; details len x0.6 and x1.6;
  - adjust_beta false.
  - Lengths: nearest odd integer, ties upward; bands_len clamped to [mask_len + 2, 1001]; mask_len clamped to
    [3, bands_len - 2]; details len clamped to [3, 1001]. A variant equal to the paper value after rounding is dropped.
    Each variant passes validate_settings.
  - Paper values: bands_len 161, 161, 161, 201, 251, 301; mask_len 5, 9, 13, 19, 43, 75; e.g. bands_len x0.6 =
    97, 97, 97, 121, 151, 181 and x1.6 = 257, 257, 257, 321, 401, 481; mask_len x2 = 11, 19, 27, 39, 87, 151.
  - 61 variants + paper = 62 settings x 3 z = 186 tries.
- Stage 2 (starts automatically when every stage-1 try is done, error, cancelled or lost):
  - For each stage-1 variant: improvement = mean over the run's z of (paper broad - variant broad) at the same z; it
    is eligible when it is done and passes the guard at every z.
  - Per settings field keep its best eligible variant with improvement > 0; take the top 4 fields by improvement.
  - Candidates: every on/off combination of those (up to) 4 changes applied to the paper settings (2^k combinations,
    the all-off one is the paper settings), skipping invalid combinations (noted in the run record), on every z.
  - With fewer than 2 improving fields, stage 2 is skipped and the run notes "no combination candidates".
- Winner: among stage-2 candidates (or stage-1 variants when stage 2 is skipped) that are done and pass the guard at
  every z, the lowest mean broad. Shown with its settings diff; the user saves it with the existing save button.
- Cap: 400 tries per run (after duplicate removal); duplicates and existing tries are reused through submit.

### Run lifecycle
- `POST /api/autorun {zs}` -> {id, stage1_tries, estimate_s}; one run active at a time (400 otherwise).
- `GET /api/autoruns` -> runs newest first: id, created, zs, state (stage1, stage2, done, stopped, interrupted),
  counts per stage (done / running / queued / failed), stage-2 fields chosen with improvements, notes, winner
  (settings diff, mean broad, per-z broad and damage).
- `POST /api/autorun/stop {id}` cancels the run's queued tries (same rule as sweep stop: only tries the run created and
  no other live sweep/run lists) and sets state stopped.
- `POST /api/autorun/resume {id}` for a stopped or interrupted run resubmits its missing tries (lost, cancelled, never
  submitted) and continues the stage logic.
- Persisted as `<store>/autorun_NNNN.json` (atomic). On app start a run that was stage1/stage2 becomes interrupted.
- The stage logic runs in a monitor thread that wakes when a try finishes (and every 10 s), never holding self.lock
  while it computes damage or submits.
- Status bar: "auto run N: stage 1 d/t done, r running, q queued" (stage 2 likewise; "winner: try K" when done).

### Compute
- Launcher option `--slots N` (default 16); workers = N / 4; the app is restarted for this run with `--slots 32`
  (8 tries at once). Memory per try ~3.4 GB; the 15 GB/slot request is ample.

## Testing
- Unit: damage score (pure columns -> 0, pure noise -> ~1, mixed in between); guard with/without paper try; spot
  store; preview PNG rendering and caching keys; stage-1 variant list (count 61, the odd-rounding and clamping rules,
  all validate, examples above); stage-2 selection on synthetic stats (eligibility, top-4, 2^k combos, invalid combos
  skipped, fewer than 2 fields -> skipped); winner choice; run persistence, interrupted on restart, resume reuses done
  tries; stop rule; endpoints and 400s; launcher --slots dry run (-n 32, --workers 8).
- Live: restart the app at 32 slots, browser-check gallery/top-10 on the existing tries, start the run, confirm the
  status bar and that stage 2 starts by itself.
