# Step 59: hifiem destripe tuning app - design

Date: 2026-11-17. Repo `~/fibsem_hifiem_render`, branch `feat/hifiem-render-steps`. Issue 211 (jrc_euplotes-2).

## Why

On the z 5750-6250 subset, hifiem destripe (step 56, paper settings) removes the thin sharp lines that render destreak
leaves, but leaves broad soft vertical bands, 20-60 px wide, that render destreak removes. The user wants to try
destripe settings interactively, on the same input step 56 uses, before a production run.

## What it is

A web app in one LSF job, built like the step 58 contrast app (`hifiem_render/tune/server.py`): a stdlib
`ThreadingHTTPServer`, one static page, JSON API. New module `hifiem_render/tune/destripe_server.py`, page
`hifiem_render/tune/static/destripe.html`, launcher `scripts/59_hifiem_destripe_tune.sh`.

## Launch

`59_hifiem_destripe_tune.sh <align dir> <source stack> [--compare-stack <stack>] [--hours <h>]`

- Runs on a login node and only submits: `bsub -P $BILL_TO -n 16 -W <hours>:00 -o <align>/hifiem/logs/tune_destripe.%J.out`.
  `DRY_RUN=1` prints the bsub command. Hours is an integer, default 8.
- Checks: `00_config.sh` exists and sets `BILL_TO`; both stacks exist in render-ws (curl).
- The app writes its URL to `<align>/hifiem/tune_destripe_url.txt` and the log, and stops itself 5 minutes before the wall.

## Input

- z: any z of the source stack (`zValues`), default 6000 when present, else the first.
- Raw tile, exactly step 56's input: the source tile spec's `imageUrl` is `<h5>?dataSet=<ds>`; the tile is
  `uint16(32768 - c0)` (cluster check 1 proved RenderTilesClient's SIXTEEN_BIT PNG equals this bit for bit).
  `min_x` from the tile spec mask (`renderws.mask_min_x`). Only stacks with one tile per z are supported; other z values
  return an error.
- Compare tile (optional): the same z from `--compare-stack` (here `v1_acquire_align_destreak`), whose `imageUrl` is a
  PNG file (8-bit for this volume). Shown, profiled and scored; never destriped.

## Settings

- The deband keyword set of `hifiem.DEBAND`: `direction` (fixed "vertical"), `scales` (fixed 6), `adjust_beta` (bool),
  `details` {start, end, middle, mul, len}, and a 6-entry `destripe` list, each {method "predict", bands_len, mask_len,
  max_angle, max_ratio} with `thresh_mul` on entry 1 only.
- Server validation (ValueError -> HTTP 400): bands_len and mask_len odd integers, 3 <= mask_len < bands_len <= 1001;
  max_angle in (0, 45]; max_ratio in (0, 1]; thresh_mul in (0, 10]; details start/end/middle in (0, 10], mul in
  (0, 100], len odd integer in [3, 1001]. Unknown keys rejected.
- Page: a 6-row table (one row per scale), scales 5-6 highlighted as the broad-band scales; `details` and
  `adjust_beta` in a collapsed "advanced" block; Reset fills the paper values (`DEBAND`), Load-saved fills the saved file.

## Tries

- A try = (z, settings). POST `/api/try` validates, assigns the next id, records it as queued, returns the id.
- Up to 4 tries run at once in a `ProcessPoolExecutor(max_workers=4)` with the `spawn` start method (the HTTP server is
  threaded). The worker reads the raw tile itself, runs `destripe.destripe_tile(arr, min_x, settings)` and writes the
  result and its stats.
- Storage, so history survives an app restart: `<align>/hifiem/tune_destripe/<stack>/try_<NNNN>/` with `settings.json`
  (z, settings, submitted, status), `result.npy` (uint16 tile) and `stats.json` (seconds, scores, profiles). On start
  the app loads every finished try; tries left queued/running by a dead app are marked `lost`.
- GET `/api/tries` lists every try: id, z, status (queued, running, done, error, lost), seconds, scores, a short
  settings diff against the paper values, and the error text for failed tries.
- The same z and settings as an existing done try returns that try instead of running again.

## Views

- GET `/api/overview?z=` - the raw tile downsampled 8x as PNG, for clicking a crop. Display range: raw p0.1-p99.9 of
  valid columns (x >= min_x).
- POST `/api/crop` {z, x0, y0, size, a, b} - 8-bit PNG crops (size <= 2048) of: raw; try `a`; `b` (a try id or
  "compare"); `removed` = raw - try `a` as float, shown with a symmetric range of its p99.5 of |value|. Raw and tries
  share the raw display range; compare uses its own p0.1-p99.9.
- Column profiles in each try's stats and for raw/compare: the column mean over valid columns, and its broad part
  (running mean, 51 px) - the broad bands - downsampled to <= 2048 points. The page plots raw, compare and the two
  selected tries.
- Scores: the masked stripe score used in the review, stripe = RMS(column profile - 51-px running mean) / (p99 - p1),
  over x >= min_x, plus a broad-band score = RMS(51-px running mean - 501-px running mean) / (p99 - p1). Both shown
  x 1e-3, for raw, compare and every try.

## Save

- POST `/api/save` {id} writes that try's settings to `<align>/hifiem/deband_<source stack>.json` and a dated copy
  `deband_<source stack>.<YYYYmmdd_HHMMSS>.json`, each written to a temp file and renamed (atomic). The file holds
  exactly the deband keyword set, so `56_hifiem_destripe_tiles.sh --deband-json <file>` uses it unchanged; the try id, z
  and scores go in a sibling `deband_<source stack>.meta.json`.
- POST `/api/stop` stops the app.

## Errors

- Bad request values -> 400 with the message; anything else -> 500 with repr; the page shows both in its status
  banner. A failed try shows status `error` with the message and does not block other tries.

## Testing

- Unit tests with a synthetic stack: a fake render-ws (monkeypatched `renderws` functions) and a small raw tile (H5,
  e.g. 256 x 512) with synthetic vertical stripes, plus a small compare PNG; small deband settings (scales 2,
  short bands) so tries finish in seconds.
- Cover: settings validation (each rule, unknown keys); tile = 32768 - c0; try lifecycle (queued -> done; dedup;
  error try; history reload, lost marking); crop panes and removed image; profiles and scores (a synthetic broad band
  raises the broad score); save writes the deband set and is loadable by `tiles.main`'s `json.load`; atomic write; all
  endpoints through the HTTP server; launcher `DRY_RUN=1` output (bsub flags, -P, -W, -o).
- Cluster equivalence check (before handing the app over): a try with the paper settings at z 6000 equals, bit for
  bit, the destriped PNG step 56 wrote for that tile in the `..._16bit_hifiem_z5750_6250` stack.

## Out of scope

Running hifiem on the render destreak tile; starting step 56 runs from the page; stacks with several tiles per z.
