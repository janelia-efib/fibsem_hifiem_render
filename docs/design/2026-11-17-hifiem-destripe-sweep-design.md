# Step 59 tuner: settings sweeps - design

Date: 2026-11-17. Approved by the user in chat (questions 1-4 and the design). Extends the step 59 destripe tuning app
(`docs/design/2026-11-17-hifiem-destripe-tuner-design.md`); everything there still holds.

## Why

The user wants to try a range of destripe settings automatically instead of one try at a time, to find settings that
remove the broad bands hifiem leaves.

## Sweep definition

- A sweep = base settings (the form's current values) + one or more swept fields + mode + sections + optional name.
- A swept field is one settings cell, addressed by a path string: `destripe.<i>.<key>` (i = 0..5 is scale i+1; key one
  of bands_len, mask_len, max_angle, max_ratio, and thresh_mul for i = 0 only), `details.<key>` (start, end, middle,
  mul, len) or `adjust_beta`. Its values come from a text the user types: a comma list (`251, 301, 401`) or a range
  `start:stop:step` (inclusive of stop when it lands on it, e.g. `201:501:100` = 201, 301, 401, 501); `true`/`false` for
  adjust_beta. Integers stay integers.
- Modes: `grid` (every combination; count = product of list lengths) and `together` (all lists must have the same
  length n; combination k takes the k-th value of every list; count = n).
- Sections: the loaded z, plus an optional list of extra z values; every combination runs on every section.
- Every combination is the base settings with the swept cells replaced, then passed through
  `destripe_core.validate_settings`. If any combination fails, the whole sweep is rejected (HTTP 400) with a message
  naming the first failing combination and the rule. Duplicate combinations are run once.
- Cap: at most 64 tries per sweep (combinations x sections); more is rejected with the count in the message.
- Each (z, settings) goes through the existing `Session.submit` path, so an existing queued/running/done try with the
  same z and settings is reused, not rerun, and every try stays bit-identical to step 56.

## Presets (fill the picker; the user may edit before starting; values derived from the paper settings)

- coarse bands_len: together; scales 4-6 bands_len x1, x1.5, x2, x3, rounded to the nearest odd integer and capped at
  1001: scale 4 = 201, 301, 401, 601; scale 5 = 251, 377, 501, 753; scale 6 = 301, 451, 601, 903.
- coarse mask_len: together; scales 5-6 mask_len x0.5, x1, x1.5, x2 (odd): scale 5 = 21, 43, 65, 87; scale 6 = 37, 75,
  113, 151.
- coarse max_ratio: together; scales 5-6 max_ratio 0.15, 0.3, 0.5, 0.8.
- coarse max_angle: together; scales 5-6 max_angle 2.4, 4.8, 9.6.

## Server

- `POST /api/sweep` {name?, base, fields: [{path, values: [..]}], mode, zs: [..]} -> {id, tries: [ids], reused: k}.
  Values arrive already parsed (the page parses the text; the server re-validates types through validate_settings and
  rejects unknown paths).
- `GET /api/sweeps` -> {"sweeps": [{id, name, created, mode, fields, zs, stopped, tries: [{id, z, values: [...], status,
  stripe, broad, seconds}]}]}, newest first; `values` are this try's swept values in field order.
- `POST /api/sweep/stop` {id} -> {cancelled: [ids]}: tries of that sweep still queued (not yet running) are cancelled
  (their executor future cancelled) and get status `cancelled` with a "finished" time; running tries finish normally.
  A cancelled try is not reused by later submits (dedup only reuses queued/running/done).
- Sweeps are stored as `<store>/sweep_<NNNN>.json` (atomic writes) and listed on restart. Tries keep their own folders;
  a try may belong to several sweeps.

## Page

- Sweep panel in the left column under the settings table: preset select; field rows (a select of every settings cell,
  a values text box, a remove button; "add field"); mode switch (all combinations / together); "also on z" text box;
  a live line with the try count and time estimate (tries / workers x median finished-try seconds, default 200 s) or the
  parse/validation problem; "Start sweep". The server's 400 message is shown in the banner.
- Results: one block per sweep, newest first: title (name or "sweep N"), mode, fields; a "Stop sweep" button while any
  of its tries is queued; a sortable table (swept values, z, status, stripe, broad, seconds), best broad score per z
  highlighted; clicking a done row loads that z if needed and sets the try as A; a small canvas chart of broad and
  stripe vs combination index, one line per z, x labels from the swept values.
- The status bar adds one line per active sweep: "sweep N: d/t done, r running, q queued".

## Testing

- Unit tests: value parsing (lists, ranges, ints vs floats, booleans, bad text), path parsing and unknown paths,
  grid and together counts and contents, unequal lengths in together mode rejected, cap, a failing combination named in
  the error, duplicates, reuse of an existing done try, stop cancels only queued tries and marks them cancelled,
  sweeps persisted and reloaded, `/api/sweeps` shape, HTTP endpoints (400 paths).
- Presets: a test that each preset's values validate against the paper settings.
- Browser check by the controller: a small real sweep (2 values) on the live app.
