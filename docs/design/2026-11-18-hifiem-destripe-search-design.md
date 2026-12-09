# Step 59 tuner: dynamic automatic run (pattern search until convergence)

Date: 2026-11-18. User request: "first explore the neighbourhood of settings starting with the paper settings and then
quickly focus on the settings that improve over the paper and iterate until they converge". Answers: pattern search;
stop at <0.5% gain with the minimum step, 8 rounds or 600 tries; let the running staged run finish, then switch.
Extends `2026-11-18-hifiem-destripe-autorun-design.md` and `2026-11-18-hifiem-destripe-autostart-top10.md`; the staged
mode stays available. Every try still goes through `Session.submit` (dedup, bit-identical to step 56); damage v2 and the
guard (damage <= 1.5 x paper damage at the same z) are unchanged.

## Terms
- Field: one settings cell of the stage-1 plan: per scale bands_len, mask_len, max_angle, max_ratio; scale 1
  thresh_mul; details start, end, middle, mul, len; adjust_beta (boolean, round 0 only).
- Score of a settings set: mean broad over the run's z; eligible when done at every z and passing the guard at every z.
- Gain of B over C: (score C - score B) / score C.
- Step of a field: a direction (up / down) and a factor f > 1 (a value moves to v x f up, v / f down). Lengths are
  rounded to the nearest odd integer (ties up) and clamped as in stage 1 (bands_len in [mask_len + 2, 1001], mask_len in
  [3, bands_len - 2], details len in [3, 1001]); other numbers round to 4 significant digits. A step whose rounded value
  equals the current one, or fails validate_settings, is exhausted for that field.

## Algorithm
- Round 0 (neighbourhood of the paper settings): centre = paper; candidates = the stage-1 variants (same generator,
  61) plus the paper settings. Existing tries are reused (a finished staged run costs nothing).
- After round 0, for each field whose best round-0 variant is eligible with gain > 0 over the centre: direction = that
  variant's direction (adjust_beta: the value itself, never stepped again); initial factor = that variant's ratio to
  the paper value (e.g. 1.6, 2, 1/0.6 = 1.667 for x0.6). Active fields F = those fields.
- Round k >= 1 from centre C with active fields F:
  - candidates: for each f in F, C with f moved one step; plus, when |F| >= 2, C with all those steps applied together
    (skipped if invalid). Each on every z.
  - when every candidate is done (or error/cancelled/lost), take the best eligible candidate B.
    - gain(B, C) >= 0.5%: centre := B; fields whose candidate had gain > 0 stay active with the same factor; other
      fields get their factor shrunk; fields at the minimum that did not gain are dropped.
    - 0 < gain < 0.5%: centre := B; every active field's factor is shrunk; a field already at the minimum is dropped
      unless its own candidate gained >= 0.5%.
    - no eligible candidate with gain > 0: every active field's factor is shrunk; fields already at the minimum are
      dropped.
  - shrink: f := sqrt(f) (1.6 -> 1.265 -> 1.125; 2 -> 1.414 -> 1.189 -> 1.091). Minimum: f <= 1.13 (that step is still
    tried; shrinking a field already at f <= 1.13 drops it).
- Revision 2026-11-18 (direction check, controller ruling after the synthetic demo overshot an off-lattice optimum by
  10%): a field whose factor was shrunk because it did not gain is tried in both directions at the new factor in the
  next round (two single-field candidates; the all-together candidate uses its current direction). If the opposite
  direction gains more, the field's direction flips. A field is dropped only after both directions failed at the
  minimum factor. adjust_beta is not stepped and is unaffected.
- Revision 2026-11-18 (noise floor, user choice): a field counts as gaining only when its gain is >= 0.1%
  (module constant MIN_FIELD_GAIN = 0.001). This applies to activation after round 0 and to every later "candidate
  had gain > 0" test (staying active, the direction check, flips). The centre still moves to the best eligible
  candidate on any gain > 0, and the 0.5% round threshold is unchanged. On the live run this keeps 13 of 31 fields.
- Converged when F is empty. Also stops after 8 search rounds (round 0 not counted) or when the next round would pass 600
  tries in total for the run (counting reused tries once); the record notes which rule stopped it.
- Winner and top ten: as in the top-ten spec, over every distinct settings set the run evaluated on all its z
  (proposals rank 1 = winner).

## Run record and API
- `POST /api/autorun {zs, mode}`: mode "search" (default) or "staged". `GET /api/autoruns` adds for search runs:
  mode, round, centre (settings diff vs paper, score, gain vs paper), active fields with direction and factor, and a
  rounds list (round, centre before, candidates with field/value/try ids/score/gain, chosen, shrunk, dropped).
- Persisted in the same `autorun_NNNN.json` after each round decision and each submit chunk; stop / resume /
  interrupted-on-restart behave as for staged runs (resume re-derives the current round from the record and only
  resubmits missing tries; a decision already recorded is never re-made).
- Status line: "auto run N (search): round r, d/t done, r running, q queued; centre broad X (-Y% vs paper)".
- Launcher: `--autorun` starts mode search; `--autorun-mode staged|search` (default search).
- Page: a mode select in the run panel (search default); for search runs a rounds table (round, centre changes, best
  gain, active fields and factors) and the convergence note.

## Testing
- Unit (pure, in destripe_autorun.py, synthetic score functions): step rounding/clamping/exhaustion; shrink sequence and
  minimum; initial directions/factors from round 0; each decision branch (big gain, small gain, no gain), field drops;
  convergence on a smooth synthetic objective (reaches the known optimum within the caps); round and try caps; guard
  failures never chosen; resume does not re-decide a recorded round.
- Server: a search run on the synthetic fixture with a patched scorer advances rounds by itself and stops converged;
  launcher dry runs for both modes; page controls static check.
- Live: after the current staged run finishes, restart with `--autorun` (search), confirm round 0 reuses all its tries
  and round 1 starts by itself; report the converged top ten.
