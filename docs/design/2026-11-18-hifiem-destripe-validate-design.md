# Step 59 tuner: validate the winner on more sections

Date: 2026-11-18. User request: "once the winner is found test it in multiple sections in the stack to check for
adverse effects". Answer: 12 sections across the production range. Applies to both automatic run modes (search and
staged); extends `2026-11-18-hifiem-destripe-search-design.md`.

## Stage
- When a run would become done with a winner, it enters state `validate` instead. Sections: 12 evenly spaced over
  the validation range (default the production range 4243-8460, server options `--validate-z-min/--validate-z-max`;
  clamped to the stack's z range). A section within 60 of a tuning section moves 70 up, or 70 down past the end.
  Each section snaps to the nearest stack z with one tile.
- At each section the paper settings and the winner settings are submitted (dedup reuses existing tries). 24 tries, not
  counted in the search 600 cap.
- Per-section verdict, using damage v2 and the same guard:
  - `fail`: the winner fails the guard against the paper try at that section (damage > 1.5 x paper damage).
  - `worse`: guard passes, but the winner's broad or stripe is higher than the paper's at that section.
  - `ok`: otherwise.
  - `error`: a try ended in error or lost (it is resumed like other tries).
- The run becomes `done` when every validation try is finished. The summary has the counts per verdict, the mean broad
  and stripe gains over the validation sections, and the worst section by broad gain. With any `fail` or `worse`
  section the run notes "winner has adverse effects on N sections" and the proposals panel marks the winner with a
  warning. Nothing is re-ranked automatically.
- Stop, resume and interrupted-on-restart work as for the other states. The status line reads
  "auto run N: validating d/24".

## Page
- A "Validation" table in the run panel: z, paper broad/stripe/damage, winner broad/stripe/damage, gain %, verdict
  (`fail` red, `worse` amber), and a "show" button that loads that z with A = winner try and B = paper try.
- Each validation try gets the normal gallery card (the gallery z filter lists the validation sections).

## API
- `GET /api/autoruns` adds `validation`: {zs, rows: [{z, paper_try, winner_try, paper: {broad, stripe, damage},
  winner: {...}, gain_broad, gain_stripe, verdict}], counts, summary}.

## Testing
- Unit: section choice (spacing, avoiding tuning sections, end handling, snapping, clamping), verdict rules
  (fail / worse / ok / error), the summary and note, state transitions search/staged -> validate -> done, resume in
  validate.
- Server: a run on the synthetic fixture goes through validate to done; status line; page static check.
