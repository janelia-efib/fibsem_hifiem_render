# hifiem stripe removal and contrast as render pipeline steps - design

Date: 2026-11-16. Test volume: jrc_euplotes-2 (recon_fibsem issue 211). Method: Kreinin et al. 2024,
Microsc. Microanal. 30:889-902, code `image-infomatics/hifiem` (checkout `~/fibsem_hifiem`).

## Goal

Add two steps to the FIB-SEM render pipeline:

- **Stripe removal** (`56`): hifiem `deband_v_3_00` applied per tile, producing a derived render stack. It is an
  alternative to render's Fourier destreak (`52`).
- **Contrast** (`57`): intensity mapping, then hifiem `denoise_v_2_10`, then `adjust_histogram_v_3_02` (LCE + GCA),
  applied per section to an exported N5. It produces a new N5 dataset with a scale pyramid.

A tuning web app (`58`) sets the contrast parameters for each volume.

Background-normalization (`correct_section_background`) is not part of this design: its inputs (`info.h5`,
`polymodel.h5`) are fitted to the paper's Microwasp volume and the code that makes them is not published.

## Decisions

| # | Question | Decision |
|---|----------|----------|
| 1 | Where each step operates | Stripe removal per tile (derived stack); contrast per section on the exported N5 |
| 2 | Tile step bit depth | Either, per run: `SIXTEEN_BIT` (from the `51b` 16-bit stack) or `EIGHT_BIT` (aligned stack) |
| 3 | Intensity scale for contrast | One gain/offset per volume, from sampled sections, stored in the run config |
| 4 | Denoise | Inside the contrast step, on by default, `--no-denoise` to switch off |
| 5 | How tiles are produced | Reuse `52`'s render pass (`RenderTilesClient --hackStack`, no filter), then a Python pass on the PNGs |
| 6 | Contrast output dtype | Either, per run: `--bits 8` (default) or `--bits 16` |
| 7 | Where the code lives | New repo `~/fibsem_hifiem_render` first; upstream to `EM_recon_pipeline` after the issue 211 test |
| 8 | Relation to `52` | Separate branch beside `52`: one or the other per run, same position (before `53`) |
| 9 | Relation to `55` normalize | Independent: reads any explicit export (review or not, or a `_norm-layer` output) |
| 10 | Cluster execution | One Dask application per stage, not Spark |
| 11 | Dask workers | `ClusterWrap.clusters.janelia_lsf_cluster`, billed to `BILL_TO` from the volume's `00_config.sh` |
| 12 | Parameter choice | Tuned C as default; tuning app to set values per volume |
| 13 | First success criterion | z 5750-6250 end to end, reviewed, before the full volume |
| 14 | Tuning app compute | Live app inside one LSF job; nothing runs on c13u01 or a login node |

## Scope

In scope: the prototype repo, the three stage scripts, unit tests, and the z 5750-6250 test on jrc_euplotes-2.

Out of scope (later, separate work): ATLAS stages and the `destreak: render | hifiem` branch option, the PR to
`JaneliaSciComp/EM_recon_pipeline`, the full-volume run.

The stage scripts take explicit arguments and never prompt, so ATLAS can drive them later.

## Hosts and billing

- c13u01: editing, unit tests on synthetic data, ssh submission. No processing of volume data.
- Login nodes: submission only (`ssh login1 'bash -l -c "cd <dir> && bsub ... < /dev/null"'`). Never compute, never run
  a server or a Dask scheduler there.
- Compute nodes: every driver, Dask scheduler, Dask worker and the tuning server.
- Every LSF job (drivers, workers, the tuning job) uses `-P $BILL_TO` read from `<align dir>/00_config.sh`,
  an explicit `-W`, and `-o <log>` (never `-oo`). Rules: `~/fibsem_skills/LSF_CLUSTER_RULES.md`.

## Repository layout

```
~/fibsem_hifiem_render/
  environment.yml      fibsem_hifiem env additions: dask, distributed, ClusterWrap==1.0.3, tensorstore
  hifiem_render/
    config.py          reads 00_config.sh values: BILL_TO, SERVICE_HOST, RENDER_OWNER/PROJECT, RENDER_NRS_ROOT, N5_PATH
    cluster.py         janelia_lsf_cluster(ncpus=4, max_workers, walltime, project=BILL_TO)
    destripe.py        pure: tile array, mask minX, deband params -> destriped array
    tiles.py           Dask app for step 56B/56C
    mapping.py         volume mapping: sparse block sample -> gain/offset, read/write mapping JSON
    contrast.py        pure: section, valid mask, mapping, params -> uint8/uint16 section
    n5job.py           Dask app for step 57
    tune/              tuning server (stdlib HTTP + JSON endpoints) and one static page
  scripts/
    56_hifiem_destripe_tiles.sh
    57_hifiem_contrast_n5.sh
    58_hifiem_tune.sh
  tests/
```

hifiem itself is imported from `~/fibsem_hifiem/python` and is not modified. Python runs with `PYTHONNOUSERSITE=1`.

## Pipeline position

```
51b 16-bit stack --+
                   +-- 56 hifiem destripe  (or 52 render destreak) --> 53 --> 54 --> 45f export --> 57 hifiem contrast
aligned 8-bit -----+                                                                                  -> <export>_hifiem
```

## Step 56: stripe removal (`56_hifiem_destripe_tiles.sh`)

render-ws stack names (output and source) may only contain alphanumeric or underscore `_` characters and may not contain consecutive underscores; `56` rejects other names (e.g. `z5750-6250`) before submitting anything.

Arguments: align dir, source stack, render type (`SIXTEEN_BIT` | `EIGHT_BIT`), min z, max z, output stack
(default `<source>_hifiem`), optional deband JSON (default: the paper's 6-scale table, as in
`~/fibsem_hifiem/local/issue211_full_correction.py` `DEBAND`), max workers.

### 56A render pass

`gen_batched_run_lsf.sh` with `org.janelia.render.client.tile.RenderTilesClient`, the same flags as `52`
(`--excludeMask --excludeAllTransforms --format png --hackStack <output stack> --renderType <type>`), except:

- no `--filterListPath`;
- root directory `${RENDER_NRS_ROOT}/tiles_hifiem/`;
- no `POST_CHECK_COMMAND`, so the output stack stays LOADING;
- the z values are limited to [min z, max z].

`gen_batched_run_lsf.sh` always runs `run_array_ws_client_lsf.sh <java class>` per batch, so the Python pass cannot run
inside the same batch jobs; it runs after them (56B).

PNG domain as written by render: 16-bit holds `32768 - raw c0` (render's `SIXTEEN_BIT` conversion, verified on z=6000
on 2026-11-17). That is one count above the `32767 - raw c0` used in the issue 211 reference runs. The volume mapping
absorbs the constant offset, and tuned C carried over through input units moves by 1 count. 8-bit has
production's inverted polarity. The destripe pass works on the PNG values directly in both cases.

### 56B destripe pass

One Dask driver job, submitted with `bsub -w "ended(<job id>)"`, where the job id is that of the render check_logs job (the last `Job <N> is submitted` line of `bsub-array.sh`; a job-name dependency was not honoured in the first live run), workers from `cluster.py`
(4 slots each). The driver lists the output stack's tile specs for [min z, max z] from render-ws and runs one task
per tile:

1. Read the PNG. If it carries the PNG text chunk `hifiem_destripe=<code version>`, skip it.
2. Read `minX` from the tile's `maskUrl` (100 on jrc_euplotes-2). Run `deband_v_3_00` on columns `x >= minX` in
   float32; columns `x < minX` are left as they are.
3. Round, clip to the PNG dtype range, write with the text chunk to a temporary name in the same directory, and rename
   it over the original.

Reruns skip tagged tiles. A tile that render rewrote has no tag and is destriped once.

### 56C finish

When every tile spec of the output stack in [min z, max z] points to a tagged PNG, set the stack COMPLETE through
render-ws and write `report.json` in the run folder: per-tile timings, and a column-profile stripe score
(RMS of the column mean minus its 51-px running mean, as in `issue211_tune_contrast.py`) before and after for every
50th tile. If any tile failed or is untagged, the stack stays LOADING and the report lists those tiles.

Cost estimate: about 200 s on 4 slots per tile; about 110 slot-hours for 501 sections, about 1,900 for the volume.

## Step 57: contrast (`57_hifiem_contrast_n5.sh`)

Arguments: align dir, input N5 dataset (path under `N5_PATH`, s0 is read), parameter JSON
(default `<align dir>/hifiem/params_<dataset>.json`), `--bits 8|16` and `--denoise`/`--no-denoise` (default: the
`bits`/`denoise` that step 58 saved in the parameter JSON, else 8-bit with denoise on; revision 2026-11-19), max
workers, output dataset (default `<input>_hifiem`). The output may not be the input, and `--resume` only continues a
hifiem output (one with `.hifiem_done/job.json` whose settings match).

One Dask driver job (`-P $BILL_TO`), workers 4 slots each (about 60 GB).

### Valid mask

Fill pixels outside the rendered tile footprint are excluded from the statistics, from denoise and the LCE local mean
(through `adjust_histogram_v_3_02`'s `bwmask`), and from the output, where they stay 0.

- 16-bit input: valid = value > 0. Data never reaches 0 (domain `32768 - raw`, about 23,000-40,000 on this volume).
- 8-bit input: 0 can be fill or clipped data. Only 0-valued pixels connected to the section border are fill.

### Volume mapping (`mapping.py`)

One affine map for the whole volume, taking the pooled 5th/95th percentiles of the valid input onto the Microwasp
reference used on z=6000 (25714.7 / 31545.4, background-corrected Microwasp section 05600). Sample: every 4th
128 x 128 block in x and y, in 20 slabs spread evenly in z (about 1/16 of each slab is read). Result
(`gain`, `offset`, sample description, percentiles) is written to `<align dir>/hifiem/mapping_<dataset>.json` and reused
by the tuning app and by later runs on the same dataset.

### Parameter units

- Denoise parameters: fixed, in Microwasp units (the reason the mapping exists), except the two band offsets
  (`denoise_offset_fine`, `denoise_offset_next`; paper values -1.123 / 4.394). They are tunable, saved in the parameter
  JSON, and used by step 57. A parameter file without them gives the paper values, so older files give identical output.
- Contrast `mean` and `hp_sigma`: stored in mapped units in the parameter JSON, together with their input-unit
  equivalents for reading (`input = (mapped - offset) / gain`, `width = hp_sigma / gain`).
- Default for a new dataset: tuned C carried over through its input-unit equivalents. On jrc_euplotes-2 z=6000,
  tuned C (mean 27500, hp_sigma 3000, gain 2.9753955, offset -80487.8) is centre 36294 / width 1008 in the 16-bit
  domain (raw c0 -3527 / 1008 counts). The new volume mapping converts these back to mapped units. For 8-bit input the
  tuning app sets the values.
- Other contrast parameters: as in the paper notebook (`smoothing 501, sigma 2000, offset -2000, ratio 2,
  minmax_size 5, clip [-0.8, 0.8], redistribute leftmost`).

### Work unit

One task = one z-slab of 64 sections, aligned to the N5 block depth (128 x 128 x 64), so no two tasks write the same
chunk. Per section:

1. Crop to the valid bounding box (no margin: everything outside it is fill; revision 2026-11-19).
2. `x = gain * input + offset` (float32).
3. `denoise_v_2_10` (notebook parameters), unless `--no-denoise`.
4. `adjust_histogram_v_3_02` with the parameter JSON and the valid mask; `drange/dtype` from `--bits`.
5. Clip valid pixels to `1 .. max` so 0 still means fill; fill stays 0.

The slab is written to s0 of the output with tensorstore (N5, gzip, the input's block size). Memory: about 15 GB
uint16 input slab + 7 GB output + about 7 GB peak per section. Time: about 1.5-2 h per slab, inside the 3:59 worker
walltime. A finished slab writes `<output>/.hifiem_done/slab_<k>.json`; reruns skip finished slabs.

### Pyramid and attributes

After all s0 slabs are done, s1 ... are built with the input's downsampling factors and block size, read from the input
dataset's attributes (`scales`: 2,2,2 for a full export, 2,2,1 for a review export), averaging valid pixels only.
All input attributes are copied (`pixelResolution`, `ordering`, `scales`, `axes`, `units`, `translate`, and the
per-scale `dataType`/`blockSize`/`compression` with the output dtype), and a `hifiem` attribute is added: input dataset,
mapping, parameters, `--bits`, denoise on/off, code version, run timestamp.

Cost estimate: about 630 slot-hours for the volume, about 40 for 501 sections (8 slabs, about 2 h wall).

## Step 58: tuning app (`58_hifiem_tune.sh`)

`58_hifiem_tune.sh <align dir> <N5 dataset> [--compare <dataset>] [--hours 8]` submits one LSF job
(`-P $BILL_TO -n 8 -W <hours> -o <log>`). On the compute node it:

1. Loads or computes the volume mapping (`mapping.py`, the same file `57` uses).
2. Starts the server on a free port bound to 0.0.0.0 and writes
   `http://<node>.int.janelia.org:<port>/` to the job log and `<align dir>/hifiem/tune_url.txt`.

Page:

- z slider; downsampled overview of the section; click to place a 2048 x 2048 crop; up to 4 named crops.
- Controls: contrast mean and hp_sigma (mapped and input units), LCE ratio, sigma, offset, smoothing; denoise on/off;
  output 8 / 16 bit; denoise strength (fine-band and next-band offset, with a paper-defaults reset; changing them
  re-runs denoise).
- Panels: input on a fixed display range, hifiem result, and the `--compare` dataset at the same crop if given, each
  with its histogram and display range.
- Compute: the server reads the crop with a 512 px margin and calls `contrast.py`, the same code `57` runs. The
  denoised crop is cached per (z, crop, denoise, offsets), so contrast changes rerun only LCE/GCA.
- Save: writes `<align dir>/hifiem/params_<dataset>.json` and a timestamped copy. Stop: ends the job.

No authentication; reachable on the Janelia network only; reads only the given datasets; writes only into
`<align dir>/hifiem/`.

## Error handling

- Stage scripts check their inputs before submitting: stack exists and its state, dataset exists and has s0
  attributes, `00_config.sh` defines `BILL_TO`, output stack/dataset does not already exist unless `--resume`.
- 56: failed tiles leave the stack LOADING and are listed in `report.json`; a rerun with `--resume` processes only
  untagged tiles. The tag is the code version plus a hash of the deband settings: a tile tagged with other settings
  is a problem (`settings_differ`) and is never destriped again; the bare version tag of earlier runs counts as the
  paper settings. Only PNGs under `${RENDER_NRS_ROOT}/tiles_hifiem/` are ever written; any other tile path is a
  problem (`foreign_path`). Revision 2026-11-19.
- 57: a failed slab has no done marker; a rerun with `--resume` processes only missing slabs, then the pyramid.
- Worker loss at walltime: Dask reschedules the task; slab and tile writes are atomic (temporary name, then rename for
  PNGs; done marker written only after the slab write returns for N5).

## Testing

### Unit tests (synthetic data, c13u01)

- Valid mask: 16-bit (> 0) and 8-bit (border-connected zeros only).
- Mapping arithmetic and the mapped/input unit conversion (tuned C round trip on the z=6000 gain/offset).
- Slab partition aligned to block depth, including a z range that does not start on a multiple of 64.
- Pyramid averaging excludes fill; factors 2,2,2 and 2,2,1.
- PNG tag: tagged tiles are skipped, untagged are processed.
- Attribute copy and the `hifiem` block.

### Cluster checks before the subset run (bsub)

1. z=6000: an unfiltered `SIXTEEN_BIT` render PNG of `v1_acquire_align_16bit` equals `32768 - c0` exactly; its
   destripe equals an independent recomputation from that input (`deband_v_3_00` with `DEBAND`, as in
   `issue211_full_correction.py`) bit for bit. The comparison with `hifiem_destripe_inv_uint16.tif` of run
   `run_20261116_140359_full_correction_z6000` (which used `32767 - c0`) is informational only.
2. `contrast.py` on that destriped tile with the reference run's gain/offset injected reproduces the tuned C 16-bit
   final (`run_20261116_163550_..._tunedC`) within 1 level. This checks code equivalence only; the pipeline itself
   uses the volume mapping and the aligned export, so its output is judged by the subset checks below, not per pixel.
3. ClusterWrap smoke test with 2 workers: print `cluster.job_script()` and check `-P $BILL_TO`, `-W`, `-o` (not
   `-oo`) against `LSF_CLUSTER_RULES.md`.

### Subset run (z 5750-6250, both bit depths)

1. `56` on `v1_acquire_align_16bit` (`SIXTEEN_BIT`) -> `v1_acquire_align_16bit_hifiem_z5750_6250`, and on
   `v1_acquire_align` (`EIGHT_BIT`) -> `v1_acquire_align_hifiem_z5750_6250`.
2. `45f` export of each stack without Zcoords (z matches the existing render-destreak export). Check dtype,
   polarity and fill value of the 16-bit export.
3. `58` on each export (compare: `v1_acquire_align_destreak___20261113_043042`), save parameters.
4. `57` on each export.
5. Pass criteria:
   - stripe score on sampled sections lower than on `v1_acquire_align_destreak___20261113_043042`;
   - Neuroglancer xz and yz side by side (left render destreak export, right hifiem) shows no z flicker and no seams at
     slab boundaries (z multiples of 64 from the dataset origin);
   - the pyramid opens in Neuroglancer at every scale.
6. Results, links and job ids in a run folder with `STATUS.md`. The full volume runs only after the user approves.

Subset cost: about 220 slot-hours of destripe (both bit depths) and about 80 of contrast.

## Open items to confirm during implementation

- render-ws `zValues` supports a min/max z filter for the `56A` values URL; otherwise the script writes the z list
  itself.
- `45f` exports a stack that holds only the subset z range without changes (expected: the derived stack contains only
  those sections).
- Compute nodes can reach each other on the ports Dask and the tuning server use (expected, as for `bsub-j`
  Jupyter).
