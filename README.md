# hifiem_render

Stripe removal, denoising and contrast from hifiem (Kreinin et al. 2024, Microsc. Microanal. 30:889-902,
[image-infomatics/hifiem](https://github.com/image-infomatics/hifiem)) as steps of the Janelia FIB-SEM render
pipeline.

FIB-SEM sections carry vertical stripes from FIB milling (curtaining). Render already removes them with a Fourier
destreak step (`52`). This repo adds hifiem's stripe removal as an alternative to `52`, plus hifiem's denoising and
contrast enhancement, and runs them on the cluster for whole volumes: on render stacks and on their N5 exports.

jrc_euplotes-2 (recon_fibsem #211), all four 16-bit versions of the volume side by side:
[open in Neuroglancer](https://neuroglancer-demo.appspot.com/#!gs://flyem-user-links/short/2026-11-20.221314.856470.json)
(four linked XY panes, z 6015).

![jrc_euplotes-2: aligned, render destreak, hifiem destripe, hifiem destripe + contrast + denoise](docs/images/euplotes2_four_panes_ng.jpg)

*Top left: aligned, uncorrected. Top right: render destreak (`52`). Bottom left: hifiem destripe (`56`). Bottom
right: hifiem destripe, then contrast and denoise (`57`).*

## Steps

| Step | Input | Output | What runs |
|------|-------|--------|-----------|
| `56` destripe | render stack, 8- or 16-bit | derived stack `<stack>_hifiem` | Render's `RenderTilesClient` writes each tile as a PNG and loads the derived stack; a Dask job on LSF workers destripes every PNG with hifiem `deband_v_3_00`; render's `StackClient` then sets the stack COMPLETE |
| `57` contrast | N5 export | N5 dataset `<dataset>_hifiem` with a scale pyramid | One intensity mapping sampled from the volume, then hifiem `denoise_v_2_10` and `adjust_histogram_v_3_02` (local and global contrast), per z slab on Dask workers; 8- or 16-bit output |
| `58` contrast tuning | N5 export | `params_<dataset>.json`, read by `57` | Web app in one LSF job: pick a section and a crop, move the sliders, compare with another dataset |
| `59` destripe tuning | render stack with one tile per section, read from its HDF5 source | `deband_<stack>.json`, read by `56 --deband-json` | Web app in one LSF job: previews, stripe and damage scores, a parameter grid, an automatic search, and a check on validation sections |
| `60` destripe zarr | aligned OME-Zarr v2 (z, y, x), e.g. a SOFIMA export | new zarr with the same shape, chunks, compression, metadata and pyramid | hifiem `deband_v_3_00` on each whole z section, per z slab on Dask workers, with the zero fill masked out and kept at zero |

Without a tuning file, `56` uses the stripe-removal values from the paper's notebook. `57` uses denoising and
contrast settings tuned on jrc_euplotes-2 (setting "C"), converted to the volume's intensity range for 16-bit input,
and saves them as `params_<dataset>.json`.

## How it fits render

- Stack writes go only through render's Java clients (`RenderTilesClient`, `StackClient`), the same way the other
  pipeline steps write. Python only reads from render-ws.
- The stage scripts only submit LSF jobs, so they run from a login node. Every job bills `-P $BILL_TO` from the
  volume's `00_config.sh`, sets a wall time and writes a log.
- The scripts take explicit arguments and never prompt, so a pipeline driver such as ATLAS can call them.
- `56` sits beside render's `52`: a volume uses one or the other, at the same place in the pipeline.

## Safe to rerun

- `56` sets the output stack COMPLETE only when every source tile in the z range is in the output stack and
  destriped, and the run covered all of the output stack's sections. Otherwise it leaves the stack LOADING and lists
  the problem tiles in `report.json`.
- `56 --resume` destripes the tiles not done yet. Each output PNG is tagged with the code version and a hash of the
  stripe-removal settings, so a tile made with other settings is reported and never mixed into the stack. A resume
  does not re-render tiles that the render pass failed to write; those are reported as missing.
- `56` writes only under the volume's `tiles_hifiem` folder.
- `57` and `60` refuse to write over their input, and `--resume` continues only their own output, with the same
  settings. A `60 --z-range` test run can be finished later by a full `--resume` run.
- Each run gets a run folder with logs. The driver writes a `report.json` listing the tiles or slabs done and any
  problems when it finishes; a driver that dies earlier leaves only its log.

## Results on jrc_euplotes-2 (recon_fibsem #211)

16-bit, 6 nm pixels, one tile per section, z 4243 to 8460 (4,218 sections).

- **Step 56, hifiem paper settings, whole range:** 4,218 of 4,218 tiles, no problems. About 2.7 h on 100 Dask
  workers x 4 slots, about $52 of cluster time. On 79 sampled tiles, the median column-stripe score went from 9.16
  to 1.93.
- **Step 57, 16-bit, denoise on,** on the review export: 66 z slabs, 6.7 h, about $51.
- **Tuning (step 59):** four automatic searches removed more short streaks only by strengthening the light halos
  around small dark particles. The paper settings were kept.
- **Compared with render destreak** in the frequency domain, on four sections not used for tuning (z 5000, 6350,
  7200, 8100), in crops with few stripes:
  - render removes 0.62 to 2.44% of the image power, 95 to 97% of it on the stripe axis (0.03 to 0.31% elsewhere);
  - hifiem removes 1.61 to 2.58%, 55 to 65% on the stripe axis (0.91 to 1.34% elsewhere).

  hifiem takes out more real image detail. Render's correction left a full-height smear under one large dark object
  (z 6350). On this volume hifiem did not beat render destreak; which one to use depends on the volume's stripes.

## Requirements

- The Janelia cluster: LSF, render-ws, the render pipeline scripts in `/groups/flyTEM/flyTEM/render/pipeline/bin`,
  and a volume align folder whose `00_config.sh` sets `BILL_TO`, `SERVICE_HOST`, `RENDER_OWNER`, `RENDER_PROJECT`,
  `RENDER_NRS_ROOT` and `N5_PATH`.
- A checkout of [image-infomatics/hifiem](https://github.com/image-infomatics/hifiem) at commit `477efb5`, used
  unmodified. It is not a package; `HIFIEM_PYTHON` points at its `python/` folder.

## Install

```bash
git clone https://github.com/image-infomatics/hifiem && git -C hifiem checkout 477efb5
git clone https://github.com/janelia-efib/fibsem_hifiem_render && cd fibsem_hifiem_render
conda env create -f environment.yml            # the tested versions, env "hifiem_render"
conda run -n hifiem_render pip install --no-deps -e .
export HIFIEM_PYTHON=$PWD/../hifiem/python
export HIFIEM_RENDER_PY=$(conda run -n hifiem_render which python3)   # the interpreter the stage scripts submit
```

`pyproject.toml` lists the Python dependencies with lower bounds; `environment.yml` pins the versions the tests
passed with. `--no-deps` keeps pip from replacing the conda packages.

## Usage

Run the scripts from a login node, with `HIFIEM_PYTHON` and `HIFIEM_RENDER_PY` set (see Install); they only submit
jobs:

```bash
ssh login1 'bash -l -c "cd <align dir> && <repo>/scripts/56_hifiem_destripe_tiles.sh <args> < /dev/null"'
```

```text
56_hifiem_destripe_tiles.sh <align dir> <source stack> <EIGHT_BIT|SIXTEEN_BIT> <min z> <max z>
    [--output-stack <name>] [--deband-json <file>] [--max-workers <n>] [--walltime <H:MM>] [--resume]
57_hifiem_contrast_n5.sh <align dir> <n5 dataset> [--params <file>] [--bits 8|16] [--denoise|--no-denoise]
    [--output <dataset>] [--max-workers <n>] [--walltime <H:MM>] [--ncpus <slots per worker>] [--resume]
58_hifiem_tune.sh <align dir> <n5 dataset> [--compare <dataset>] [--hours <h>]
59_hifiem_destripe_tune.sh <align dir> <source stack> [--compare-stack <stack>] [--hours <h>] [--slots <n>]
    [--autorun [--autorun-mode search|staged]]
60_hifiem_destripe_zarr.sh <input zarr> <output zarr> <bill to> [--z-range <z0:z1>] [--procs <n>]
    [--ncpus <slots per worker>] [--max-workers <n>] [--walltime <H:MM>] [--resume]
```

`DRY_RUN=1` prints the commands instead of submitting them. `--walltime` sets the Dask workers' wall time; the
driver job has 48 h. The tuning apps write their URL to `<align dir>/hifiem/tune_url.txt` and
`tune_destripe_url.txt`.

## Tests

```bash
PYTHONNOUSERSITE=1 python3 -m pytest -m "not network"
```

349 tests on synthetic volumes, offline: render-ws, `bsub` and `bjobs` are replaced by fakes, and the Dask tests
start a small local cluster. One test marked `network` reads the live render-ws (read-only). The tuning pages are
tested through their HTTP API and the served HTML, not in a browser. There is no CI yet.

## Layout

```text
hifiem_render/   pipeline code: tiles (56), n5job and mapping (57), zarrjob (60), render-ws client, Dask cluster, N5 and PNG I/O
hifiem_render/tune/   the two tuning web apps (58, 59) and the automatic destripe search
scripts/         the five stage scripts
tests/           unit and integration tests
docs/design/     design notes for each step and for the tuning app
```

## Known limits

This is a working prototype, used end to end on one volume. Known gaps, from a code review:

- The tuning apps (`58`, `59`) have no login or token: anyone who can reach the compute node's port can view the
  previews, change the saved settings or stop the app. Use them only on the internal network, for the length of a
  tuning session.
- A resume checks the processing settings, but not the code version or the upstream hifiem commit that made the
  earlier output, and jobs run whatever code the interpreter imports when they start.
- The tuning apps and the parameter loader check settings unevenly (NaN or a negative smoothing is accepted), and the
  servers limit neither request size nor how many tries can be queued.
- The scripts pass paths through a shell command string, so paths with spaces or shell characters break them. The
  N5 helpers do not reject `..` in dataset paths.
- Two N5 datasets whose names differ only in `/` versus `__` share one mapping and parameter file, and a saved
  mapping is reused without checking that it came from the same N5 container.
- `56` writes a `report.json` that says complete just before the Java call that sets COMPLETE, so a failed call
  leaves a report that says complete. A driver that dies or reaches its wall time leaves only its log.
- The tuning apps write some state files in place, so a crash during a write can leave a file that has to be
  deleted before the app starts again.
- Memory is not estimated before submitting: step 57 workers get 15 GB per slot (`--ncpus`), and large sections
  need `--ncpus 12`. The multi-slot tuning jobs do not ask for a single host.
- The contrast preview in `58` uses a 512 px margin, so at very large smoothing it differs from what `57` produces.
  Its compare pane can keep an old image when the new crop is outside the compare dataset.
- Step 59's automatic validation defaults to the jrc_euplotes-2 z range, can pick a section that was also used for
  tuning, and counts a missing damage check as OK.

## Status

Tested end to end on jrc_euplotes-2 (#211). Next: an ATLAS stage, and a pull request into
`JaneliaSciComp/EM_recon_pipeline`.

## License

BSD 3-Clause, see [LICENSE](LICENSE). hifiem itself is Apache-2.0 and is not included in this repo.
