# Checking a navigation pass against something outside it

A navigation run reports its own confidence, and that number is a statement about
the fit rather than about the answer. A technique that fits two stars tightly
reports a tight sigma whatever it is pointing at, so a pass cannot tell you which
of its confident answers are wrong. Deciding that needs evidence the pass did not
produce, and there are two kinds available.

## Layout

| Module | Role |
| --- | --- |
| `boresight.py` | Where a C-matrix points, the angle between two answers in pixels of the camera that saw them, and that difference resolved onto the camera's axes. No mission constants, no spindoctor imports. |
| `bundle_cassini_fring.py` | The published Cassini F ring bundle read as an independent pointing answer: where its per-frame supplementary files live, what they say, the plate scales of both cameras, and the wide angle frame offset most of its WAC C-matrices were written without. |
| `compare_pointing.py` | Per-frame comparison of a results root against that bundle. |
| `measure_core_radius.py` | Where the ring core lands in a co-rotating mosaic, which needs no external answer at all. |
| `benchmark_truth.py` | The cross-mission benchmark's candidate frames: each frame's true boresight from catalog stars, and what is in its field of view. The star-fix half reads the holdings and the SPICE kernels. |
| `split_frames.py` | Places the candidates in cells, finds the frames that may not be held out, and splits them into held-out, reserve, and tuning; also writes a batch run's image lists and applies the burn rule. |
| `pertech.py` | Scores a run on the benchmark, final answer and every technique, and compares two scorings under the pass rules. |
| `adjudicate.py` | Lets the image stars decide between a run's answer and the benchmark truth when they disagree. |
| `benchmark/` | The committed frame list, its exclusion list, and the record of the seed and parameters that drew it. |
| `tests/` | Unit tests on the arithmetic. No holdings and no SPICE needed. |

## Comparing against an independently navigated answer

The F ring bundle records, beside every reprojected product, the attitude that
project navigated the frame to and how it navigated it. It is an answer rather
than truth, and its own file says which kind: a frame labeled `Stars` was fixed
against a catalog and is worth believing to well under a pixel, while
`Ring and/or Satellite Models` and `Manual` are weaker, so a disagreement with one
of those is a disagreement rather than an error.

```bash
source /seti/newnav/setup.sh
python util/nav_verification/compare_pointing.py \
    --nav-results-root /data/nav-run \
    --observation ISS_006RI_LPHRLFMOV001_PRIME \
    --output /tmp/iss_006ri_verification.json
```

The report gives, per frame, the angle to the bundle's answer in pixels of that
frame (the camera's plate scale times its summing factor) beside the quantities
that might have predicted a bad one -- the reported sigma, the spread between
the techniques that formed the answer, how many star features the models
emitted, and how many features the most confident technique consumed -- and then
lists every frame more than 1 px off. A frame within 1 px agrees, one more than
2 px off is wrong, and one in between is marginal; `--agree-px` and `--wrong-px`
move the two bounds. Those columns are the point: they are what tells you
whether a pass's own numbers separate its good answers from its bad ones, and on
the observations checked so far they do not.

### A difference every frame shares

A C-matrix is an absolute attitude, so a difference between two of them is a
difference in where the camera pointed, whether it varies from frame to frame or
is the same on all of them. Every number the report prints is the difference as
measured, with nothing taken out.

A difference shared by every frame is what a coordinate defect inside one of the
two pipelines looks like, so the report measures it on its own: the median signed
difference over the frames that agree, resolved onto the camera's axes. One over
0.1 px in either axis is called out as a defect.

The F ring bundle showed one. Our attitudes differed from its by `+0.494, +0.491`
px on ISS_006RI and within a hundredth of that on four other observations spanning
the mission. The defect was ours: the star model predicted each star's position
with whole numbers on pixel corners, as the geometry library does, while the star
techniques measured each centroid with whole numbers on pixel centers, as an array
index does, and the offset is the difference of the two. A perfectly pointed frame
came out shifted by half a pixel in each axis, and the attitude written from that
offset was rotated by the same amount. With the star model's positions converted
before the comparison, the shared difference on the same frames is `+0.005,
-0.013` px and the scatter about it is unchanged.

### The bundle's wide angle frames

As published, the F ring bundle's WAC frames differ from ours by a shared
`-0.686, -0.433` WAC px on the frames it navigated on stars, while its NAC frames
agree. Most of its WAC C-matrices are not in the frame the standard Cassini kernels
define, and the reader puts the difference back before anything is compared. The cause
is filed against the bundle as
[rfrenchseti/f-ring#14](https://github.com/rfrenchseti/f-ring/issues/14).

From 2017 until early 2025 the rms-oops geometry library defined the WAC frame of an observation
it read as the SPICE WAC frame rotated by `(-7, +4.4)` NAC pixels, an offset of the WAC
relative to the NAC that its documentation says was determined from star positions.
Commit `08066b302a` (2024-03-04) turned off one default for it and commit `c725d6fc24`
(2025-02-20, first released in v0.1.1) the other, and the library this pipeline uses has
no such rotation. Most of the bundle's navigation offsets were measured in the rotated
frame, but its WAC C-matrices were written from the frame without the rotation.

The rotation predicts the difference. Leaving it out puts the boresight `-0.699,
-0.440` WAC px from where the rotated frame has it, along the camera axes. With the
rotation restored, the shared difference on the star-navigated WAC frames of the full F
ring run is `+0.003, +0.001` px, as small as on the NAC frames. The image stars favor
the restored matrices over the published ones. On 30 star-rich WAC frames the star
centroids sit a median 0.14 px from where our C-matrices put the catalog stars, 0.91 px
from where the published bundle C-matrices put them, and 0.29 px with the rotation
restored to all 30.

The restoration comes from what the old library did, so nothing measured in the
comparison enters it, and the shared difference is still measured and reported
afterwards. The report says how many frames were restored.

A WAC frame whose offset was measured after the library dropped the rotation needs no
restoration, and 21 of them are read as published. Nothing in a supplementary file says
when its offset was measured, so the reader names the 21 images:

- Eleven of the twelve WAC images that entered the f-ring repository's mosaic lists on
  2025-07-27, in f-ring commit `1895396`: ten of the bundle's eleven WAC frames of 2007,
  from the FMONITOR observations of revs 039 to 043, and W1598925706 of 2008. They were
  navigated after the change. The seven of them with usable image stars fit those stars
  a median 0.1 to 0.3 px off as published and 0.7 to 0.9 px off with the rotation
  restored.
- Ten manually navigated frames in the mosaic lists since 2023 whose offsets were
  evidently entered after the change: the nine of ISS_134RI_SPKMVDFHP001_PRIME and
  W1726805460. All 43 manually navigated WAC frames were checked against the image
  stars. Eight of these ten fit them as published, W1656603760 is closer as published
  (0.59 against 1.39 px), and W1656595136 is about half a pixel off either way (0.54
  against 0.49) and is kept with the rest of its observation.

The twelfth image added in 2025, W1555949214, is restored. Its manual offset misses the
image stars by 0.84 px as published, and restoring the rotation brings it to 0.21 px,
which is the same move as correcting that manual offset by hand. Every other WAC frame,
including the other 31 manually navigated ones, is restored. Two of the 43, W1555944144
and W1555949214, are among the twelve added in 2025. A WAC frame that needs the
rotation but quotes only the rounded boresight is not compared, because the rotation
turns the whole attitude.

On the full F ring run this moves the WAC frames as follows:

| WAC frames, 2448 compared | Agree (within 1 px) | Marginal (1 to 2 px) | Wrong (over 2 px) | Shared difference, px |
| --- | --- | --- | --- | --- |
| As published | 1837 | 576 | 35 | `-0.620, -0.444` |
| Offset restored except on the 21 | 2270 | 76 | 102 | `+0.035, -0.034` |

The wrong count rises because the shared difference of about 0.76 px had been hiding
differences of other kinds. 75 of the 102 are the spoke movie ISS_201RI_SPOKEMOV009,
which the bundle navigated on rings and whose frames show too few stars to say which
answer is right. The NAC frames are unchanged.

## The cross-mission benchmark

The benchmark is a fixed set of real frames from every supported camera, each with pointing
fixed on catalog stars by something other than the techniques it judges. It is split once into
a held-out set, a reserve, and a tuning set, and a change to navigation is judged on the
held-out set against `main`. The split is in `benchmark/benchmark_frames.csv`, one row per
frame with its truth as a right ascension and declination, its cell, its side, and why it may
not be held out where that applies. `benchmark/benchmark_split.json` records the seed, every
parameter, and how many frames each cell received.

### Running a scoring

A scoring is a batch run of one side of the split from a worktree frozen at the commit being
judged, followed by `pertech.py score`. Each run gets its own root, named after the branch and
commit.  A second run of the same commit, such as a control, needs a fresh root of its own:
add a suffix to `RUN` (for example `_control`) so that the two runs keep separate results.

```bash
source /seti/newnav/setup.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CODE=/seti/newnav/wt-batch/frozen-main          # a worktree checked out at the commit judged
RUN=/data/nav-benchmark/main_$(git -C $CODE rev-parse --short=8 HEAD)
export PYTHONPATH=$CODE/src:$CODE
python -c 'import spindoctor; print(spindoctor.__file__)'   # must print $CODE/src/...
mkdir -p $RUN/logs
git -C $CODE rev-parse HEAD > $RUN/CODE_COMMIT
/seti/newnav/capped-run.sh python util/nav_verification/split_frames.py parts \
    --frames util/nav_verification/benchmark/benchmark_frames.csv --workers 5 --out-dir $RUN/logs
PIDS=()
for list in $RUN/logs/*_part_*.txt; do
    inst=$(basename $list | cut -d_ -f1); vols=${list/_part_/_vols_}
    [ -s $list ] || continue
    /seti/newnav/capped-run.sh python $CODE/src/spindoctor/cli/sd_offset.py ${inst^^} --nav-results-root $RUN/results \
        --volumes $(cat $vols) --image-file-list $list --no-log-main-to-console \
        > $RUN/logs/$(basename $list .txt).log 2>&1 &
    PIDS+=($!)
done
for pid in "${PIDS[@]}"; do
    wait $pid || { echo "a worker failed; read the logs in $RUN/logs before scoring"; exit 1; }
done
/seti/newnav/capped-run.sh python util/nav_verification/pertech.py score --run-root $RUN \
    --frames util/nav_verification/benchmark/benchmark_frames.csv --label main
```

To score the tuning side, give both `parts` and `score` the argument `--side tuning`, and use a
fresh `RUN` root so that the two sides keep separate results.

Run the workers under `heavy_slot.sh` when other heavy jobs share the machine. `score` writes
`per_frame.csv` (one row per frame and answer: the final answer, then each technique) and
`per_cell_report.txt` (verdict counts per cell, then calibration per confidence tier) into the
run root. A frame the run left no record of is scored as refused. Every held-out scoring is
counted in `/data/nav-benchmark/held_out_scorings.csv` under its `--label`, and a label other
than `main` is refused a third one; score the tuning set (`--side tuning`) for anything more.

The comparison in the layout described above, camera by camera, with the difference every
frame shares, comes from the command below. The two Voyager detectors are reported
separately, each with its own shared difference.

```bash
/seti/newnav/capped-run.sh python util/nav_verification/compare_pointing.py \
    --nav-results-root $RUN/results \
    --truth-csv util/nav_verification/benchmark/benchmark_frames.csv
```

### Comparing two runs

Score `main` twice first: navigation is not bit-for-bit repeatable, and the second run is the
control that says how much churn to expect. Then compare a candidate against the first,
naming the cells the change says it improves:

```bash
/seti/newnav/capped-run.sh python util/nav_verification/adjudicate.py --run-root $CANDIDATE \
    --frames util/nav_verification/benchmark/benchmark_frames.csv \
    --scores $CANDIDATE/per_frame.csv --output $CANDIDATE/adjudication.csv
/seti/newnav/capped-run.sh python util/nav_verification/pertech.py compare \
    --base $MAIN/per_frame.csv --candidate $CANDIDATE/per_frame.csv \
    --control $MAIN2/per_frame.csv --targets 'Cassini NAC:mixed' \
    --truth-wrong $CANDIDATE/adjudication.csv --library-new-failures 0
```

`compare` prints a transition table per cell (base verdict by candidate verdict) and the
outcome of each pass rule, and ends with `PASS: True` or `PASS: False`. `--answer` selects a
technique to compare that technique's own answers instead of the final ones, so a change to
a ring technique is seen even where stars decide the final answer. The adjudication looks for
each predicted star near both answers, and a frame where the stars show the truth to be wrong
leaves both runs.

### Rebuilding the split

The split is drawn once. Rebuild it only to change a parameter the operator has ruled on, and
expect every held-out scoring before it to stop being comparable.

```bash
/seti/newnav/capped-run.sh python util/nav_verification/benchmark_truth.py bundle \
    --run-root /data/fring-bundle-nav/full_2026-10-27 --output bundle.csv
/seti/newnav/capped-run.sh python util/nav_verification/benchmark_truth.py star-fixes --instrument vgiss \
    --records /data/star-limits-130/voyager.jsonl --output voyager.csv --workers 4
/seti/newnav/capped-run.sh python util/nav_verification/split_frames.py exclusions --named FROZEN_PR_TEXT \
    --listed /data/fring-bundle-nav/nav* --output util/nav_verification/benchmark/benchmark_exclusions.csv
/seti/newnav/capped-run.sh python util/nav_verification/split_frames.py build --candidates bundle.csv voyager.csv ... \
    --exclusions util/nav_verification/benchmark/benchmark_exclusions.csv \
    --frames-tsv /data/fring-bundle-nav/full_2026-10-27/frames.tsv \
    --output-dir util/nav_verification/benchmark
```

When a held-out frame has been examined one by one, retire it:

```bash
/seti/newnav/capped-run.sh python util/nav_verification/split_frames.py burn --frames util/nav_verification/benchmark/benchmark_frames.csv \
    --images N1234567890 --seed N --note 'date, reason' \
    --exclusions util/nav_verification/benchmark/benchmark_exclusions.csv
```

This moves the frame's observation to tuning and promotes reserve observations of the same
cell. Adding the frame to the exclusion list keeps a later rebuild from putting its observation
back in the held-out set.

## Measuring the mosaic instead

A mosaic built in a co-rotating frame is built on a model that says where the ring
core is, so the core should land at radius offset zero in every column.

```bash
python util/nav_verification/measure_core_radius.py mosaic.fits
```

A displacement that is the same all the way round is the navigation, the orbit
model, or the epoch being off together. A displacement that steps between adjacent
longitudes is two neighboring frames navigated differently from each other, because
real ring structure varies smoothly with longitude and a pointing error does not.
The step's longitude says which frame to look at, and the check works on
observations nobody else has navigated.

Adjacency is in longitude, not in storage. A sparse mosaic keeps only the longitudes
it holds data for, so two columns side by side in the file can be tens of degrees
apart on the ring -- ISS_241RF has sixteen such gaps, the widest 74.9 degrees -- and
over that distance the ring really does change. Pairs straddling a gap are counted
and reported as gaps, never as steps.

The median filter that removes single-column spikes before the steps are counted
keeps to the same boundary: it runs within each stretch of columns one bin apart, so
a column beside a gap is never smoothed against columns tens of degrees away. On
ISS_241RF that is the difference between 132 reported steps and 146; the fourteen it
adds are real changes at the ends of stretches that the values across the gap had
been averaging away.

## Running the tests

From the repository root, and with `python -m` rather than a bare `pytest`, because
`util` is a directory on the path rather than an installed package:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pytest util/nav_verification/tests -q
```

`pyproject.toml` sets `testpaths = ["tests"]` and `scripts/run-all-checks.sh` lints
and type-checks `src tests`, so nothing under `util/` runs in the gate. Run the
checks by hand when changing this package:

```bash
python -m ruff check util/nav_verification
python -m ruff format --check util/nav_verification
MYPYPATH=src python -m mypy util/nav_verification --explicit-package-bases
```
