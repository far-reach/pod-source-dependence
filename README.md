# A probability-of-detection curve is only valid for the source it was measured on

Source-dependent detectability of learned crack detectors, measured as
probability of detection (POD).

## The gap

Two communities study the same detectors and never meet.

One reports **probability of detection**. An inspection method is qualified by a
POD curve: the probability of detecting a flaw as a function of its size, with a
conservative a90/95 (the flaw size caught 90% of the time at 95% confidence),
following MIL-HDBK-1823A. Kompanets et al. (2026) brought this to a learned
detector for the first time, for cracks in steel bridges. They fit POD against
crack length on a held-out split of one dataset. They did not test across
bridges, cameras or sites, and said plainly (Section 1) that "the performance of
CV methods for damage detection depends to a large degree on different
inspection conditions."

The other studies **dataset shift**. A large body of work (CrackUDA, the 2025
cross-dataset studies, domain-adaptation methods) shows that crack detectors
trained on one collection degrade on another. All of it measures the drop with
IoU or F1. None of it uses POD.

So the POD work ignores source, and the source work ignores POD. The number an
engineer actually puts in a reliability model, a90/95, has never been measured
across sources for a learned detector. That is the gap.

## The claim (pre-specified)

A POD curve, and its a90/95, measured on the same source the model trained on,
overstates field capability. When the detector meets an unseen acquisition
source, the POD curve shifts right and a90/95 inflates. The in-source number is
optimistic by a factor we report, with disjoint confidence intervals.

We also report the consequence: the expected fraction of total crack length that
goes undetected, in-source versus on an unseen source.

## The method

**Sources.** CrackSeg9k aggregates several public crack segmentation datasets.
Each constituent dataset is one acquisition source. We rotate leave-one-source-out.

**Two conditions per source S.**
- `in_source`: S is in training; POD measured on a held-out split within S. Optimistic.
- `held_out`: S excluded from training (leave-S-out model); POD measured on S. Field-like.

**Size, for free.** Every ground-truth crack instance gets a size from its mask:
length (8-connected skeleton path length, primary) and width (median of twice
the distance transform along the skeleton, secondary, reported only on sources
whose masks show real width variation). No crack is measured by hand. Sizes are
in each source's resized pixels; nothing is converted to mm and no absolute size
is compared between sources.

**Within-source comparison.** For each source S, the in-source model and the
leave-S-out model are scored on the same test images of S, so annotation style,
resizing and pixel units are identical in both conditions and cancel.

**Hit/miss.** A crack instance is detected when the predicted mask covers at
least `tau` of its pixels (recall-based). Two values, tau = 0.5 and tau = 0.25,
were fixed in the protocol before any model was trained; both are reported for
every source as standard output.

**Headline: missed crack length.** The fraction of total crack length in
cracks the model misses, for both models on the same cracks, with their ratio
and their absolute difference. Both carry a paired bootstrap interval that
resamples parent photographs (cracks from one photograph are correlated). The
absolute difference is the primary number for every source and tau. The ratio
is reported next to its in-source baseline but no claim rests on it: its
denominator is the in-source missed length, so it moves with that baseline
(near zero it explodes, near one it is squeezed toward 1) even when the
absolute damage stays the same.

**Threshold-free view: coverage.** For each crack, coverage = covered ground-
truth pixels / ground-truth pixels, with no threshold. We report its
distribution in both conditions, mean coverage by crack-size bin (bins are
quantiles within each source), and missed crack length as a continuous function
of tau, from which any threshold's result can be read.

**POD fit.** Logistic GLM of hit/miss on ln(size), MIL-HDBK-1823 hit/miss
convention, giving a50, a90 and a90/95 (size where the one-sided 95% lower bound
of the curve reaches 0.90). a90 and a90/95 are quoted only where the fitted curve
reaches 0.90 inside the observed size range; otherwise the cell is labelled "not
reached" and no number is given, since any value would be an extrapolation.

**What changed after the first results.** The protocol as first written made
the a90 comparison (in-source a90 interval entirely below the held-out
interval) the headline test. On the first trained pair the held-out POD curve
never reached 0.90 within the observed crack sizes, so a90 inflation was
undefined for most sources. The missed crack length became the headline and
the coverage view was added after that point. The two tau values, the splits,
the seeds and the training recipe were fixed before any model was trained.

## Run matrix

| axis | values |
| --- | --- |
| source | 7 test sources, leave-one-out: Crack500, DeepCrack, Masonry, GAPS384, Ceramic, Volker, CFD (CrackTree200, Rissbilder and SDNET2018 are training only) |
| condition | in_source (all_sources model), held_out (leave_out_S model), scored on the same test images |
| architecture | U-Net with a ResNet-34 encoder |
| seed | 5 (20261126 to 20261130) |
| tau | 0.5 and 0.25 |
| piece joining | link radius 3 (primary) and 0 (sensitivity) |

That is 8 trained models per seed (all_sources plus 7 leave-one-out) and 40 in
total. Further architectures are possible future work and are not part of the
reported results.

## Reproducing the reported numbers

`DATA` is the extracted CrackSeg9k folder, `RUNS` the training output folder,
`OUT` a results folder. Images are never redistributed; everything below is
rebuilt from the public CrackSeg9k release.

```
python src/sources.py --data-root DATA --out index/sources.csv
python src/splits.py --sources index/sources.csv --out splits

# 40 models: all_sources and leave_out_<S> for the 7 test sources, seeds 20261126..20261130
python src/seg_train.py --split splits/<split>.json --data-root DATA --out RUNS \
    --seed <seed> --epochs 40 --batch-size 16 --workers 4

python src/run_pod.py --runs RUNS --data-root DATA --out OUT/r3 --link-radius 3 --final --expect-seeds 5
python src/run_pod.py --runs RUNS --data-root DATA --out OUT/r0 --link-radius 0 --final --expect-seeds 5
python src/plot_coverage.py --res OUT/r3
python src/compare_iou.py --runs RUNS --data-root DATA --out OUT/iou.csv
python src/transfer_correlation.py --iou OUT/iou.csv --res OUT/r3 --out OUT/correlation
python src/error_location.py --runs RUNS --data-root DATA --out OUT/error_location
python src/width_bias.py --runs RUNS --data-root DATA --out OUT/width
python src/min_area_count.py --data-root DATA --out OUT/min_area_count.csv

# tables and figures of the paper, from the result files above
python src/paper_tables.py --results OUT/r3 --iou OUT/iou.csv --width OUT/width \
    --corr OUT/correlation/transfer_correlation.csv --sources index/sources.csv --out OUT/tables
python src/paper_figures.py --results OUT/r3 --width OUT/width --out OUT/figures
```

## Released results

`paper_results/` holds every result file the paper reports, so the numbers can be
checked without retraining:

| folder or file | content |
| --- | --- |
| `final/r3`, `final/r0` | per-crack hit tables (`targets.csv`), within-source shift per seed and source, seed summaries, coverage, for both tau values; joining radius 3 (primary) and 0 (sensitivity) |
| `iou.csv` | pixel IoU, precision and recall, in-source and held-out |
| `correlation/` | in-source performance against loss on transfer, and the separation check |
| `error_location/` | location of false-positive and false-negative pixels |
| `width/` | width of the predicted mask, held-out over in-source, per crack and summarised |
| `min_area_count.csv` | ground-truth components removed by the minimum-area rule |
| `runs/` | for each of the 40 models: training manifest (split hash, settings, versions), training history and test IoU |
| `tables/`, `figures/` | the paper's tables as CSV and Markdown, and the input hashes of tables and figures |

The binarised test-set predictions of all 40 models (9,710 PNG masks, one folder
per model) are attached to the release as an archive. They are model output only:
single-channel, values 0 and 255. No CrackSeg9k image or annotation is included in
this repository or its releases; the trained weights are not released.

## Licence

Code: MIT (see `LICENSE`). Result files and predicted masks: CC BY 4.0.
CrackSeg9k is not redistributed and remains under its own terms.

## What this is not

It does not claim to be the first POD for a learned detector; Kompanets et al.
did that for steel. It claims the source-dependence of that POD, in concrete,
with crack length as the size variable, which is open. It runs on public data and needs
no field test. Width from a mask carries pixel-resolution error, which is
reported, not hidden. The split is honest by construction: a held-out source
shares no image, and no crack, with training.

## Code

| file | role |
| --- | --- |
| `src/width.py` | per-crack width and length from a mask |
| `src/score.py` | per-crack hit/miss from a predicted mask |
| `src/pod.py` | logistic POD fit, a50/a90/a90_95, group-level bootstrap (parent photographs in this study) |
| `src/experiment.py` | build targets, within-source shift (missed length ratio and difference), tau re-application, coverage view |
| `src/run_pod.py` | finished runs to POD tables, both tau values and coverage in one pass |
| `src/plot_coverage.py` | coverage-by-size and missed-length-vs-tau figures |
| `src/sources.py`, `src/splits.py` | source and parent-photo index, grouped leave-one-source-out splits |
| `src/seg_train.py` | segmentation training and binarised predictions (GPU optional) |
| `src/compare_iou.py` | pixel IoU, precision, recall in-source vs held-out, paired parent bootstrap |
| `src/transfer_correlation.py` | in-source performance against loss on transfer across sources (exact permutation p-values), separation check |
| `src/error_location.py` | where error pixels lie: false positives by distance to the crack, false negatives by depth |
| `src/width_bias.py` | crack width measured on the predicted mask, held-out over in-source on the same matched cracks |
| `src/paper_tables.py` | the paper's tables from the final result files, with input hashes |
| `src/paper_figures.py` | the paper's figures (PDF and 600 dpi PNG) from the final result files, with input hashes |
| `tests/` | synthetic validation of the statistics and the mask pipeline |

The analysis engine is self-contained (numpy, scipy, pandas, scikit-image, PIL).
The segmentation model is upstream and only its binarised masks are consumed, so
the engine runs on any machine without a GPU.

## Prior work

Kompanets, A. et al. (2026). Evaluation of AI-based Visual Crack Detection in
Steel Bridges Using Probability of Detection. arXiv:2608.17726.

Kulkarni, S. et al. (2022). CrackSeg9k: A Collection and Benchmark for Crack
Segmentation Datasets and Frameworks. arXiv:2208.13054.

MIL-HDBK-1823A (2009). Nondestructive Evaluation System Reliability Assessment.
