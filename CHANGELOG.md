# Changelog

## 1.1.0 (2026-12-15): correction to the FIgLib camera folds

**What was wrong.** `scripts/figlib_index.py` derived the camera from the FIgLib sequence name
incorrectly, so one camera view could receive several identifiers. Version 1.0.0 recorded
205 cameras; there are 106 camera views at 40 sites. The four FIgLib "camera-disjoint" folds
therefore had the same view in calibration and held-out data.

**What is affected.** Only results that use the FIgLib folds:

- `artefacts/datasets/figlib_index.json`, `artefacts/coco_gt/figlib_all.json`, `figlib_bb.json`
  (the `camera` field only)
- `artefacts/figlib_ttd.json`, `artefacts/figlib_temporal_conformal.json`
- `artefacts/label_free_revision.json`, part B (parts A and C are identical; part D now includes
  four cells that were missing from the first release)
- the matching `docs/*.md` summaries and the figure `fig6_figlib`

**What is not affected.** Training, checkpoints, raw detections, per-frame FIgLib scores, the
calibration matrix, the 44-cell label-free results, and the Pyro-SDIS camera folds, which use a
different parser.

**Effect on the results.** All values were recomputed; no conclusion changes. Values are means
over held-out folds.

| Quantity | 1.0.0 | 1.1.0 |
|---|---|---|
| RT-DETR-l (D-Fire) at 5 % matched false-alarm rate: sensitivity | 0.485 | 0.488 |
| the same: sequences never alarmed | 0.183 | 0.188 |
| the same: median minutes to detection | 6.0 | 6.2 |
| RT-DETR-l (Pyro-SDIS, patience 60) at 5 %: median minutes to detection | 3.8 | 4.0 |
| Largest gap between realised fold-mean and target false-alarm rate | 0.004 | 0.011 |
| Conformal checks with a miss rate significantly above nominal | 0 of 567 | 0 of 567 |

**Added.** `scripts/figlib_fire_overlap.py` and `artefacts/figlib_fire_overlap.json`. Several cameras
often record one fire, so view-disjoint folds can still share a fire. Of the 520 sequences, 310 have a
sequence of the same date among their calibration cameras; removing those changes the missed
fraction by at most 0.004. The 520 sequences are not 520 independent fires.

**Also changed.** `scripts/fetch_figlib.sh`, named in the README but missing from 1.0.0, is included.
Panel text in `fig8_labelfree` no longer overlaps (layout only).

Version 1.0.0 remains available at [doi:10.5281/zenodo.22776642](https://doi.org/10.5281/zenodo.22776642).

## 1.0.0 (2026-09-17)

First archived release.
