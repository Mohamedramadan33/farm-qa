# Why the morphological tier returned zero, and what changed

Measured on the three seed farms (Z20, conf 0.55), with per-stage counters now exposed
as `diagnostics` on each library result in `libraryComparison.libraries`.

## Before (baseline, `docs/tree-count-baseline.json`)

morphological_watershed: 0 / 0 / 0 (FAY-1042, ISM-2015, BEH-4022).

Counters showed the zero was not gate 2 (the >85 m^2 crop-sheet rejection): it rejected
nothing on any farm. Two other stages were doing the damage:

- Gate 1, the vegetation gate, carried a raw red/green ratio test (`g > r * 0.94`) on top
  of ExG > 0.045. On ISM-2015, 137,735 polygon pixels passed ExG and every other gate-1
  test and failed only that ratio, so gate 1 kept 31 pixels out of 1,108,804.
- Gate 3's circularity filter (`minWatershedCircularity` 0.68) rejected 46 of 47 basins on
  BEH-4022. The measured circularity distribution of real EDT basins there was
  min 0.159, median 0.34; 2 of 47 reached 0.50.

## Change

- Drop the raw red/green ratio from gate 1. ExG already encodes greenness relative to red
  and blue; the ratio test double-counted redness and rejected real canopy.
- `minWatershedCircularity` 0.68 -> 0.30, which is where the measured basin distribution
  actually lives. Area (1.8-7.0 m crown diameter), aspect (<= 2.2), centre-in-polygon and
  the paired cast-shadow gate still filter.
- Gate-2 crop-sheet rejection is unchanged and still rejects a uniform green sheet
  (`tests/detector.test.ts`, 23/23 passing).

## After

| farm | count before | count after | morph before | morph after | dog after | shadow after |
| --- | --- | --- | --- | --- | --- | --- |
| FAY-1042 | 0 | 0 | 0 | 0 | 0 | 0 |
| ISM-2015 | 5 | 11 | 0 | 14 | 5 | 7 |
| BEH-4022 | 44 | 51 | 0 | 35 | 20 | 41 |

FAY-1042 stays at 0 because its imagery is built-up ground: 54 pixels of 773,520 pass the
spectral test. That is the data, not the detector.

## What these numbers are not

They are not accuracy. The three seed polygons do not sit on orchards: FAY-1042 is a
built-up block, ISM-2015 is a rail yard and warehouses, BEH-4022 is a village street with
scattered street trees (see `scripts/measure-tree-count.ts --images <dir>`). The
engineer-reported numbers (128 / 320 / 95) cannot be reconciled with that imagery, so
neither the before nor the after count can be scored against them. Real validation needs
farms whose polygons actually bound the orchard, plus hand-labelled crowns.
