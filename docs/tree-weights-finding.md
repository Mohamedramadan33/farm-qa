# Why the learned tree-count tier does not work as shipped

Facts (measured in this repo on 2026-12-08):

- `models/best.pt` reports `nc=6` with class names `person, vehicle, timber_truck, fire, smoke, elephant`.
  It is not a tree-crown detector. Command used:
  `python3 -c "from ultralytics import YOLO; m=YOLO('models/best.pt'); print(m.model.nc, m.names)"`
- `config/detection.config.json` expects three classes: `orchard_tree, palm_tree, windbreak_tree`.
- `public/models/best.onnx` did not exist in the repository. `src/services/satellite/treeDetector.ts`
  has always probed that path, so the ONNX tier could never have contributed a count.
- `scripts/export_onnx.py` exports the checkpoint to ONNX (opset 12, imgsz 512 from the config).
  With these weights the export succeeds: 11.6 MB, input `images` `1x3x512x512`, output `output0` `1x10x5376`
  (4 box coords + 6 classes). It loads in `onnxruntime-web` in the browser and returns no tree detections.
- The script refuses to export unless the checkpoint class names match the configured tree classes.
  `--force` overrides, for inspection only.

Judgment:

- The low tree counts are explained by two things, in this order: the learned tier has no usable tree weights,
  and the morphological tier returns 0 on most of the seed farms (see `docs/tree-count-baseline.json`).
  No amount of tuning the detector plumbing raises the count while the weights are for people, vehicles and fires.
- The honest path to a real gain is a labelled crown dataset and a trained model. Tile zoom, NMS and
  consensus tuning can improve the morphological path, but they cannot substitute for the learned tier.

Where the ONNX file should live:

- Not in git. It is a derived artifact of foreign weights, it would bloat every clone, and it goes stale the
  moment the weights change.
- Export it at build/deploy time (`scripts/export_onnx.py`) from weights kept outside the repo, or attach it to
  a GitHub release. In this app the served path is `public/models/best.onnx`; a deploy step can write it there
  from `.data/models/` or from the release asset.

Gate added with this finding:

- `/api/satellite/model-status` now reads `models/best.onnx.meta.json` (written by the export script) and the
  `.pt` checkpoint, and returns `onnxClassesOk` / `ptClassesOk` only when the class names match the tree
  config. `backendYoloReady` and the ONNX tier require that match, so foreign weights can no longer silently
  produce a count. The UI shows the reason in Arabic instead of a misleading 0-from-model.
