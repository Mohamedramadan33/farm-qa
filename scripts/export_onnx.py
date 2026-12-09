#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_onnx.py — export the tree-crown YOLO weights to ONNX for the browser tier.

The app serves models/best.onnx to onnxruntime-web and only uses it when its class
names match the tree classes in config/detection.config.json. A checkpoint trained
on anything else (person, vehicle, fire, ...) is refused, because the detector
would otherwise force those boxes into the tree classes and count them as trees.

Usage:
    python3 scripts/export_onnx.py                 # models/best.pt -> models/best.onnx
    python3 scripts/export_onnx.py --weights path/to/tree_model.pt

Writes models/best.onnx plus models/best.onnx.meta.json (class names, imgsz).
Requires: pip install ultralytics onnx onnxslim
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(ROOT / "config" / "detection.config.json", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    cfg = load_config()
    expected = list(cfg["classes"])
    imgsz = int(cfg.get("sahiTileSize", 512))

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=imgsz)
    ap.add_argument("--out", default=str(ROOT / "models" / "best.onnx"))
    ap.add_argument("--force", action="store_true", help="export even if classes differ")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed: pip install ultralytics onnx onnxslim", file=sys.stderr)
        return 3

    weights = Path(args.weights)
    if not weights.exists():
        print(f"weights not found: {weights}", file=sys.stderr)
        return 4

    model = YOLO(str(weights))
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    print(f"weights: {weights}")
    print(f"classes: {names}")
    print(f"expected: {expected}")

    if names != expected:
        message = (
            "REFUSING TO EXPORT: these weights are not a tree-crown model.\n"
            f"  weights classes: {names}\n"
            f"  app classes:     {expected}\n"
            "Training a tree model is the only fix; --force only skips this check."
        )
        print(message, file=sys.stderr)
        if not args.force:
            return 2

    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=12,
        simplify=True,
        dynamic=False,
        nms=False,
    )
    out_path = Path(exported)
    if str(out_path) != args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out_path.replace(args.out)

    meta = {
        "classes": names,
        "imgsz": args.imgsz,
        "source": str(weights.relative_to(ROOT)) if weights.is_relative_to(ROOT) else str(weights),
        "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path = Path(f"{args.out}.meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    size_mb = Path(args.out).stat().st_size / (1024 * 1024)
    print(f"exported: {args.out} ({size_mb:.1f} MB)")
    print(f"metadata: {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
