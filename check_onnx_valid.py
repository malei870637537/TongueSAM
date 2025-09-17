"""
Quick validator for YOLOX ONNX exports.

Validates two variants:
  1) --full:   decode + NonMaxSuppression (outputs: boxes, scores, nms_indices)
  2) --decoded: decode only (outputs: boxes, scores)

Checks performed:
  - ONNX graph structure via onnx.checker
  - Optional ONNX shape inference (best-effort)
  - onnxruntime CPU inference with dummy input [1,3,448,448]
  - Prints output names, dtypes, and shapes

Usage examples:
  python check_onnx_valid.py --full out/yolox_full.onnx
  python check_onnx_valid.py --decoded out/yolox_decoded.onnx
  python check_onnx_valid.py --full out/yolox_full.onnx --decoded out/yolox_decoded.onnx
"""

import argparse
import os
import sys
from typing import Optional


def check_onnx_structure(path: str) -> None:
    import onnx

    print(f"[STRUCT] Loading: {path}")
    model = onnx.load(path)
    print("[STRUCT] Running onnx.checker.check_model …")
    onnx.checker.check_model(model)
    try:
        from onnx import shape_inference

        print("[STRUCT] Running shape inference …")
        inferred = shape_inference.infer_shapes(model)
        # summarize inputs/outputs
        def fmt_value_info(v):
            name = v.name
            t = v.type.tensor_type
            elem = onnx.TensorProto.DataType.Name(t.elem_type) if t.elem_type else "?"
            dims = [d.dim_value if d.dim_value > 0 else "?" for d in t.shape.dim]
            return f"{name}: {elem}[" + ",".join(map(str, dims)) + "]"

        ins = ", ".join(fmt_value_info(v) for v in inferred.graph.input)
        outs = ", ".join(fmt_value_info(v) for v in inferred.graph.output)
        print(f"[STRUCT] Inputs:  {ins}")
        print(f"[STRUCT] Outputs: {outs}")
    except Exception as e:
        print(f"[STRUCT] Shape inference skipped: {e}")


def run_ort_inference(path: str, expect_nms: bool, input_hw=(448, 448)) -> None:
    try:
        import onnxruntime as ort
        import numpy as np
    except Exception as e:
        print(f"[ORT] onnxruntime not available: {e}. Skipping runtime check.")
        return

    print(f"[ORT] Creating session (CPU) for: {path}")
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"]) 
    input_name = sess.get_inputs()[0].name
    in_shape = sess.get_inputs()[0].shape
    print(f"[ORT] Input name: {input_name}, shape: {in_shape}")

    h, w = input_hw
    dummy = np.zeros((1, 3, h, w), dtype=np.float32)
    outs = [o.name for o in sess.get_outputs()]
    print(f"[ORT] Output names: {outs}")

    out = sess.run(None, {input_name: dummy})
    for name, arr in zip(outs, out):
        print(f"[ORT] {name}: dtype={arr.dtype}, shape={arr.shape}")

    # Lightweight semantic checks
    have_boxes = any(n == "boxes" for n in outs)
    have_scores = any(n == "scores" for n in outs)
    if expect_nms:
        have_nms = any(n == "nms_indices" for n in outs)
        if not (have_boxes and have_scores and have_nms):
            print("[WARN] Expected outputs (boxes, scores, nms_indices) not all present.")
        else:
            print("[OK] Detected expected outputs with NMS.")
    else:
        if not (have_boxes and have_scores):
            print("[WARN] Expected outputs (boxes, scores) not both present.")
        else:
            print("[OK] Detected expected outputs without NMS.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full", type=str, default=None, help="Path to yolox_full.onnx (decode+NMS)")
    p.add_argument("--decoded", type=str, default=None, help="Path to yolox_decoded.onnx (decode only)")
    p.add_argument("--height", type=int, default=448, help="Input height for dummy run")
    p.add_argument("--width", type=int, default=448, help="Input width for dummy run")
    args = p.parse_args()

    if not args.full and not args.decoded:
        p.error("Provide at least one of --full or --decoded")

    if args.full:
        print("\n===== Checking FULL (decode+NMS) model =====")
        if not os.path.exists(args.full):
            print(f"[ERR] File not found: {args.full}")
        else:
            check_onnx_structure(args.full)
            run_ort_inference(args.full, expect_nms=True, input_hw=(args.height, args.width))

    if args.decoded:
        print("\n===== Checking DECODED (no NMS) model =====")
        if not os.path.exists(args.decoded):
            print(f"[ERR] File not found: {args.decoded}")
        else:
            check_onnx_structure(args.decoded)
            run_ort_inference(args.decoded, expect_nms=False, input_hw=(args.height, args.width))


if __name__ == "__main__":
    main()

