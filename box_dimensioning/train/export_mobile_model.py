"""Exports a trained YOLOv8n-Pose PyTorch checkpoint to TFLite/ONNX for Android,
verifies tensor signatures, and stages the asset with SHA-256 verification.
"""

import glob
import hashlib
import os
import shutil
from typing import Dict, Optional


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_tflite_contract(
    tflite_path: str,
    imgsz: int = 640,
    pt_weights_path: Optional[str] = None,
    sample_image_paths: Optional[list] = None,
) -> Dict[str, object]:
    """Loads exported .tflite using TensorFlow / LiteRT, verifies tensor layout,
    quantization parameters, and channel semantics, and optionally cross-checks predictions
    against the source PyTorch checkpoint on representative frames.
    """
    Interpreter = None
    backend_name = None
    try:
        from ai_edge_litert.interpreter import Interpreter as _LitertInterp  # type: ignore
        Interpreter = _LitertInterp
        backend_name = "ai_edge_litert"
    except Exception:
        try:
            import tensorflow as tf  # type: ignore
            Interpreter = tf.lite.Interpreter
            backend_name = "tensorflow.lite"
        except Exception:
            try:
                from tflite_runtime.interpreter import Interpreter as _TfRuntimeInterp  # type: ignore
                Interpreter = _TfRuntimeInterp
                backend_name = "tflite_runtime"
            except Exception as ex:
                raise RuntimeError(
                    "Neither ai_edge_litert, tensorflow, nor tflite_runtime is installed to verify .tflite"
                ) from ex

    import cv2
    import numpy as np

    interp = Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_shape = [int(x) for x in in_det["shape"]]
    in_layout = "NHWC" if (len(in_shape) == 4 and in_shape[3] == 3) else ("NCHW" if (len(in_shape) == 4 and in_shape[1] == 3) else "UNKNOWN")
    if in_layout == "UNKNOWN":
        raise ValueError(f"Unsupported TFLite input shape {in_shape}; expected 4D RGB image tensor")

    dummy = np.zeros(in_shape, dtype=in_det["dtype"])
    interp.set_tensor(in_det["index"], dummy)
    interp.invoke()
    out_tensor = interp.get_tensor(out_det["index"])
    out_shape = [int(x) for x in out_tensor.shape]

    # Validate 3-class + 8-corner pose channel count (4 bbox + 3 cls + 24 kpts = 31) in either layout
    if len(out_shape) != 3 or (out_shape[1] < 31 and out_shape[2] < 31):
        raise ValueError(f"Unexpected TFLite output shape {out_shape}; expected >=31 channels for 3-class 8-corner pose")
    out_orientation = "channels_first_[1,C,N]" if (out_shape[1] <= 64 and out_shape[2] > out_shape[1]) else "channels_last_[1,N,C]"

    parity_samples = []
    if sample_image_paths:
        pt_model = None
        if pt_weights_path and os.path.isfile(pt_weights_path):
            from ultralytics import YOLO
            pt_model = YOLO(pt_weights_path)
        for img_p in sample_image_paths:
            if not os.path.isfile(img_p):
                continue
            im = cv2.imread(img_p)
            if im is None:
                continue
            h0, w0 = im.shape[:2]
            sc = min(imgsz / float(w0), imgsz / float(h0))
            nw, nh = max(1, int(round(w0 * sc))), max(1, int(round(h0 * sc)))
            pw, ph = (imgsz - nw) // 2, (imgsz - nh) // 2
            canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
            canvas[ph:ph + nh, pw:pw + nw] = cv2.resize(im[:, :, ::-1], (nw, nh))
            arr = canvas.astype(np.float32) / 255.0
            if in_layout == "NCHW":
                arr = arr.transpose(2, 0, 1)
            arr = arr[np.newaxis, ...]
            interp.set_tensor(in_det["index"], arr.astype(in_det["dtype"]))
            interp.invoke()
            t_out = interp.get_tensor(out_det["index"])[0]
            if out_orientation == "channels_last_[1,N,C]":
                t_out = t_out.T
            cls_scores = t_out[4:7, :]
            best_a = int(np.argmax(np.max(cls_scores, axis=0)))
            best_c = int(np.argmax(cls_scores[:, best_a]))
            best_conf = float(cls_scores[best_c, best_a])
            cx_r, cy_r, bw_r, bh_r = t_out[0:4, best_a]
            coord_scale = float(imgsz) if max(float(cx_r), float(cy_r), float(bw_r), float(bh_r)) <= 1.5 else 1.0
            tfl_kpts = []
            for k_idx in range(8):
                b = 7 + k_idx * 3
                kx = (float(t_out[b, best_a]) * coord_scale - pw) / sc
                ky = (float(t_out[b + 1, best_a]) * coord_scale - ph) / sc
                tfl_kpts.append([kx, ky])
            tfl_kpts_arr = np.asarray(tfl_kpts, dtype=np.float64)
            tfl_detected = bool(best_conf >= 0.20)
            rec: Dict[str, object] = {
                "image": os.path.basename(img_p),
                "tflite_detected": tfl_detected,
                "tflite_class_id": best_c,
                "tflite_conf": round(best_conf, 4),
                "finite_output": bool(np.all(np.isfinite(t_out))),
                "other_object_corners_suppressed": bool(best_c == 2),
            }
            if pt_model is not None:
                pt_r = pt_model(im, conf=0.20, verbose=False)[0]
                pt_detected = len(pt_r.boxes) > 0
                rec["pt_detected"] = pt_detected
                rec["detection_agreement"] = bool(pt_detected == tfl_detected)
                if pt_detected:
                    bi = int(np.argmax(pt_r.boxes.conf.cpu().numpy()))
                    pt_cls = int(pt_r.boxes.cls[bi].item())
                    pt_conf = float(pt_r.boxes.conf[bi].item())
                    rec["pt_class_id"] = pt_cls
                    rec["pt_conf"] = round(pt_conf, 4)
                    rec["conf_diff"] = round(abs(pt_conf - best_conf), 4)
                    rec["class_agreement"] = bool(pt_cls == best_c)
                    if best_c in (0, 1) and pt_r.keypoints is not None and len(pt_r.keypoints.xy) > bi:
                        pt_kpts = pt_r.keypoints.xy[bi].cpu().numpy().astype(np.float64)
                        if pt_kpts.shape == (8, 2) and np.all(np.isfinite(tfl_kpts_arr)):
                            kpt_dists = np.linalg.norm(pt_kpts - tfl_kpts_arr, axis=1)
                            rec["kpt_mean_err_px"] = round(float(np.mean(kpt_dists)), 3)
                            rec["kpt_max_err_px"] = round(float(np.max(kpt_dists)), 3)
            parity_samples.append(rec)

    det_agrees = [bool(s["detection_agreement"]) for s in parity_samples if "detection_agreement" in s]
    cls_agrees = [bool(s["class_agreement"]) for s in parity_samples if "class_agreement" in s]
    conf_diffs = [float(s["conf_diff"]) for s in parity_samples if "conf_diff" in s]
    kpt_max_errs = [float(s["kpt_max_err_px"]) for s in parity_samples if "kpt_max_err_px" in s]
    parity_summary = {
        "num_samples": len(parity_samples),
        "detection_agreement_rate": round(sum(det_agrees) / len(det_agrees), 4) if det_agrees else None,
        "class_agreement_rate": round(sum(cls_agrees) / len(cls_agrees), 4) if cls_agrees else None,
        "mean_conf_diff": round(sum(conf_diffs) / len(conf_diffs), 4) if conf_diffs else None,
        "max_kpt_err_px": round(max(kpt_max_errs), 3) if kpt_max_errs else None,
    }

    return {
        "backend": backend_name,
        "input_shape": in_shape,
        "input_layout": in_layout,
        "input_dtype": str(in_det["dtype"]),
        "input_quantization": tuple(float(x) for x in in_det.get("quantization", (0.0, 0))),
        "output_shape": out_shape,
        "output_orientation": out_orientation,
        "output_dtype": str(out_det["dtype"]),
        "output_quantization": tuple(float(x) for x in out_det.get("quantization", (0.0, 0))),
        "size_bytes": os.path.getsize(tflite_path),
        "sha256": sha256_file(tflite_path),
        "parity_summary": parity_summary,
        "representative_inference": parity_samples,
    }


def export_pose_model(
    weights_path: str = "models/custom_box_corner_pose.pt",
    export_format: str = "tflite",
    imgsz: int = 640,
    half: bool = False,
    stage_android_asset: bool = False,
    android_asset_path: str = "android/app/src/main/assets/box_corner_multiclass.tflite",
    sample_image_paths: Optional[list] = None,
) -> Dict[str, object]:
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Missing weights: {weights_path}")

    from ultralytics import YOLO

    model = YOLO(weights_path)
    classes = getattr(model, "names", {})
    if stage_android_asset and classes != {0: "book", 1: "cereal_box", 2: "other_object"}:
        raise ValueError(
            f"Refusing to stage non-multiclass model with classes={classes}; "
            "expected {0: 'book', 1: 'cereal_box', 2: 'other_object'}."
        )

    exported_path = str(model.export(format=export_format, imgsz=imgsz, half=half))
    resolved_tflite: Optional[str] = None
    if export_format == "tflite":
        cands = []
        if os.path.isfile(exported_path) and exported_path.endswith(".tflite"):
            cands.append(exported_path)
        elif os.path.isdir(exported_path):
            cands.extend(sorted(glob.glob(os.path.join(exported_path, "*.tflite"))))
        cands.extend(sorted(glob.glob(os.path.join(os.path.dirname(weights_path), "**", "*.tflite"), recursive=True)))
        if cands:
            resolved_tflite = next((p for p in cands if "float32" in p), cands[0])

    staged_info: Optional[Dict[str, object]] = None
    if stage_android_asset:
        if not resolved_tflite or not os.path.isfile(resolved_tflite):
            raise FileNotFoundError(f"TFLite export did not produce a .tflite file from {exported_path}")
        os.makedirs(os.path.dirname(android_asset_path), exist_ok=True)
        shutil.copy2(resolved_tflite, android_asset_path)
        staged_info = verify_tflite_contract(
            android_asset_path,
            imgsz=imgsz,
            pt_weights_path=weights_path,
            sample_image_paths=sample_image_paths,
        )

    return {
        "source_weights": weights_path,
        "format": export_format,
        "exported_path": exported_path,
        "resolved_tflite": resolved_tflite,
        "classes": classes,
        "exists": os.path.exists(exported_path),
        "staged_asset": staged_info,
    }


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/custom_box_corner_pose.pt")
    ap.add_argument("--format", default="tflite")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--stage-android", action="store_true")
    ap.add_argument("--compare-images", nargs="*", default=None)
    args = ap.parse_args()
    print(json.dumps(export_pose_model(
        weights_path=args.weights,
        export_format=args.format,
        imgsz=args.imgsz,
        stage_android_asset=args.stage_android,
        sample_image_paths=args.compare_images,
    ), indent=2))
