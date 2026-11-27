"""Export .pt weights to fixed-shape ONNX and verify parity against PyTorch."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"
DEFAULT_OUT_DIR = ROOT.parent / "plate-blur-prod" / "models"

MODELS = [
    {
        "pt": "yolo11s.pt",
        "onnx": "yolo11s.onnx",
        "imgsz": 640,
        "conf": 0.25,
        "iou": 0.45,
    },
    {
        "pt": "plate_v1m.pt",
        "onnx": "plate_v1m.onnx",
        "imgsz": 960,
        "conf": 0.25,
        "iou": 0.45,
    },
]


def letterbox(
    img: np.ndarray, new_shape: int
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image to square new_shape x new_shape matching Ultralytics."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * scale)), int(round(h * scale)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, scale, (dw, dh)


def preprocess(img: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Convert BGR uint8 image to NCHW float32 [0, 1] tensor."""
    padded, scale, pad = letterbox(img, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1))
    blob = np.ascontiguousarray(chw[None, ...], dtype=np.float32) / 255.0
    return blob, scale, pad


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    """Pure NumPy greedy NMS on xyxy boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]
    return keep


def postprocess_onnx(
    raw_output: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad: tuple[float, float],
    conf_thres: float,
    iou_thres: float,
) -> list[dict[str, Any]]:
    """Decode YOLO [1, 4+C, N] output into original-image xyxy boxes."""
    preds = raw_output[0]
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # [N, 4+C]

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    cls_ids = np.argmax(class_scores, axis=1)
    confs = class_scores[np.arange(len(preds)), cls_ids]

    mask = confs >= conf_thres
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    confs = confs[mask]
    cls_ids = cls_ids[mask]

    cx, cy, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    # Class-aware NMS (offset boxes by class_id * max_wh)
    max_wh = 7680.0
    offsets = cls_ids.astype(np.float32)[:, None] * max_wh
    keep = nms_boxes(boxes_xyxy + offsets, confs, iou_thres)

    orig_h, orig_w = orig_shape
    dw, dh = pad
    results: list[dict[str, Any]] = []
    for idx in keep:
        bx1 = float(np.clip((boxes_xyxy[idx, 0] - dw) / scale, 0.0, orig_w))
        by1 = float(np.clip((boxes_xyxy[idx, 1] - dh) / scale, 0.0, orig_h))
        bx2 = float(np.clip((boxes_xyxy[idx, 2] - dw) / scale, 0.0, orig_w))
        by2 = float(np.clip((boxes_xyxy[idx, 3] - dh) / scale, 0.0, orig_h))
        results.append(
            {
                "cls": int(cls_ids[idx]),
                "conf": float(confs[idx]),
                "box": [bx1, by1, bx2, by2],
            }
        )
    return results


def box_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two xyxy boxes."""
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def collect_test_images(video_path: Path | None) -> list[tuple[str, np.ndarray]]:
    """Collect multiple test frames from video if available, plus synthetic fallback frames."""
    images: list[tuple[str, np.ndarray]] = []
    if video_path and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total > 0:
            indices = sorted({0, total // 4, total // 2, (3 * total) // 4, max(0, total - 1)})
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    images.append((f"{video_path.name}#frame{idx}", frame))
        cap.release()

    if not images:
        # Deterministic synthetic images for headless CI environments without sample video
        rng = np.random.default_rng(42)
        for i, (h, w) in enumerate([(720, 1280), (1920, 1080), (640, 640)]):
            img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
            images.append((f"synthetic_{i}_{w}x{h}", img))
    return images


def export_model(pt_path: Path, onnx_path: Path, imgsz: int) -> None:
    """Export a Ultralytics .pt model to fixed-shape simplified ONNX."""
    model = YOLO(str(pt_path))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=17,
        simplify=True,
        dynamic=False,
    )
    exported_path = Path(exported)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported_path), str(onnx_path))
    print(f"[export] {pt_path.name} -> {onnx_path}")


def verify_model(
    pt_path: Path,
    onnx_path: Path,
    imgsz: int,
    conf: float,
    iou: float,
    images: list[tuple[str, np.ndarray]],
) -> dict[str, Any]:
    """Verify ONNX metadata and PyTorch vs ONNX detection parity."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    outputs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    print(f"[onnx] {onnx_path.name} inputs={inputs} outputs={outputs}")

    pt_model = YOLO(str(pt_path))
    in_name = inputs[0][0]
    min_iou = 1.0
    max_conf_diff = 0.0
    total_matched = 0

    for label, img in images:
        pt_res = pt_model.predict(
            img, imgsz=imgsz, conf=conf, iou=iou, rect=False, verbose=False
        )[0]
        pt_dets = []
        if pt_res.boxes is not None:
            for b, c, cl in zip(
                pt_res.boxes.xyxy.cpu().numpy(),
                pt_res.boxes.conf.cpu().numpy(),
                pt_res.boxes.cls.cpu().numpy(),
            ):
                pt_dets.append({"cls": int(cl), "conf": float(c), "box": b.tolist()})

        blob, scale, pad = preprocess(img, imgsz)
        raw_out = sess.run(None, {in_name: blob})[0]
        onnx_dets = postprocess_onnx(
            raw_out, img.shape[:2], scale, pad, conf_thres=conf, iou_thres=iou
        )

        print(f"  [{label}] pt={len(pt_dets)} onnx={len(onnx_dets)}")
        if len(pt_dets) != len(onnx_dets):
            raise AssertionError(
                f"{onnx_path.name} on {label}: count mismatch pt={len(pt_dets)} vs onnx={len(onnx_dets)}"
            )

        used = set()
        for pd in pt_dets:
            best_j = -1
            best_iou = -1.0
            for j, od in enumerate(onnx_dets):
                if j in used or od["cls"] != pd["cls"]:
                    continue
                val = box_iou(pd["box"], od["box"])
                if val > best_iou:
                    best_iou = val
                    best_j = j
            if best_j < 0:
                raise AssertionError(f"{onnx_path.name} on {label}: unmatched pt box {pd}")
            used.add(best_j)
            od = onnx_dets[best_j]
            conf_diff = abs(pd["conf"] - od["conf"])
            min_iou = min(min_iou, best_iou)
            max_conf_diff = max(max_conf_diff, conf_diff)
            total_matched += 1
            print(
                f"    cls={pd['cls']} iou={best_iou:.4f} conf_pt={pd['conf']:.4f} "
                f"conf_onnx={od['conf']:.4f} diff={conf_diff:.4f} box={od['box']}"
            )
            if best_iou <= 0.95 or conf_diff >= 0.02:
                raise AssertionError(
                    f"{onnx_path.name} on {label}: parity failed "
                    f"(iou={best_iou:.4f}, conf_diff={conf_diff:.4f})"
                )

    return {
        "model": onnx_path.name,
        "inputs": inputs,
        "outputs": outputs,
        "matched_boxes": total_matched,
        "min_iou": min_iou if total_matched > 0 else None,
        "max_conf_diff": max_conf_diff if total_matched > 0 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export .pt weights to ONNX and verify parity")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--video",
        type=Path,
        default=ROOT.parent / "test_clip.mp4",
        help="Optional local test video for multi-frame parity verification",
    )
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    images = collect_test_images(args.video)
    reports = []
    for cfg in MODELS:
        pt_path = WEIGHTS_DIR / cfg["pt"]
        onnx_path = args.out_dir / cfg["onnx"]
        export_model(pt_path, onnx_path, cfg["imgsz"])
        rep = verify_model(
            pt_path, onnx_path, cfg["imgsz"], cfg["conf"], cfg["iou"], images
        )
        reports.append(rep)

    if args.report:
        args.report.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
        print(f"[report] Wrote {args.report}")

    print("[ok] All models exported and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
