#!/usr/bin/env python3
"""Reusable open-vocabulary Grounding-DINO detection tools.

``GroundingDinoDetector`` performs model inference inside the ``internvla``
environment. ``DinoDetectorProcess`` is the ROS-side tool that sends it OpenCV
frames and receives pixel boxes. The process boundary is required because ROS
Foxy and the model environment use incompatible Python packages.
"""

import argparse
import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_DINO_MODEL = "IDEA-Research/grounding-dino-tiny"
DEFAULT_TEXT_THRESHOLD = 0.22
DEFAULT_NMS_IOU = 0.45


def drawer_target_spec(target_hint):
    """Parse a position-qualified drawer target and its parent cabinet."""
    natural = " ".join(str(target_hint).lower().replace("-", " ").split())
    match = re.search(
        r"\b(top|uppermost|middle|center|bottom|lowermost)\s+drawer\s+"
        r"of\s+(?:the\s+)?(.+?\bcabinet)\b",
        natural,
    )
    if match is None:
        return None
    position = {
        "uppermost": "top",
        "center": "middle",
        "lowermost": "bottom",
    }.get(match.group(1), match.group(1))
    return {
        "position": position,
        "parent": " ".join(match.group(2).split()),
        "target": natural,
    }


def target_labels(target_hint):
    """Build detection vocabulary from one natural-language target.

    Grounding DINO understands natural words better than an instruction's
    internal spelling.  Relational drawer targets additionally request the
    parent cabinet and drawer components so geometry can resolve the position.
    """
    hint = " ".join(str(target_hint).strip().split())
    natural = hint.replace("-", " ")
    drawer_spec = drawer_target_spec(natural)
    if drawer_spec is not None:
        # Detect the parent and its movable components separately.  Asking for
        # the full relational phrase alone often causes DINO to return the
        # entire cabinet instead of the requested drawer.
        labels = [
            drawer_spec["parent"],
            "drawer",
            f'{drawer_spec["position"]} drawer',
        ]
    else:
        labels = [hint, natural]
    if "handle" in natural.lower():
        labels.extend(("drawer handle", "handle"))
    unique = []
    for label in labels:
        if label and label.lower() not in {item.lower() for item in unique}:
            unique.append(label)
    return unique


def automatic_detection_threshold(target_hint):
    """Choose a useful default without exposing per-object tuning knobs."""
    target = str(target_hint).lower().replace("-", " ")
    if "handle" in target or "pull" in target:
        return 0.16
    if drawer_target_spec(target) is not None:
        return 0.16
    if "drawer" in target:
        return 0.20
    return 0.24


def add_detection_arguments(parser):
    group = parser.add_argument_group("Grounding DINO target detection")
    group.add_argument(
        "--target-hint",
        required=True,
        help='Natural-language object to detect, for example "red chair" or "top drawer"',
    )
    group.add_argument("--dino-device", default="auto", help="auto, cpu, cuda, or cuda:N")
    group.add_argument(
        "--detection-threshold",
        type=float,
        default=None,
        help="Optional confidence override; normally selected automatically from target-hint",
    )
    group.add_argument("--allow-model-download", action="store_true")
    group.add_argument("--auto-arm", action="store_true")
    parser.set_defaults(
        dino_conda_env="internvla",
        conda_executable="",
        dino_model=DEFAULT_DINO_MODEL,
        dino_start_timeout=120.0,
        dino_inference_timeout=20.0,
        auto_detect_max_depth=2.0,
        target_topic="/dino_detection/target",
        redetect_interval=2.0,
        max_detection_attempts=0,
        redetect_on_loss=True,
        auto_arm_settle_time=1.0,
    )
    return parser


class GroundingDinoDetector:
    """Own the model and detect one target described by natural language."""

    def __init__(self, model, device, target_hint, detection_threshold=None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.target_hint = " ".join(str(target_hint).split())
        self.labels = target_labels(self.target_hint)
        self.threshold = (
            automatic_detection_threshold(self.target_hint)
            if detection_threshold is None
            else detection_threshold
        )
        if not self.labels:
            raise ValueError("target hint cannot be empty")

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"DINO device {device!r} requested but CUDA is unavailable")
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model)
        self.model.to(self.device)
        self.model.eval()

    def detect(self, image):
        """Return the highest-confidence target box in the shared result format."""
        import torch

        prompt = ". ".join(self.labels)
        if not prompt.endswith("."):
            prompt += "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        processed = self.processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=self.threshold,
            text_threshold=DEFAULT_TEXT_THRESHOLD,
            target_sizes=[(image.height, image.width)],
        )[0]

        scores = processed["scores"].detach()
        boxes = processed["boxes"].detach()
        text_labels = (
            processed["text_labels"]
            if "text_labels" in processed
            else processed.get("labels", [])
        )
        keep = non_maximum_suppression(boxes, scores, DEFAULT_NMS_IOU)
        detections = []
        for index in keep:
            box = boxes[index].cpu().tolist()
            clipped = clip_xyxy(box, image.width, image.height)
            if clipped is None:
                continue
            label = text_labels[index] if index < len(text_labels) else self.target_hint
            detections.append(
                {
                    "kind": "object",
                    "label": str(label),
                    "score": float(scores[index].cpu()),
                    "bbox_xyxy": clipped,
                }
            )
        selected = select_target_detection(self.target_hint, detections)
        return result_payload(selected, len(detections))


def _box_geometry(detection):
    x0, y0, x1, y1 = [float(value) for value in detection["bbox_xyxy"]]
    width = max(x1 - x0, 0.0)
    height = max(y1 - y0, 0.0)
    return {
        "center_x": 0.5 * (x0 + x1),
        "center_y": 0.5 * (y0 + y1),
        "width": width,
        "height": height,
        "area": width * height,
    }


def _drawer_belongs_to_parent(drawer, parent):
    drawer_geometry = _box_geometry(drawer)
    parent_geometry = _box_geometry(parent)
    px0, py0, px1, py1 = [float(value) for value in parent["bbox_xyxy"]]
    margin_x = 0.05 * max(px1 - px0, 1.0)
    margin_y = 0.05 * max(py1 - py0, 1.0)
    center_inside = (
        px0 - margin_x <= drawer_geometry["center_x"] <= px1 + margin_x
        and py0 - margin_y <= drawer_geometry["center_y"] <= py1 + margin_y
    )
    area_ratio = drawer_geometry["area"] / max(parent_geometry["area"], 1.0)
    # A full-cabinet box occasionally receives a drawer phrase from DINO.  A
    # movable drawer should occupy only a subregion of its detected parent.
    return center_inside and area_ratio <= 0.70


def select_target_detection(target_hint, detections):
    """Select a relational drawer target or the best ordinary detection."""
    if not detections:
        return None
    spec = drawer_target_spec(target_hint)
    if spec is None:
        return max(detections, key=lambda detection: detection["score"])

    drawers = [
        detection
        for detection in detections
        if "drawer" in str(detection.get("label", "")).lower()
    ]
    parents = [
        detection
        for detection in detections
        if "cabinet" in str(detection.get("label", "")).lower()
    ]
    parent = max(parents, key=lambda detection: detection["score"], default=None)
    if parent is not None:
        drawers = [
            detection
            for detection in drawers
            if _drawer_belongs_to_parent(detection, parent)
        ]
    else:
        # Without a parent box, reject tall cabinet-like regions rather than
        # silently using the whole cabinet as a drawer prompt.
        drawers = [
            detection
            for detection in drawers
            if _box_geometry(detection)["width"]
            >= 1.05 * max(_box_geometry(detection)["height"], 1.0)
        ]
    if not drawers:
        return None

    if spec["position"] == "top":
        selected = min(
            drawers,
            key=lambda detection: (
                _box_geometry(detection)["center_y"],
                -detection["score"],
            ),
        )
    elif spec["position"] == "bottom":
        selected = max(
            drawers,
            key=lambda detection: (
                _box_geometry(detection)["center_y"],
                detection["score"],
            ),
        )
    else:
        if parent is not None:
            reference_y = _box_geometry(parent)["center_y"]
        else:
            centers = sorted(_box_geometry(item)["center_y"] for item in drawers)
            reference_y = centers[len(centers) // 2]
        selected = min(
            drawers,
            key=lambda detection: (
                abs(_box_geometry(detection)["center_y"] - reference_y),
                -detection["score"],
            ),
        )

    selected = dict(selected)
    selected.update(
        {
            "kind": "drawer",
            "detected_label": selected.get("label"),
            "label": " ".join(str(target_hint).split()),
            "drawer_position": spec["position"],
            "parent_bbox_xyxy": (
                None if parent is None else list(parent["bbox_xyxy"])
            ),
        }
    )
    return selected


def non_maximum_suppression(boxes, scores, iou_threshold):
    """Return score-sorted indices after class-agnostic NMS."""
    if boxes.numel() == 0:
        return []
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        current = int(order[0].item())
        keep.append(current)
        if order.numel() == 1:
            break
        remaining = order[1:]
        current_box = boxes[current]
        other_boxes = boxes[remaining]
        left = other_boxes[:, :2].maximum(current_box[:2])
        right = other_boxes[:, 2:].minimum(current_box[2:])
        size = (right - left).clamp(min=0)
        intersection = size[:, 0] * size[:, 1]
        current_area = (
            (current_box[2] - current_box[0]).clamp(min=0)
            * (current_box[3] - current_box[1]).clamp(min=0)
        )
        other_areas = (
            (other_boxes[:, 2] - other_boxes[:, 0]).clamp(min=0)
            * (other_boxes[:, 3] - other_boxes[:, 1]).clamp(min=0)
        )
        union = current_area + other_areas - intersection
        iou = intersection / union.clamp(min=1e-6)
        order = remaining[iou <= iou_threshold]
    return keep


def clip_xyxy(box, image_width, image_height):
    """Clamp a floating-point xyxy box and return integer pixel bounds."""
    import math

    x0, y0, x1, y1 = [float(value) for value in box]
    x0 = max(0, min(int(math.floor(x0)), image_width - 1))
    y0 = max(0, min(int(math.floor(y0)), image_height - 1))
    x1 = max(0, min(int(math.ceil(x1)), image_width))
    y1 = max(0, min(int(math.ceil(y1)), image_height))
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def result_payload(selected, candidate_count):
    """Convert one DINO detection into the format used by docking and tests."""
    if selected is None:
        return {
            "status": "not_found",
            "candidate_count": int(candidate_count),
            "bbox_xyxy": None,
            "tracker_xywh": None,
            "center_xy": None,
        }
    x0, y0, x1, y1 = selected["bbox_xyxy"]
    payload = dict(selected)
    payload.update(
        {
            "status": "selected",
            "candidate_count": int(candidate_count),
            "tracker_xywh": [x0, y0, x1 - x0, y1 - y0],
            "center_xy": [(x0 + x1) // 2, (y0 + y1) // 2],
        }
    )
    return payload


def build_worker_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dino-worker", action="store_true")
    parser.add_argument("--dino-model", default=DEFAULT_DINO_MODEL)
    parser.add_argument("--dino-device", default="auto")
    parser.add_argument("--target-hint", required=True)
    parser.add_argument("--detection-threshold", type=float, default=None)
    return parser


def dino_worker_main():
    """Run the model process and communicate with the ROS process using JSON lines."""
    from PIL import Image

    args = build_worker_parser().parse_args()
    detector = GroundingDinoDetector(
        args.dino_model,
        args.dino_device,
        args.target_hint,
        args.detection_threshold,
    )
    print(f"READY {detector.device}", flush=True)

    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            if request.get("command") == "quit":
                break
            image = Image.open(request["image"]).convert("RGB")
            payload = detector.detect(image)
            payload["id"] = request_id
            print("RESULT " + json.dumps(payload), flush=True)
        except Exception as exc:
            error = {"status": "error", "error": str(exc), "id": request_id}
            print("RESULT " + json.dumps(error), flush=True)


if "--dino-worker" in sys.argv:
    dino_worker_main()
    raise SystemExit(0)


import cv2


class DinoDetectorProcess:
    """Start DINO on demand, send it frames, and return pixel boxes."""

    def __init__(self, args):
        self.target_hint = args.target_hint
        self.inference_timeout = args.dino_inference_timeout
        self.start_timeout = args.dino_start_timeout
        candidates = [
            args.conda_executable,
            os.environ.get("CONDA_EXE"),
            shutil.which("conda"),
            str(Path.home() / "anaconda3" / "bin" / "conda"),
            str(Path.home() / "anaconda3" / "condabin" / "conda"),
            str(Path.home() / "miniconda3" / "bin" / "conda"),
        ]
        conda = next((item for item in candidates if item and Path(item).is_file()), None)
        if conda is None:
            raise RuntimeError("Cannot find conda in PATH, CONDA_EXE, or a standard install path")

        self.command = [
            conda,
            "run",
            "--no-capture-output",
            "-n",
            args.dino_conda_env,
            "python",
            "-u",
            str(Path(__file__).resolve()),
            "--dino-worker",
            "--dino-model",
            args.dino_model,
            "--dino-device",
            args.dino_device,
            "--target-hint",
            args.target_hint,
        ]
        if args.detection_threshold is not None:
            self.command.extend(("--detection-threshold", str(args.detection_threshold)))
        self.environment = os.environ.copy()
        self.environment.setdefault(
            "HF_HOME", str(PROJECT_ROOT / "checkpoints" / "huggingface")
        )
        self.environment.pop("PYTHONHOME", None)
        self.environment.pop("PYTHONPATH", None)
        if args.allow_model_download:
            self.environment.pop("HF_HUB_OFFLINE", None)
            self.environment.pop("TRANSFORMERS_OFFLINE", None)
        else:
            self.environment["HF_HUB_OFFLINE"] = "1"
            self.environment["TRANSFORMERS_OFFLINE"] = "1"

        self.process = None
        self.temp_dir = tempfile.TemporaryDirectory(prefix="dino_detection_")
        self.frame_path = Path(self.temp_dir.name) / "frame.png"
        self.request_id = 0
        try:
            self._start()
        except Exception:
            self.temp_dir.cleanup()
            raise

    def _start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self.environment,
        )
        if self._read("READY ", self.start_timeout) is None:
            self.release()
            raise RuntimeError("Grounding DINO worker did not become ready")

    def _read(self, prefix, timeout):
        deadline = time.monotonic() + timeout
        while self.process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            readable, _, _ = select.select([self.process.stdout], [], [], remaining)
            if not readable:
                return None
            line = self.process.stdout.readline().strip()
            if line.startswith(prefix):
                return line[len(prefix) :]
        return None

    def detect(self, frame):
        self._start()
        if not cv2.imwrite(str(self.frame_path), frame):
            raise RuntimeError("Cannot write DINO input frame")
        self.request_id += 1
        request = {"id": self.request_id, "image": str(self.frame_path)}
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        response = self._read("RESULT ", self.inference_timeout)
        if response is None:
            raise TimeoutError("Grounding DINO inference timed out")
        result = json.loads(response)
        if result.get("id") != self.request_id:
            raise RuntimeError("DINO response id does not match the request")
        return result

    def release(self):
        """Unload the DINO worker while keeping this tool reusable."""
        process = self.process
        if process is not None and process.poll() is None:
            try:
                process.stdin.write(json.dumps({"command": "quit"}) + "\n")
                process.stdin.flush()
                process.wait(timeout=3.0)
            except BrokenPipeError:
                pass
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2.0)
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=2.0)
        self.process = None

    def close(self):
        self.release()
        self.temp_dir.cleanup()


def validate_detection_args(args):
    """Validate the public configuration used by ``DinoDetectorProcess``."""
    if args.auto_detect_max_depth <= args.stop_distance + args.distance_tolerance:
        raise ValueError("auto-detect-max-depth must be beyond the stop band")
    if min(args.dino_start_timeout, args.dino_inference_timeout, args.redetect_interval) <= 0.0:
        raise ValueError("DINO timeouts and redetect interval must be positive")
    if args.detection_threshold is not None and args.detection_threshold <= 0.0:
        raise ValueError("detection-threshold must be positive")
    if not args.target_hint.strip():
        raise ValueError("--target-hint cannot be empty")
