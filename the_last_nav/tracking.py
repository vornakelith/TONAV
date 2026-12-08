#!/usr/bin/env python3
"""SAM 2.1 tracking module used by the RGB-D docking controller.

The ROS/Unitree process calls only ``initialize``, ``update`` and ``close``.
SAM 2.1 itself runs in a dedicated ``sam2`` subprocess because the official
SAM 2 package needs a newer Python/Torch stack than ROS Foxy commonly uses.
The worker keeps a bounded live ``SAM2VideoPredictor`` state; OpenCV only
encodes frames and warps the accepted mask into a motion-compensated prompt.
"""

import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np


def _clip_box(box, shape):
    height, width = shape[:2]
    x, y, w, h = [float(value) for value in box]
    x0 = max(0.0, min(x, width - 1.0))
    y0 = max(0.0, min(y, height - 1.0))
    x1 = max(x0 + 1.0, min(x + w, float(width)))
    y1 = max(y0 + 1.0, min(y + h, float(height)))
    return x0, y0, x1, y1


def _mask_box(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [
        float(xs.min()),
        float(ys.min()),
        float(xs.max() - xs.min() + 1),
        float(ys.max() - ys.min() + 1),
    ]


def bbox_iou(first, second):
    """Return IoU for two xywh boxes."""
    if first is None or second is None:
        return 0.0
    ax, ay, aw, ah = [float(value) for value in first]
    bx, by, bw, bh = [float(value) for value in second]
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = max(aw, 0.0) * max(ah, 0.0) + max(bw, 0.0) * max(bh, 0.0) - intersection
    return intersection / union if union > 0.0 else 0.0


def mask_iou(first, second):
    """Return IoU for two boolean masks with matching image coordinates."""
    if first is None or second is None:
        return 0.0
    first = np.asarray(first, dtype=bool)
    second = np.asarray(second, dtype=bool)
    if first.shape != second.shape:
        return 0.0
    union = np.count_nonzero(first | second)
    if union == 0:
        return 0.0
    return np.count_nonzero(first & second) / float(union)


def warp_mask_to_box(mask, source_box, target_box, shape):
    """Scale and translate an accepted mask from source_box to target_box."""
    if mask is None or source_box is None or target_box is None:
        return None
    source_x, source_y, source_w, source_h = [float(value) for value in source_box]
    target_x, target_y, target_w, target_h = [float(value) for value in target_box]
    if min(source_w, source_h, target_w, target_h) <= 0.0:
        return None
    scale_x = target_w / source_w
    scale_y = target_h / source_h
    transform = np.asarray(
        [
            [scale_x, 0.0, target_x - source_x * scale_x],
            [0.0, scale_y, target_y - source_y * scale_y],
        ],
        dtype=np.float32,
    )
    height, width = shape[:2]
    return cv2.warpAffine(
        np.asarray(mask, dtype=np.uint8),
        transform,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)


def motion_compensated_box(
    predicted_center,
    source_box,
    source_depth,
    predicted_depth,
    shape,
    *,
    min_scale=0.5,
    max_scale=2.0,
):
    """Move and depth-scale an xywh box around a predicted image center."""
    if source_box is None:
        return None
    x, y, width, height = [float(value) for value in source_box]
    if predicted_center is None:
        predicted_center = (x + 0.5 * width, y + 0.5 * height)
    scale = 1.0
    if (
        source_depth is not None
        and predicted_depth is not None
        and source_depth > 0.0
        and predicted_depth > 0.0
    ):
        scale = float(np.clip(source_depth / predicted_depth, min_scale, max_scale))
    width *= scale
    height *= scale
    center_x, center_y = [float(value) for value in predicted_center]
    frame_height, frame_width = shape[:2]
    width = min(max(width, 2.0), float(frame_width))
    height = min(max(height, 2.0), float(frame_height))
    x = min(max(center_x - 0.5 * width, 0.0), frame_width - width)
    y = min(max(center_y - 0.5 * height, 0.0), frame_height - height)
    return x, y, width, height


def validate_tracking_candidate(
    candidate_box,
    predicted_box,
    candidate_depth=None,
    predicted_depth=None,
    *,
    min_iou=0.08,
    max_center_distance=0.85,
    min_area_ratio=0.35,
    max_area_ratio=2.8,
    max_depth_relative_change=0.35,
):
    """Apply geometry and depth gates to a proposed xywh tracking box."""
    if candidate_box is None or predicted_box is None:
        return False, "missing candidate or prediction"
    cx, cy, cw, ch = [float(value) for value in candidate_box]
    px, py, pw, ph = [float(value) for value in predicted_box]
    if min(cw, ch, pw, ph) <= 0.0:
        return False, "non-positive box size"
    overlap = bbox_iou(candidate_box, predicted_box)
    if overlap < min_iou:
        return False, f"box IoU {overlap:.3f} < {min_iou:.3f}"
    center_distance = math.hypot(
        (cx + 0.5 * cw) - (px + 0.5 * pw),
        (cy + 0.5 * ch) - (py + 0.5 * ph),
    ) / max(math.hypot(pw, ph), 1.0)
    if center_distance > max_center_distance:
        return False, (
            f"normalized center distance {center_distance:.3f} "
            f"> {max_center_distance:.3f}"
        )
    area_ratio = (cw * ch) / max(pw * ph, 1.0)
    if not min_area_ratio <= area_ratio <= max_area_ratio:
        return False, (
            f"area ratio {area_ratio:.3f} outside "
            f"[{min_area_ratio:.3f}, {max_area_ratio:.3f}]"
        )
    if (
        candidate_depth is not None
        and predicted_depth is not None
        and predicted_depth > 0.0
    ):
        relative_change = abs(candidate_depth - predicted_depth) / predicted_depth
        if relative_change > max_depth_relative_change:
            return False, (
                f"depth change {relative_change:.3f} "
                f"> {max_depth_relative_change:.3f}"
            )
    return True, (
        f"IoU={overlap:.3f} center={center_distance:.3f} "
        f"area={area_ratio:.3f}"
    )


class _SAM2Model:
    """Live SAM2 video propagation. Only instantiated inside the worker."""

    def __init__(
        self,
        checkpoint,
        model_config,
        device,
        min_score,
        correction_iou,
        correction_mask_iou,
    ):
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        import sam2.sam2_video_predictor as video_predictor_module

        # The public propagation API wraps even a one-frame live update in tqdm.
        # Disable that progress bar inside this JSON-line worker.
        video_predictor_module.tqdm = lambda iterable, **_kwargs: iterable

        checkpoint = Path(checkpoint).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"SAM 2.1 checkpoint not found: {checkpoint}. "
                "Pass --sam2-checkpoint or download a sam2.1_hiera checkpoint."
            )
        self.torch = torch
        self.device = self._select_device(torch, device)
        self.min_score = float(min_score)
        self.correction_iou = float(correction_iou)
        self.correction_mask_iou = float(correction_mask_iou)
        self.predictor = build_sam2_video_predictor(
            model_config,
            str(checkpoint),
            device=self.device,
            apply_postprocessing=False,
            hydra_overrides_extra=[
                "++model.add_all_frames_to_correct_as_cond=true",
            ],
        )
        self.state = None
        self.frame_index = -1
        self.pruned_before = 0
        self.object_id = 1
        self.last_result_frame = None
        self.image_mean = torch.tensor(
            (0.485, 0.456, 0.406), dtype=torch.float32
        )[:, None, None]
        self.image_std = torch.tensor(
            (0.229, 0.224, 0.225), dtype=torch.float32
        )[:, None, None]

    @staticmethod
    def _select_device(torch, requested):
        if requested and requested != "auto":
            return requested
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _autocast(self):
        if self.device.startswith("cuda") and self.torch.cuda.is_available():
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)
        from contextlib import nullcontext

        return nullcontext()

    def _frame_tensor(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb,
            (self.predictor.image_size, self.predictor.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        tensor = self.torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
        return (tensor - self.image_mean) / self.image_std

    def _new_state(self, frame):
        height, width = frame.shape[:2]
        compute_device = self.torch.device(self.device)
        return {
            "images": [self._frame_tensor(frame)],
            "num_frames": 1,
            "offload_video_to_cpu": True,
            "offload_state_to_cpu": False,
            "video_height": height,
            "video_width": width,
            "device": compute_device,
            "storage_device": compute_device,
            "point_inputs_per_obj": {},
            "mask_inputs_per_obj": {},
            "cached_features": {},
            "constants": {},
            "obj_id_to_idx": OrderedDict(),
            "obj_idx_to_id": OrderedDict(),
            "obj_ids": [],
            "output_dict_per_obj": {},
            "temp_output_dict_per_obj": {},
            "frames_tracked_per_obj": {},
        }

    def _append_frame(self, frame):
        height, width = frame.shape[:2]
        if (
            height != self.state["video_height"]
            or width != self.state["video_width"]
        ):
            raise ValueError("SAM2 live stream resolution changed")
        self.state["images"].append(self._frame_tensor(frame))
        self.state["num_frames"] = len(self.state["images"])
        self.frame_index += 1

    def _propagate_current(self):
        with self.torch.inference_mode(), self._autocast():
            outputs = self.predictor.propagate_in_video(
                self.state,
                start_frame_idx=self.frame_index,
                max_frame_num_to_track=1,
            )
            output_frame, object_ids, mask_logits = next(outputs)
        if output_frame != self.frame_index or self.object_id not in object_ids:
            return None
        object_position = object_ids.index(self.object_id)
        mask = (
            mask_logits[object_position, 0]
            .detach()
            .to("cpu")
            .numpy()
            > 0.0
        )
        bbox = _mask_box(mask)
        score = self._object_score(self.frame_index)
        if bbox is None or score < self.min_score:
            return None
        return bbox, score, mask

    def _object_score(self, frame_index):
        obj_idx = self.state["obj_id_to_idx"][self.object_id]
        output = self.state["output_dict_per_obj"][obj_idx]
        current = output["cond_frame_outputs"].get(frame_index)
        if current is None:
            current = output["non_cond_frame_outputs"].get(frame_index)
        if current is None:
            return 0.0
        logits = current.get("object_score_logits")
        if logits is None:
            return 1.0
        return float(logits.detach().float().sigmoid().reshape(-1)[0].cpu())

    @staticmethod
    def _mask_center(mask):
        if mask is None:
            return None
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return None
        return [float(np.median(xs)), float(np.median(ys))]

    def _correct_current(self, predicted_box, prompt_mask):
        x0, y0, x1, y1 = _clip_box(predicted_box, (
            self.state["video_height"],
            self.state["video_width"],
        ))
        center = self._mask_center(prompt_mask)
        points = None if center is None else [center]
        labels = None if center is None else [1]
        with self.torch.inference_mode(), self._autocast():
            self.predictor.add_new_points_or_box(
                self.state,
                frame_idx=self.frame_index,
                obj_id=self.object_id,
                points=points,
                labels=labels,
                box=[x0, y0, x1, y1],
                clear_old_points=True,
            )
        return self._propagate_current()

    def initialize(self, frame, box):
        self.state = self._new_state(frame)
        self.frame_index = 0
        self.pruned_before = 0
        prompt_box = np.asarray(_clip_box(box, frame.shape), dtype=np.float32)
        with self.torch.inference_mode(), self._autocast():
            self.predictor.add_new_points_or_box(
                self.state,
                frame_idx=0,
                obj_id=self.object_id,
                box=prompt_box,
            )
        result = self._propagate_current()
        self.last_result_frame = 0 if result is not None else None
        return result

    def update(self, frame, predicted_box=None, prompt_mask=None):
        if self.state is None:
            raise RuntimeError("SAM2 video state is not initialized")
        self._append_frame(frame)
        result = self._propagate_current()
        if result is not None and predicted_box is not None:
            propagated_box, _score, propagated_mask = result
            needs_correction = bbox_iou(propagated_box, predicted_box) < self.correction_iou
            if prompt_mask is not None:
                needs_correction = needs_correction or (
                    mask_iou(propagated_mask, prompt_mask)
                    < self.correction_mask_iou
                )
            if needs_correction:
                corrected = self._correct_current(predicted_box, prompt_mask)
                if corrected is not None:
                    result = corrected
        self.last_result_frame = self.frame_index
        if result is None:
            self.reject_last()
        self._prune_history()
        return result

    def reject_last(self):
        """Remove a rejected candidate so it cannot contaminate video memory."""
        if self.state is None or self.last_result_frame is None:
            return
        frame_index = self.last_result_frame
        for obj_idx, output in self.state["output_dict_per_obj"].items():
            output["cond_frame_outputs"].pop(frame_index, None)
            output["non_cond_frame_outputs"].pop(frame_index, None)
            self.state["temp_output_dict_per_obj"][obj_idx][
                "cond_frame_outputs"
            ].pop(frame_index, None)
            self.state["temp_output_dict_per_obj"][obj_idx][
                "non_cond_frame_outputs"
            ].pop(frame_index, None)
            self.state["frames_tracked_per_obj"][obj_idx].pop(frame_index, None)
            self.state["point_inputs_per_obj"][obj_idx].pop(frame_index, None)
            self.state["mask_inputs_per_obj"][obj_idx].pop(frame_index, None)
        self.last_result_frame = None

    def _prune_history(self, keep_frames=16):
        """Bound CPU images and non-conditioning memory for a live stream."""
        discard_before = self.frame_index - keep_frames
        for index in range(self.pruned_before, max(0, discard_before)):
            self.state["images"][index] = None
        self.pruned_before = max(self.pruned_before, discard_before)
        for obj_idx, output in self.state["output_dict_per_obj"].items():
            for index in list(output["non_cond_frame_outputs"]):
                if index < discard_before:
                    output["non_cond_frame_outputs"].pop(index, None)
                    self.state["frames_tracked_per_obj"][obj_idx].pop(index, None)
            for index in list(output["cond_frame_outputs"]):
                if index != 0 and index < discard_before:
                    output["cond_frame_outputs"].pop(index, None)
                    self.state["point_inputs_per_obj"][obj_idx].pop(index, None)
                    self.state["mask_inputs_per_obj"][obj_idx].pop(index, None)
                    self.state["frames_tracked_per_obj"][obj_idx].pop(index, None)


def _worker_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam2-worker", action="store_true")
    parser.add_argument("--sam2-checkpoint", required=True)
    parser.add_argument("--sam2-config", required=True)
    parser.add_argument("--sam2-device", default="auto")
    parser.add_argument("--sam2-min-score", type=float, default=0.15)
    parser.add_argument("--sam2-correction-iou", type=float, default=0.20)
    parser.add_argument("--sam2-correction-mask-iou", type=float, default=0.10)
    args = parser.parse_args()
    model = _SAM2Model(
        args.sam2_checkpoint,
        args.sam2_config,
        args.sam2_device,
        args.sam2_min_score,
        args.sam2_correction_iou,
        args.sam2_correction_mask_iou,
    )
    print("READY", flush=True)
    for line in iter(sys.stdin.readline, ""):
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            if request.get("command") == "quit":
                break
            if request.get("command") == "reject":
                model.reject_last()
                print(
                    "RESULT "
                    + json.dumps({"status": "rejected", "id": request_id}),
                    flush=True,
                )
                continue
            frame = cv2.imread(request["image"], cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError("SAM2 worker cannot read frame")
            if request.get("command") == "initialize":
                result = model.initialize(frame, request["bbox"])
            else:
                prompt_mask = None
                prompt_mask_path = request.get("prompt_mask")
                if prompt_mask_path:
                    prompt_mask = cv2.imread(prompt_mask_path, cv2.IMREAD_GRAYSCALE)
                    prompt_mask = None if prompt_mask is None else prompt_mask > 0
                result = model.update(
                    frame,
                    request.get("predicted_bbox"),
                    prompt_mask,
                )
            if result is None:
                payload = {"status": "lost"}
            else:
                bbox, score, mask = result
                mask_path = request["mask"]
                if not cv2.imwrite(mask_path, mask.astype(np.uint8) * 255):
                    raise RuntimeError("SAM2 worker cannot write mask")
                payload = {
                    "status": "tracked",
                    "bbox": bbox,
                    "score": score,
                    "mask": mask_path,
                }
            payload["id"] = request_id
            print("RESULT " + json.dumps(payload), flush=True)
        except Exception as exc:
            print(
                "RESULT "
                + json.dumps({"status": "error", "error": str(exc), "id": request_id}),
                flush=True,
            )


if "--sam2-worker" in sys.argv:
    _worker_main()
    raise SystemExit(0)


class SAM2Tracker:
    """ROS-side proxy for one SAM 2.1 target."""

    def __init__(
        self,
        checkpoint,
        model_config="configs/sam2.1/sam2.1_hiera_s.yaml",
        device="auto",
        min_score=0.15,
        correction_iou=0.20,
        correction_mask_iou=0.10,
        conda_environment="sam2",
        conda_executable="",
        startup_timeout=120.0,
        inference_timeout=10.0,
    ):
        self.checkpoint = str(Path(checkpoint).expanduser())
        self.model_config = model_config
        self.device = device
        self.min_score = min_score
        self.inference_timeout = inference_timeout
        self.process = None
        self.temp_dir = tempfile.TemporaryDirectory(prefix="sam2_tracking_")
        self.frame_path = Path(self.temp_dir.name) / "frame.png"
        self.mask_path = Path(self.temp_dir.name) / "mask.png"
        self.prompt_mask_path = Path(self.temp_dir.name) / "prompt_mask.png"
        self.request_id = 0
        self.bbox = None
        self.mask = None
        self.pending_bbox = None
        self.pending_mask = None
        self.pending_score = None
        self.last_inference_seconds = 0.0
        self._outstanding_request = None

        candidates = [
            conda_executable,
            shutil.which("conda"),
            str(Path.home() / "anaconda3/bin/conda"),
            str(Path.home() / "anaconda3/condabin/conda"),
            str(Path.home() / "miniconda3/bin/conda"),
        ]
        conda = next((item for item in candidates if item and Path(item).is_file()), None)
        if conda is None:
            self.close()
            raise RuntimeError("Cannot find conda for SAM2; pass --sam2-conda-executable")
        command = [
            conda,
            "run",
            "--no-capture-output",
            "-n",
            conda_environment,
            "python",
            "-u",
            str(Path(__file__).resolve()),
            "--sam2-worker",
            "--sam2-checkpoint",
            self.checkpoint,
            "--sam2-config",
            self.model_config,
            "--sam2-device",
            self.device,
            "--sam2-min-score",
            str(self.min_score),
            "--sam2-correction-iou",
            str(correction_iou),
            "--sam2-correction-mask-iou",
            str(correction_mask_iou),
        ]
        environment = os.environ.copy()
        environment.pop("PYTHONHOME", None)
        environment.pop("PYTHONPATH", None)
        environment.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / "checkpoints/huggingface"))
        self.process = subprocess.Popen(
            command,
            cwd=str(Path(__file__).resolve().parent.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=environment,
        )
        if self._read("READY", startup_timeout) is None:
            self.close()
            raise RuntimeError("SAM 2.1 worker did not become ready")

    def _read(self, prefix, timeout):
        if timeout <= 0.0:
            if self.process.poll() is not None:
                return None
            readable, _, _ = select.select([self.process.stdout], [], [], 0.0)
            if not readable:
                return None
            line = self.process.stdout.readline().strip()
            return line[len(prefix) :].strip() if line.startswith(prefix) else None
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
                return line[len(prefix) :].strip()
        return None

    def _begin_request(
        self,
        command,
        frame=None,
        bbox=None,
        predicted_bbox=None,
        prompt_mask=None,
    ):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("SAM 2.1 worker exited")
        if self._outstanding_request is not None:
            raise RuntimeError("SAM 2.1 already has an outstanding request")
        self.request_id += 1
        request = {"id": self.request_id, "command": command}
        if frame is not None:
            if not cv2.imwrite(str(self.frame_path), frame):
                raise RuntimeError("Cannot write SAM2 input frame")
            request.update(
                {
                    "image": str(self.frame_path),
                    "mask": str(self.mask_path),
                }
            )
        if bbox is not None:
            request["bbox"] = list(bbox)
        if predicted_bbox is not None:
            request["predicted_bbox"] = list(predicted_bbox)
        if prompt_mask is not None:
            if not cv2.imwrite(
                str(self.prompt_mask_path),
                np.asarray(prompt_mask, dtype=np.uint8) * 255,
            ):
                raise RuntimeError("Cannot write motion-compensated SAM2 prompt mask")
            request["prompt_mask"] = str(self.prompt_mask_path)
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        self._outstanding_request = {
            "id": self.request_id,
            "command": command,
            "started": time.monotonic(),
        }

    def _finish_request(self, timeout):
        if self._outstanding_request is None:
            raise RuntimeError("SAM 2.1 has no outstanding request")
        response = self._read("RESULT ", timeout)
        if response is None:
            return None
        result = json.loads(response)
        request = self._outstanding_request
        if result.get("id") != request["id"]:
            raise RuntimeError("SAM 2.1 response id does not match request")
        self.last_inference_seconds = time.monotonic() - request["started"]
        self._outstanding_request = None
        if result.get("status") == "error":
            raise RuntimeError(result.get("error", "SAM 2.1 worker failed"))
        return result

    def _request(
        self,
        command,
        frame=None,
        bbox=None,
        predicted_bbox=None,
        prompt_mask=None,
    ):
        self._begin_request(
            command,
            frame=frame,
            bbox=bbox,
            predicted_bbox=predicted_bbox,
            prompt_mask=prompt_mask,
        )
        result = self._finish_request(self.inference_timeout)
        if result is None:
            raise TimeoutError("SAM 2.1 inference timed out")
        return result

    def initialize(self, frame, bbox):
        result = self._request("initialize", frame=frame, bbox=bbox)
        if result.get("status") != "tracked":
            return False
        self.bbox = tuple(result["bbox"])
        self.mask = self._read_result_mask(result)
        self.pending_bbox = None
        self.pending_mask = None
        self.pending_score = None
        return True

    def _read_result_mask(self, result):
        mask = cv2.imread(result["mask"], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError("Cannot read SAM 2.1 output mask")
        return mask > 0

    def update(self, frame, predicted_bbox=None):
        if not self.start_update(frame, predicted_bbox=predicted_bbox):
            return False, None
        result = self._finish_request(self.inference_timeout)
        if result is None:
            raise TimeoutError("SAM 2.1 inference timed out")
        return self._apply_update_result(result)

    def start_update(self, frame, predicted_bbox=None):
        """Submit one video frame without blocking the caller."""
        if self.bbox is None:
            return False
        prompt_mask = warp_mask_to_box(
            self.mask,
            self.bbox,
            predicted_bbox,
            frame.shape,
        )
        self._begin_request(
            "update",
            frame=frame,
            predicted_bbox=predicted_bbox,
            prompt_mask=prompt_mask,
        )
        return True

    def poll_update(self):
        """Return ``None`` while inference runs, otherwise ``(ok, bbox)``."""
        if self._outstanding_request is None:
            return None
        result = self._finish_request(0.0)
        if result is None:
            if self.inference_age > self.inference_timeout:
                raise TimeoutError("SAM 2.1 inference timed out")
            return None
        return self._apply_update_result(result)

    def _apply_update_result(self, result):
        if result.get("status") != "tracked":
            self.pending_bbox = None
            self.pending_mask = None
            self.pending_score = None
            return False, None
        self.pending_bbox = tuple(result["bbox"])
        self.pending_mask = self._read_result_mask(result)
        self.pending_score = float(result.get("score", 0.0))
        return True, self.pending_bbox

    @property
    def inference_pending(self):
        return self._outstanding_request is not None

    @property
    def inference_age(self):
        if self._outstanding_request is None:
            return 0.0
        return time.monotonic() - self._outstanding_request["started"]

    def accept_update(self):
        """Commit the pending mask only after external consistency validation."""
        if self.pending_bbox is None or self.pending_mask is None:
            return False
        self.bbox = self.pending_bbox
        self.mask = self.pending_mask
        self.pending_bbox = None
        self.pending_mask = None
        self.pending_score = None
        return True

    def reject_update(self):
        """Reject and remove the pending frame from the SAM2 temporal memory."""
        if self.pending_bbox is not None or self.pending_mask is not None:
            self._request("reject")
        self.pending_bbox = None
        self.pending_mask = None
        self.pending_score = None

    def close(self):
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.stdin.write(json.dumps({"command": "quit"}) + "\n")
                self.process.stdin.flush()
                self.process.wait(timeout=3.0)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.terminate()
        if self.temp_dir is not None:
            self.temp_dir.cleanup()
        self.process = None
        self.mask = None
        self.pending_mask = None
        self.pending_bbox = None
        self.pending_score = None
        self._outstanding_request = None
