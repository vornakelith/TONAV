#!/usr/bin/env python3
"""Saved visual diagnostics for DINO, SAM2 and Kalman target estimates."""

from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

try:
    from .output_paths import create_run_directory
except ImportError:  # direct script imports
    from output_paths import create_run_directory


class ApproachVisualizer:
    """Draw and save target-perception results without owning control state."""

    DINO_COLOR = (255, 120, 0)
    SAM2_COLOR = (0, 210, 0)
    KALMAN_COLOR = (0, 220, 255)
    MEASUREMENT_COLOR = (0, 165, 255)
    PREDICTION_COLOR = (255, 110, 0)
    CORRECTION_COLOR = (40, 210, 40)

    def __init__(self, output_root, save_interval=2.0, enabled=True, frame_interval=10):
        if save_interval <= 0.0:
            raise ValueError("visualization save interval must be positive")
        if not isinstance(frame_interval, int) or frame_interval < 1:
            raise ValueError("visualization frame interval must be a positive integer")
        self.enabled = bool(enabled)
        self.save_interval = float(save_interval)
        self.frame_interval = frame_interval
        self.tracking_frames_since_save = 0
        self.aam_updates_since_save = 0
        self.last_tracking_save_time = None
        self.last_aam_cycle_save_time = None
        self.dino_index = 0
        self.tracking_index = 0
        self.aam_cycle_index = 0
        self.ready_index = 0
        self.run_dir = None
        self.dino_dir = None
        self.tracking_dir = None
        self.aam_stages_dir = None
        self.ready_dir = None

        if self.enabled:
            self.run_dir = create_run_directory(output_root)
            self.dino_dir = self.run_dir / "dino"
            self.tracking_dir = self.run_dir / "tracking"
            self.aam_stages_dir = self.run_dir / "aam_stages"
            self.ready_dir = self.run_dir / "ready"
            self.dino_dir.mkdir(parents=True, exist_ok=False)
            self.tracking_dir.mkdir(parents=True, exist_ok=False)
            self.aam_stages_dir.mkdir(parents=True, exist_ok=False)
            self.ready_dir.mkdir(parents=True, exist_ok=False)

    @staticmethod
    def _timestamp_text(wall_time=None):
        timestamp = time.time() if wall_time is None else float(wall_time)
        return datetime.fromtimestamp(timestamp).strftime("%Y%m%d_%H%M%S_%f")[:-3]

    @staticmethod
    def _write(path, image):
        if Path(path).suffix.lower() == ".png":
            parameters = [cv2.IMWRITE_PNG_COMPRESSION, 3]
        else:
            parameters = [cv2.IMWRITE_JPEG_QUALITY, 95]
        if not cv2.imwrite(str(path), image, parameters):
            raise OSError(f"failed to save visualization: {path}")
        return path

    @staticmethod
    def _clamp_xyxy(box, image_shape):
        if box is None or len(box) != 4:
            return None
        height, width = image_shape[:2]
        x0, y0, x1, y1 = [int(round(value)) for value in box]
        x0 = max(0, min(x0, width - 1))
        y0 = max(0, min(y0, height - 1))
        x1 = max(x0 + 1, min(x1, width))
        y1 = max(y0 + 1, min(y1, height))
        return x0, y0, x1, y1

    @classmethod
    def _clamp_xywh(cls, box, image_shape):
        if box is None or len(box) != 4:
            return None
        x, y, width, height = [float(value) for value in box]
        return cls._clamp_xyxy(
            (x, y, x + width, y + height),
            image_shape,
        )

    @staticmethod
    def _draw_label(image, text, origin, color):
        x, y = origin
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.52
        thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, scale, thickness
        )
        top = max(0, y - text_height - baseline - 6)
        right = min(image.shape[1] - 1, x + text_width + 8)
        cv2.rectangle(image, (x, top), (right, y), color, -1)
        cv2.putText(
            image,
            text,
            (x + 4, y - baseline - 2),
            font,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_dashed_rectangle(image, box, color, thickness=2, dash=9, gap=6):
        x0, y0, x1, y1 = box
        for start in range(x0, x1, dash + gap):
            cv2.line(image, (start, y0), (min(start + dash, x1), y0), color, thickness)
            cv2.line(image, (start, y1), (min(start + dash, x1), y1), color, thickness)
        for start in range(y0, y1, dash + gap):
            cv2.line(image, (x0, start), (x0, min(start + dash, y1)), color, thickness)
            cv2.line(image, (x1, start), (x1, min(start + dash, y1)), color, thickness)

    @staticmethod
    def _draw_stage_header(image, title, subtitle, color):
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (image.shape[1], 58), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.82, image, 0.18, 0.0, image)
        cv2.putText(
            image,
            title,
            (14, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            subtitle,
            (14, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _mask_overlay(image, mask, color):
        if mask is None:
            return
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != image.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        if not np.any(mask):
            return
        tint = np.empty_like(image)
        tint[:] = color
        image[mask] = cv2.addWeighted(image[mask], 0.62, tint[mask], 0.38, 0.0)

    def annotate_sam2_measurement(self, frame, bbox, mask):
        """Draw the actual capture-time SAM2 measurement on ``I_tk``."""
        output = frame.copy()
        self._mask_overlay(output, mask, self.MEASUREMENT_COLOR)
        box = self._clamp_xywh(bbox, output.shape)
        if box is not None:
            cv2.rectangle(output, box[:2], box[2:], self.MEASUREMENT_COLOR, 2)
        self._draw_stage_header(
            output,
            "SAM2 Measurement at t_k",
            "capture frame I_tk | propagated mask",
            self.MEASUREMENT_COLOR,
        )
        return output

    def annotate_control_prediction(self, frame, predicted_bbox, delay_seconds):
        """Draw only the current control-rate Kalman prediction on ``I_t``."""
        output = frame.copy()
        box = self._clamp_xywh(predicted_bbox, output.shape)
        if box is not None:
            self._draw_dashed_rectangle(output, box, self.PREDICTION_COLOR, 2)
            center = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            cv2.drawMarker(
                output,
                center,
                self.PREDICTION_COLOR,
                cv2.MARKER_CROSS,
                14,
                2,
            )
        latency_ms = max(float(delay_seconds), 0.0) * 1000.0
        self._draw_stage_header(
            output,
            "Control-Rate Prediction at t",
            f"SAM2 pending | delay Delta t = {latency_ms:.0f} ms",
            self.PREDICTION_COLOR,
        )
        return output

    def annotate_delay_correction(
        self,
        frame,
        predicted_bbox,
        corrected_bbox,
        delay_seconds,
    ):
        """Draw pre-correction and post-correction estimates on current ``I_t``."""
        output = frame.copy()
        predicted = self._clamp_xywh(predicted_bbox, output.shape)
        corrected = self._clamp_xywh(corrected_bbox, output.shape)
        if predicted is not None:
            self._draw_dashed_rectangle(output, predicted, self.PREDICTION_COLOR, 2)
            self._draw_label(
                output,
                "prediction x_t-",
                (predicted[0], min(output.shape[0] - 2, predicted[3] + 22)),
                self.PREDICTION_COLOR,
            )
        if corrected is not None:
            cv2.rectangle(output, corrected[:2], corrected[2:], self.CORRECTION_COLOR, 3)
            self._draw_label(
                output,
                "corrected x_t+",
                (corrected[0], max(80, corrected[1])),
                self.CORRECTION_COLOR,
            )
        if predicted is not None and corrected is not None:
            predicted_center = (
                (predicted[0] + predicted[2]) // 2,
                (predicted[1] + predicted[3]) // 2,
            )
            corrected_center = (
                (corrected[0] + corrected[2]) // 2,
                (corrected[1] + corrected[3]) // 2,
            )
            cv2.arrowedLine(
                output,
                predicted_center,
                corrected_center,
                self.CORRECTION_COLOR,
                3,
                tipLength=0.28,
            )
        latency_ms = max(float(delay_seconds), 0.0) * 1000.0
        self._draw_stage_header(
            output,
            "Delay-Compensated Correction at t",
            f"aligned measurement update | Delta t = {latency_ms:.0f} ms",
            self.CORRECTION_COLOR,
        )
        return output

    def save_aam_cycle(
        self,
        measurement_frame,
        measurement_bbox,
        measurement_mask,
        prediction_frame,
        predicted_bbox,
        correction_frame,
        corrected_bbox,
        delay_seconds,
        monotonic_time=None,
    ):
        """Save one synchronized three-stage asynchronous-estimation cycle."""
        if not self.enabled or predicted_bbox is None or corrected_bbox is None:
            return None
        self.aam_updates_since_save += 1
        if self.last_aam_cycle_save_time is not None and self.aam_updates_since_save < self.frame_interval:
            return None
        current_time = time.monotonic() if monotonic_time is None else float(monotonic_time)
        if (
            self.last_aam_cycle_save_time is not None
            and current_time - self.last_aam_cycle_save_time < self.save_interval
        ):
            return None

        measurement = self.annotate_sam2_measurement(
            measurement_frame,
            measurement_bbox,
            measurement_mask,
        )
        prediction = self.annotate_control_prediction(
            prediction_frame,
            predicted_bbox,
            delay_seconds,
        )
        correction = self.annotate_delay_correction(
            correction_frame,
            predicted_bbox,
            corrected_bbox,
            delay_seconds,
        )
        self.aam_cycle_index += 1
        cycle_dir = self.aam_stages_dir / f"cycle_{self.aam_cycle_index:06d}"
        cycle_dir.mkdir(parents=False, exist_ok=False)
        self._write(cycle_dir / "01_sam2_measurement_tk.png", measurement)
        self._write(cycle_dir / "02_control_rate_prediction_t.png", prediction)
        self._write(cycle_dir / "03_delay_compensated_correction_t.png", correction)

        target_height = min(image.shape[0] for image in (measurement, prediction, correction))
        panels = []
        for image in (measurement, prediction, correction):
            target_width = int(round(image.shape[1] * target_height / image.shape[0]))
            panels.append(cv2.resize(image, (target_width, target_height)))
        self._write(cycle_dir / "aam_three_stage_triptych.png", cv2.hconcat(panels))
        self.last_aam_cycle_save_time = current_time
        self.aam_updates_since_save = 0
        return cycle_dir

    def save_ready(self, frame, bbox, target_depth, pixel_error, wall_time=None):
        """Save a paper-ready AAM endpoint image once READY is reached."""
        if not self.enabled:
            return None
        output = frame.copy()
        box = self._clamp_xywh(bbox, output.shape)
        if box is not None:
            cv2.rectangle(output, box[:2], box[2:], self.CORRECTION_COLOR, 3)
            center = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            cv2.line(output, (center[0], 0), (center[0], output.shape[0]), self.CORRECTION_COLOR, 1, cv2.LINE_AA)
            cv2.line(output, (0, center[1]), (output.shape[1], center[1]), self.CORRECTION_COLOR, 1, cv2.LINE_AA)
        depth_text = "--" if target_depth is None else f"{float(target_depth):.2f} m"
        error_text = "--" if pixel_error is None else f"{float(pixel_error):+.3f}"
        self._draw_stage_header(
            output,
            "AAM-Refined Endpoint | READY",
            f"depth = {depth_text} | alignment error = {error_text}",
            self.CORRECTION_COLOR,
        )
        self.ready_index += 1
        filename = f"ready_{self.ready_index:04d}_{self._timestamp_text(wall_time)}.png"
        return self._write(self.ready_dir / filename, output)

    def annotate_dino(self, frame, bbox_xyxy, label, score=None):
        """Return a copy with the selected DINO object highlighted."""
        output = frame.copy()
        box = self._clamp_xyxy(bbox_xyxy, output.shape)
        if box is None:
            return output
        x0, y0, x1, y1 = box
        cv2.rectangle(output, (x0, y0), (x1, y1), self.DINO_COLOR, 3)
        score_text = "" if score is None else f" {float(score):.2f}"
        self._draw_label(
            output,
            f"DINO: {label}{score_text}",
            (x0, max(22, y0)),
            self.DINO_COLOR,
        )
        cv2.putText(
            output,
            "DINO target selected - starting SAM2...",
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return output

    def save_dino(self, frame, bbox_xyxy, label, score=None, wall_time=None):
        """Annotate one DINO selection and save it immediately."""
        output = self.annotate_dino(frame, bbox_xyxy, label, score)
        if not self.enabled:
            return output, None
        self.dino_index += 1
        filename = (
            f"dino_{self.dino_index:04d}_"
            f"{self._timestamp_text(wall_time)}.jpg"
        )
        return output, self._write(self.dino_dir / filename, output)

    def annotate_tracking(
        self,
        frame,
        sam2_bbox=None,
        kalman_bbox=None,
        sam2_mask=None,
        state="",
        target_depth=None,
    ):
        """Return a copy with SAM2 and Kalman estimates drawn together."""
        output = frame.copy()
        if sam2_mask is not None:
            mask = np.asarray(sam2_mask, dtype=bool)
            if mask.shape != output.shape[:2]:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (output.shape[1], output.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            if np.any(mask):
                tint = np.empty_like(output)
                tint[:] = self.SAM2_COLOR
                output[mask] = cv2.addWeighted(
                    output[mask], 0.70, tint[mask], 0.30, 0.0
                )

        sam2_box = self._clamp_xywh(sam2_bbox, output.shape)
        kalman_box = self._clamp_xywh(kalman_bbox, output.shape)
        if sam2_box is not None:
            x0, y0, x1, y1 = sam2_box
            cv2.rectangle(output, (x0, y0), (x1, y1), self.SAM2_COLOR, 2)
            self._draw_label(
                output,
                "SAM2 tracking",
                (x0, max(22, y0)),
                self.SAM2_COLOR,
            )
        if kalman_box is not None:
            x0, y0, x1, y1 = kalman_box
            cv2.rectangle(output, (x0, y0), (x1, y1), self.KALMAN_COLOR, 2)
            self._draw_label(
                output,
                "Kalman prediction",
                (x0, min(output.shape[0] - 2, y1 + 22)),
                self.KALMAN_COLOR,
            )

        if sam2_box is not None and kalman_box is not None:
            sam2_center = (
                (sam2_box[0] + sam2_box[2]) // 2,
                (sam2_box[1] + sam2_box[3]) // 2,
            )
            kalman_center = (
                (kalman_box[0] + kalman_box[2]) // 2,
                (kalman_box[1] + kalman_box[3]) // 2,
            )
            cv2.arrowedLine(
                output,
                sam2_center,
                kalman_center,
                self.KALMAN_COLOR,
                2,
                tipLength=0.22,
            )

        depth_text = "--" if target_depth is None else f"{target_depth:.3f} m"
        status = f"state={state or '--'}  depth={depth_text}"
        cv2.putText(
            output,
            status,
            (14, output.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return output

    def save_tracking(
        self,
        frame,
        sam2_bbox=None,
        kalman_bbox=None,
        sam2_mask=None,
        state="",
        target_depth=None,
        monotonic_time=None,
        wall_time=None,
    ):
        """Save a combined SAM2/Kalman image at the configured maximum rate."""
        if not self.enabled or (sam2_bbox is None and kalman_bbox is None):
            return None
        self.tracking_frames_since_save += 1
        if self.last_tracking_save_time is not None and self.tracking_frames_since_save < self.frame_interval:
            return None
        current_time = (
            time.monotonic()
            if monotonic_time is None
            else float(monotonic_time)
        )
        if (
            self.last_tracking_save_time is not None
            and current_time - self.last_tracking_save_time
            < self.save_interval
        ):
            return None

        output = self.annotate_tracking(
            frame,
            sam2_bbox=sam2_bbox,
            kalman_bbox=kalman_bbox,
            sam2_mask=sam2_mask,
            state=state,
            target_depth=target_depth,
        )
        self.tracking_index += 1
        filename = (
            f"tracking_{self.tracking_index:06d}_"
            f"{self._timestamp_text(wall_time)}.jpg"
        )
        path = self._write(self.tracking_dir / filename, output)
        self.last_tracking_save_time = current_time
        self.tracking_frames_since_save = 0
        return path


__all__ = ["ApproachVisualizer"]
