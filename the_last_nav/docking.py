#!/usr/bin/env python3
"""Near-field visual docking algorithm and ROS node for a Unitree Go2.

This node intentionally does not import or modify InternNav.  Run InternNav for
coarse navigation, stop its real-world client, and then run this node for the
last approximately 0.5--1.5 metres.

DINO selects the target once. A SAM 2.1 tracker keeps the target mask and box
in view, aligned depth estimates range, and a small state machine first aligns
the base and then approaches slowly. Motion is disabled unless both --execute
is present and SPACE has armed the controller.
"""

import json
import math
import time
from enum import Enum, auto

import cv2
import numpy as np
try:
    from tracking import (
        SAM2Tracker,
        motion_compensated_box,
        validate_tracking_candidate,
    )
    from target_kalman import OperationPointKalmanFilter, camera_pose_from_planar_odom
    from low_level_control import LowLevelControl
    from visualization import ApproachVisualizer
except ModuleNotFoundError:  # package-style imports
    from the_last_nav.tracking import (
        SAM2Tracker,
        motion_compensated_box,
        validate_tracking_candidate,
    )
    from the_last_nav.low_level_control import LowLevelControl
    from the_last_nav.target_kalman import (
        OperationPointKalmanFilter,
        camera_pose_from_planar_odom,
    )
    from the_last_nav.visualization import ApproachVisualizer

try:
    import rclpy
    from rclpy.node import Node
except (ImportError, ModuleNotFoundError):
    # Keep helper functions and argument parsing usable from InternVLA Python.
    # The executable entry points re-exec with the ROS interpreter first.
    rclpy = None

    class Node:  # pragma: no cover - only reached outside a ROS installation
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError(
                'ROS2 is unavailable in this Python interpreter; run the controller '
                'with the ROS Foxy Python (or use execute.py, which re-execs it).'
            )


class DockState(Enum):
    WAIT_TARGET = auto()
    ALIGN = auto()
    APPROACH = auto()
    READY = auto()
    FAULT = auto()


def clamp(value, low, high):
    return max(low, min(high, value))


class NearFieldDockingNode(Node):
    """Automatic DINO/SAM2 RGB-D docking node."""

    def __init__(
        self,
        args,
        target_detector=None,
        tracker_factory=SAM2Tracker,
        target_filter_factory=OperationPointKalmanFilter,
        low_level_factory=LowLevelControl,
    ):
        super().__init__('near_field_docking')
        if target_detector is None:
            raise ValueError('NearFieldDockingNode requires a DINO target detector')
        self.args = args
        self.target_detector = target_detector
        self.tracker_factory = tracker_factory
        self.target_filter_factory = target_filter_factory
        self.low_level = low_level_factory(self, args)
        self.state = DockState.WAIT_TARGET
        self.fault_reason = ''
        self.execute_armed = False
        self.safety_paused = False
        self.shutdown_requested = False
        # Keep acquiring frames while auto exposure settles.  Scheduling the
        # first detection instead of sleeping here ensures DINO receives a new
        # post-warmup frame rather than the dark frame captured at startup.
        self.next_detection_time = time.monotonic() + args.camera_warmup_time
        self.detection_attempts = 0
        self.pending_auto_arm = False
        self.target_locked_time = None
        self.target_pub = None
        self.target_message_type = None
        self.dino_bbox = None
        self.dino_label = ''
        self.dino_score = None
        self.dino_display_until = 0.0

        from std_msgs.msg import String

        self.target_message_type = String
        self.target_pub = self.create_publisher(String, args.target_topic, 10)

        self.tracker = None
        self.bbox = None
        self.latest_frame = None
        self.has_valid_target_measurement = False
        self.lost_frames = 0
        self.invalid_depth_frames = 0
        self.stable_frames = 0
        self.tracking_stable_frames = 0
        self.last_target_depth = None
        self.last_target_valid_ratio = 0.0
        self.tracking_gate_detail = 'not initialized'
        self.sam2_request_context = None
        self.sam2_latency_seconds = 0.0
        self.kalman_prediction_bbox = None
        self.ready_visualization_saved = False
        self.creep_cycle_start = None
        self.creep_paused = False
        self.target_filter = self.target_filter_factory(
            args.camera_fx,
            args.camera_fy,
            args.camera_cx,
            args.camera_cy,
            acceleration_std=args.kf_acceleration_std,
            pixel_std=args.kf_pixel_std,
            depth_std=args.kf_depth_std,
            gate_threshold=args.kf_gate_threshold,
        )
        self.last_log_time = 0.0
        self.visualization_error_reported = False
        try:
            self.visualizer = ApproachVisualizer(
                args.visualization_output_dir,
                save_interval=args.visualization_save_interval,
                enabled=args.save_visualizations,
                frame_interval=args.visualization_frame_interval,
            )
        except OSError as exc:
            self.get_logger().warning(
                f'Cannot create visualization output directory: {exc}; '
                'image saving disabled'
            )
            self.visualization_error_reported = True
            self.visualizer = ApproachVisualizer(
                args.visualization_output_dir,
                save_interval=args.visualization_save_interval,
                enabled=False,
                frame_interval=args.visualization_frame_interval,
            )

        cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)

        self.timer = self.create_timer(1.0 / args.control_hz, self._step)
        self.get_logger().info(
            f'Near-field docking ready. Detecting {target_detector.target_hint!r}; '
            'R retries detection, Q quits.'
        )
        if args.camera_warmup_time > 0.0:
            self.get_logger().info(
                f'Warming camera for {args.camera_warmup_time:.1f} s before DINO detection'
            )
        if self.visualizer.run_dir is not None:
            self.get_logger().info(
                f'Perception visualizations: {self.visualizer.run_dir}'
            )
        if not args.execute:
            self.get_logger().warning('DRY RUN: --execute was not supplied; non-zero commands will not be published.')

    def _initialize_tracker(self, roi):
        if self.latest_frame is None:
            raise RuntimeError('cannot initialize SAM2 before receiving a frame')
        height, width = self.latest_frame.shape[:2]
        x, y, w, h = [int(value) for value in roi]
        x = int(clamp(x, 0, width - 1))
        y = int(clamp(y, 0, height - 1))
        w = int(clamp(w, 1, width - x))
        h = int(clamp(h, 1, height - y))
        if w < 20 or h < 20:
            self.get_logger().warning('Selected ROI is too small')
            return

        self._publish_stop(force=True)
        self.execute_armed = False
        self.safety_paused = False
        if self.tracker is None:
            self.tracker = self.tracker_factory(
                checkpoint=self.args.sam2_checkpoint,
                model_config=self.args.sam2_config,
                device=self.args.sam2_device,
                min_score=self.args.sam2_min_score,
                correction_iou=self.args.sam2_correction_iou,
                correction_mask_iou=self.args.sam2_correction_mask_iou,
                conda_environment=self.args.sam2_conda_env,
                conda_executable=self.args.sam2_conda_executable,
            )
        initialized = self.tracker.initialize(self.latest_frame, (x, y, w, h))
        if not initialized:
            self._set_fault('tracker initialization failed')
            return
        self.bbox = tuple(self.tracker.bbox)
        self.target_filter.reset()
        self.has_valid_target_measurement = False
        self.lost_frames = 0
        self.invalid_depth_frames = 0
        self.stable_frames = 0
        self.tracking_stable_frames = 0
        self.last_target_depth = None
        self.last_target_valid_ratio = 0.0
        self.tracking_gate_detail = 'waiting for stable tracking'
        self.sam2_request_context = None
        self.sam2_latency_seconds = 0.0
        self.kalman_prediction_bbox = None
        self.ready_visualization_saved = False
        self.creep_cycle_start = None
        self.creep_paused = False
        self.fault_reason = ''
        self.state = DockState.ALIGN
        self.get_logger().info(f'Target selected by SAM 2.1: roi={self.bbox}; press SPACE to arm')

    def _reset_target(self, delay=0.0, reset_attempts=True):
        """Stop motion, release the tracked target and schedule a new detection."""
        self.execute_armed = False
        self.safety_paused = False
        self._publish_stop(force=True)
        if self.tracker is not None:
            self.tracker.close()
        self.tracker = None
        self.bbox = None
        self.target_filter.reset()
        self.has_valid_target_measurement = False
        self.lost_frames = 0
        self.invalid_depth_frames = 0
        self.stable_frames = 0
        self.tracking_stable_frames = 0
        self.last_target_depth = None
        self.last_target_valid_ratio = 0.0
        self.tracking_gate_detail = 'target reset'
        self.sam2_request_context = None
        self.sam2_latency_seconds = 0.0
        self.kalman_prediction_bbox = None
        self.ready_visualization_saved = False
        self.fault_reason = ''
        self.state = DockState.WAIT_TARGET
        self.pending_auto_arm = False
        self.target_locked_time = None
        self.dino_bbox = None
        self.dino_label = ''
        self.dino_score = None
        self.dino_display_until = 0.0
        if reset_attempts:
            self.detection_attempts = 0
        self.next_detection_time = time.monotonic() + delay

    def _retry_target_detection(self, reason):
        self.get_logger().warning(reason)
        if (
            self.args.max_detection_attempts
            and self.detection_attempts >= self.args.max_detection_attempts
        ):
            self._set_fault('Target detection attempts exhausted; press R to retry')
        else:
            self.next_detection_time = time.monotonic() + self.args.redetect_interval

    @staticmethod
    def _tracking_roi(result, frame):
        """Clamp a detector result to a SAM2-friendly image ROI."""
        x, y, width, height = [int(round(value)) for value in result['tracker_xywh']]
        minimum = 32
        if width < minimum or height < minimum:
            center_x, center_y = x + width // 2, y + height // 2
            width, height = max(width, minimum), max(height, minimum)
            x, y = center_x - width // 2, center_y - height // 2
        frame_height, frame_width = frame.shape[:2]
        x = max(0, min(x, frame_width - 1))
        y = max(0, min(y, frame_height - 1))
        width = max(1, min(width, frame_width - x))
        height = max(1, min(height, frame_height - y))
        return x, y, width, height

    def _show_dino_detection(self, result, frame):
        """Show exactly what DINO selected before SAM2 initialization blocks."""
        box = result.get('bbox_xyxy')
        if not box or len(box) != 4:
            return
        frame_height, frame_width = frame.shape[:2]
        x0, y0, x1, y1 = [int(round(value)) for value in box]
        x0 = int(clamp(x0, 0, frame_width - 1))
        y0 = int(clamp(y0, 0, frame_height - 1))
        x1 = int(clamp(x1, x0 + 1, frame_width))
        y1 = int(clamp(y1, y0 + 1, frame_height))
        self.dino_bbox = (x0, y0, x1 - x0, y1 - y0)
        self.dino_label = str(result.get('label') or self.target_detector.target_hint)
        score = result.get('score')
        self.dino_score = None if score is None else float(score)
        self.dino_display_until = time.monotonic() + 3.0

        try:
            preview, saved_path = self.visualizer.save_dino(
                frame,
                (x0, y0, x1, y1),
                self.dino_label,
                self.dino_score,
            )
            if saved_path is not None:
                self.get_logger().info(
                    f'Saved DINO visualization: {saved_path}'
                )
        except (OSError, ValueError, cv2.error) as exc:
            preview = self.visualizer.annotate_dino(
                frame,
                (x0, y0, x1, y1),
                self.dino_label,
                self.dino_score,
            )
            if not self.visualization_error_reported:
                self.get_logger().warning(
                    f'Cannot save perception visualization: {exc}'
                )
                self.visualization_error_reported = True
        cv2.imshow(self.args.window_name, preview)
        cv2.waitKey(1)

    def _valid_initial_target_depth(self, roi, frame, depth):
        depth_roi = self._map_rgb_roi_to_depth(
            roi, frame.shape, depth.shape, inner_scale=self.args.depth_inner_scale
        )
        target_depth, valid_ratio = self._robust_depth(depth, depth_roi)
        if target_depth is None:
            return False, 'invalid target depth'
        if target_depth < self.args.stop_distance - self.args.distance_tolerance:
            return False, f'target already too close ({target_depth:.2f} m)'
        if target_depth > self.args.auto_detect_max_depth:
            return False, f'target beyond detection range ({target_depth:.2f} m)'
        return True, f'depth={target_depth:.2f} m valid={valid_ratio:.2f}'

    def _detect_target(self, frame, depth):
        """Ask the injected detector for an ROI, validate it and initialize SAM2."""
        self.detection_attempts += 1
        self._publish_stop(force=True)
        try:
            result = self.target_detector.detect(frame)
        except Exception as exc:
            self._retry_target_detection(f'Target detection failed: {exc}')
            return

        if result.get('status') != 'selected' or not result.get('tracker_xywh'):
            self._retry_target_detection(
                f'No reliable {self.target_detector.target_hint!r}: {result}'
            )
            return
        roi = self._tracking_roi(result, frame)
        self._show_dino_detection(result, frame)
        valid, depth_detail = self._valid_initial_target_depth(roi, frame, depth)
        if not valid:
            self._retry_target_detection(
                f'Detected target rejected by RGB-D: {depth_detail}, roi={roi}'
            )
            return

        # DINO is needed only to select the initial box. Release its model
        # before SAM2 starts so the two workers do not occupy GPU memory at
        # the same time. The detector can start itself again after a loss.
        release_detector = getattr(self.target_detector, 'release', None)
        if release_detector is not None:
            release_detector()

        self.latest_frame = frame
        try:
            self._initialize_tracker(roi)
        except Exception as exc:
            self._reset_target(
                self.args.redetect_interval, reset_attempts=False
            )
            self._retry_target_detection(f'Tracker initialization failed: {exc}')
            return
        if self.tracker is None or self.state == DockState.FAULT:
            self._reset_target(
                self.args.redetect_interval, reset_attempts=False
            )
            self._retry_target_detection('Tracker rejected the detected ROI')
            return

        self.dino_display_until = time.monotonic() + 3.0
        self.detection_attempts = 0
        self.pending_auto_arm = self.args.auto_arm
        self.target_locked_time = time.monotonic()
        message = {
            'state': 'TARGET_LOCKED',
            'kind': result.get('kind', 'object'),
            'target_hint': self.target_detector.target_hint,
            'pixel': result.get('center_xy'),
            'detected_bbox': result.get('bbox_xyxy'),
            'tracker_xywh': list(roi),
            'depth': depth_detail,
            'time': time.time(),
        }
        self.target_pub.publish(
            self.target_message_type(data=json.dumps(message, ensure_ascii=False))
        )
        self.get_logger().info(f'Target locked: roi={roi}, {depth_detail}')

    def _capture_frames(self):
        return self.low_level.capture_frames()

    def _read_frames(self):
        frame, depth = self._capture_frames()
        should_detect = (
            frame is not None
            and depth is not None
            and self.state == DockState.WAIT_TARGET
            and self.tracker is None
            and time.monotonic() >= self.next_detection_time
        )
        if should_detect:
            self._detect_target(frame, depth)
        return frame, depth

    def _map_rgb_roi_to_depth(self, bbox, rgb_shape, depth_shape, inner_scale=1.0):
        x, y, w, h = bbox
        if inner_scale < 1.0:
            new_w, new_h = w * inner_scale, h * inner_scale
            x += (w - new_w) / 2.0
            y += (h - new_h) / 2.0
            w, h = new_w, new_h

        rgb_h, rgb_w = rgb_shape[:2]
        depth_h, depth_w = depth_shape[:2]
        scale_x = (depth_w / float(rgb_w)) * self.args.depth_roi_scale_x
        scale_y = (depth_h / float(rgb_h)) * self.args.depth_roi_scale_y
        x0 = int(round(x * scale_x + self.args.depth_roi_offset_x))
        y0 = int(round(y * scale_y + self.args.depth_roi_offset_y))
        x1 = int(round((x + w) * scale_x + self.args.depth_roi_offset_x))
        y1 = int(round((y + h) * scale_y + self.args.depth_roi_offset_y))
        x0, x1 = sorted((int(clamp(x0, 0, depth_w)), int(clamp(x1, 0, depth_w))))
        y0, y1 = sorted((int(clamp(y0, 0, depth_h)), int(clamp(y1, 0, depth_h))))
        return x0, y0, x1, y1

    def _camera_pose(self):
        if self.low_level.odom_pose is None:
            return None
        return camera_pose_from_planar_odom(
            *self.low_level.odom_pose,
            camera_offset=(
                self.args.camera_offset_x,
                self.args.camera_offset_y,
                self.args.camera_offset_z,
            ),
        )

    def _mask_observation(self, frame, depth, mask=None):
        """Convert the current SAM2 handle mask into one camera-frame XYZ point."""
        if mask is None:
            mask = None if self.tracker is None else self.tracker.mask
        if mask is None or not np.any(mask):
            return None, None, 0.0, None
        if mask.shape != frame.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        ys, xs = np.nonzero(mask)
        u, v = float(np.median(xs)), float(np.median(ys))

        rgb_h, rgb_w = frame.shape[:2]
        depth_h, depth_w = depth.shape[:2]
        transform = np.array(
            [
                [
                    depth_w / float(rgb_w) * self.args.depth_roi_scale_x,
                    0.0,
                    self.args.depth_roi_offset_x,
                ],
                [
                    0.0,
                    depth_h / float(rgb_h) * self.args.depth_roi_scale_y,
                    self.args.depth_roi_offset_y,
                ],
            ],
            dtype=np.float32,
        )
        depth_mask = cv2.warpAffine(
            mask.astype(np.uint8),
            transform,
            (depth_w, depth_h),
            flags=cv2.INTER_NEAREST,
        ).astype(bool)
        if self.args.mask_depth_dilate > 0:
            kernel_size = 2 * self.args.mask_depth_dilate + 1
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            depth_mask = cv2.dilate(depth_mask.astype(np.uint8), kernel).astype(bool)
        values = depth[depth_mask]
        valid = values[
            (values >= self.args.min_valid_depth) & (values <= self.args.max_valid_depth)
        ]
        valid_ratio = len(valid) / max(len(values), 1)
        if valid_ratio < self.args.min_valid_ratio:
            return None, None, valid_ratio, (u, v)
        target_depth = float(np.median(valid))
        point = self.target_filter.back_project(u, v, target_depth)
        return point, target_depth, valid_ratio, (u, v)

    def _robust_depth(self, depth, roi):
        x0, y0, x1, y1 = roi
        if x1 <= x0 or y1 <= y0:
            return None, 0.0
        values = depth[y0:y1, x0:x1].reshape(-1)
        valid = values[(values >= self.args.min_valid_depth) & (values <= self.args.max_valid_depth)]
        valid_ratio = len(valid) / max(len(values), 1)
        if valid_ratio < self.args.min_valid_ratio:
            return None, valid_ratio
        return float(np.median(valid)), valid_ratio

    def _depth_percentile(self, depth, x0_ratio, x1_ratio, y0_ratio, y1_ratio):
        height, width = depth.shape[:2]
        x0, x1 = int(width * x0_ratio), int(width * x1_ratio)
        y0, y1 = int(height * y0_ratio), int(height * y1_ratio)
        values = depth[y0:y1, x0:x1].reshape(-1)
        valid = values[(values >= self.args.min_valid_depth) & (values <= self.args.max_valid_depth)]
        if len(valid) < 50:
            return None
        # A low percentile reacts to obstacles without being dominated by one noisy pixel.
        return float(np.percentile(valid, 5.0))

    def _motion_safety_depth(self, depth, linear, lateral):
        """Inspect the image-side corridor in the intended motion direction."""
        regions = []
        if linear > 0.0 or abs(lateral) < 1e-6:
            regions.append(self._depth_percentile(depth, 0.35, 0.65, 0.20, 0.70))
        if lateral > 0.0:  # Unitree body +y is left.
            regions.append(self._depth_percentile(depth, 0.02, 0.45, 0.20, 0.78))
        elif lateral < 0.0:
            regions.append(self._depth_percentile(depth, 0.55, 0.98, 0.20, 0.78))
        valid = [value for value in regions if value is not None]
        return min(valid) if valid else None

    def _set_fault(self, reason):
        if self.state != DockState.FAULT or reason != self.fault_reason:
            self.get_logger().error(f'Docking fault: {reason}')
        self.state = DockState.FAULT
        self.fault_reason = reason
        self.execute_armed = False
        self.safety_paused = False
        self._publish_stop(force=True)

    def _lateral_command(self, pixel_error, max_speed):
        magnitude = clamp(self.args.lateral_gain * abs(pixel_error), self.args.min_lateral, max_speed)
        # Target on image right -> move right -> negative body-frame y.
        return -math.copysign(magnitude, pixel_error)

    @staticmethod
    def _angular_command(pixel_error, gain, min_speed, max_speed):
        """Return a yaw command large enough to clear the robot's motion deadband."""
        magnitude = clamp(gain * abs(pixel_error), min_speed, max_speed)
        # Target on image right -> turn right -> negative body-frame yaw.
        return -math.copysign(magnitude, pixel_error)

    def _compute_control(self, target_depth, pixel_error):
        if self.state == DockState.ALIGN:
            self.creep_cycle_start = None
            self.creep_paused = False
            if abs(pixel_error) > self.args.align_tolerance:
                if self.args.alignment_mode == 'lateral':
                    return 0.0, self._lateral_command(pixel_error, self.args.max_lateral), 0.0
                angular = self._angular_command(
                    pixel_error,
                    self.args.angular_gain,
                    self.args.min_angular,
                    self.args.max_angular,
                )
                return 0.0, 0.0, angular

            # Enter APPROACH and produce its first forward command immediately,
            # rather than inserting an unexplained zero-velocity cycle.
            self.state = DockState.APPROACH
            self.get_logger().info(
                f'ALIGN complete: pixel error={pixel_error:.3f}; starting APPROACH'
            )

        if self.state == DockState.APPROACH:
            if abs(pixel_error) > self.args.realign_tolerance:
                self.state = DockState.ALIGN
                self.stable_frames = 0
                self.creep_cycle_start = None
                self.creep_paused = False
                return 0.0, 0.0, 0.0

            lower = self.args.stop_distance - self.args.distance_tolerance
            upper = self.args.stop_distance + self.args.distance_tolerance
            if lower <= target_depth <= upper:
                self.creep_cycle_start = None
                self.creep_paused = False
                self.stable_frames += 1
                if (
                    self.stable_frames >= self.args.ready_frames
                    and abs(self.low_level.linear_velocity)
                    <= self.args.ready_velocity_tolerance
                ):
                    self.state = DockState.READY
                    self.execute_armed = False
                    self.safety_paused = False
                    self.get_logger().info(
                        f'READY: target depth={target_depth:.3f} m, pixel error={pixel_error:.3f}'
                    )
                return 0.0, 0.0, 0.0

            self.stable_frames = 0
            if target_depth < lower:
                self._set_fault(f'target is closer than the operating band ({target_depth:.3f} m)')
                return 0.0, 0.0, 0.0

            distance_error = target_depth - self.args.stop_distance
            if distance_error <= self.args.creep_zone:
                # Go2 may ignore a continuously commanded speed below its gait
                # deadband. Near the goal, use short executable-speed pulses
                # separated by settling pauses so stopping does not cause a
                # large backward recovery step.
                now = time.monotonic()
                if self.creep_cycle_start is None:
                    self.creep_cycle_start = now
                cycle_time = self.args.creep_on_time + self.args.creep_off_time
                phase = (now - self.creep_cycle_start) % cycle_time
                self.creep_paused = phase >= self.args.creep_on_time
                linear = 0.0 if self.creep_paused else self.args.slow_linear
            else:
                self.creep_cycle_start = None
                self.creep_paused = False
                linear = clamp(
                    self.args.linear_gain * distance_error,
                    self.args.min_linear,
                    self.args.max_linear,
                )
                if distance_error < self.args.slow_zone:
                    linear = min(linear, self.args.slow_linear)
            if self.creep_paused:
                return 0.0, 0.0, 0.0
            if self.args.alignment_mode == 'lateral':
                lateral = 0.0
                if abs(pixel_error) > self.args.align_tolerance:
                    lateral = self._lateral_command(pixel_error, self.args.approach_max_lateral)
                return linear, lateral, 0.0
            angular = 0.0
            if abs(pixel_error) > self.args.align_tolerance:
                angular = self._angular_command(
                    pixel_error,
                    self.args.approach_angular_gain,
                    self.args.approach_min_angular,
                    self.args.approach_max_angular,
                )
            return linear, 0.0, angular

        return 0.0, 0.0, 0.0

    def _publish_command(self, linear, lateral, angular):
        self.low_level.publish_command(
            linear, lateral, angular, armed=self.execute_armed
        )

    def _publish_stop(self, force=False):
        del force  # Compatibility with existing safety call sites.
        self.low_level.publish_stop()

    def _handle_key(self, key):
        if key in (ord('q'), 27):
            self.shutdown_requested = True
        elif key == ord('r'):
            self._reset_target()
        elif key == ord(' '):
            if self.state in (DockState.ALIGN, DockState.APPROACH):
                if not self.execute_armed:
                    if not self.has_valid_target_measurement:
                        self.get_logger().warning(
                            'Cannot arm: no valid target depth. Check the depth diagnostics and ROI mapping.'
                        )
                        return
                    if self.tracking_stable_frames < self.args.tracking_stable_frames:
                        self.get_logger().warning(
                            'Cannot arm: tracking is not stable '
                            f'({self.tracking_stable_frames}/'
                            f'{self.args.tracking_stable_frames})'
                        )
                        return
                self.execute_armed = not self.execute_armed
                self.safety_paused = False
                self.get_logger().warning(f'controller armed={self.execute_armed}')
                if not self.execute_armed:
                    self._publish_stop(force=True)
        elif key == ord('c'):
            if self.state == DockState.FAULT and self.tracker is not None:
                self.fault_reason = ''
                self.has_valid_target_measurement = False
                self.lost_frames = 0
                self.invalid_depth_frames = 0
                self.stable_frames = 0
                self.tracking_stable_frames = 0
                self.last_target_depth = None
                self.last_target_valid_ratio = 0.0
                self.tracking_gate_detail = 'fault cleared'
                self.creep_cycle_start = None
                self.creep_paused = False
                self.safety_paused = False
                self.state = DockState.ALIGN
                self.get_logger().info('Fault cleared; press SPACE to arm again')

    def _draw_overlay(self, frame, target_depth, pixel_error, valid_ratio, safety_depth):
        output = frame.copy()
        if (
            self.dino_bbox is not None
            and time.monotonic() <= self.dino_display_until
        ):
            x, y, width, height = self.dino_bbox
            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                (255, 120, 0),
                3,
            )
            score_text = (
                ''
                if self.dino_score is None
                else f' {self.dino_score:.2f}'
            )
            cv2.putText(
                output,
                f'DINO initial: {self.dino_label}{score_text}',
                (x, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 120, 0),
                2,
                cv2.LINE_AA,
            )
        if self.bbox is not None:
            x, y, w, h = [int(value) for value in self.bbox]
            color = (0, 255, 0) if self.state != DockState.FAULT else (0, 0, 255)
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
            cv2.circle(output, (x + w // 2, y + h // 2), 5, color, -1)
            cv2.putText(
                output,
                'SAM2 delayed measurement',
                (x, max(18, y - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
        if self.kalman_prediction_bbox is not None:
            x, y, w, h = [int(round(value)) for value in self.kalman_prediction_bbox]
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 220, 255), 2)
            cv2.circle(output, (x + w // 2, y + h // 2), 5, (0, 220, 255), -1)
            cv2.putText(
                output,
                'Kalman + odometry NOW',
                (x, min(output.shape[0] - 8, y + h + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )
            if self.bbox is not None:
                old_x, old_y, old_w, old_h = self.bbox
                cv2.arrowedLine(
                    output,
                    (int(old_x + old_w / 2.0), int(old_y + old_h / 2.0)),
                    (x + w // 2, y + h // 2),
                    (0, 220, 255),
                    2,
                    tipLength=0.22,
                )
        center_x = output.shape[1] // 2
        cv2.line(output, (center_x, 0), (center_x, output.shape[0]), (120, 120, 120), 1)

        # Keep the operator display intentionally small. Detailed sensor and
        # controller diagnostics remain available in the ROS log.
        if not self.args.execute:
            run_mode = 'DRY RUN'
        elif self.execute_armed and self.safety_paused:
            run_mode = 'SAFETY PAUSE'
        elif self.execute_armed:
            run_mode = 'RUNNING'
        else:
            run_mode = 'PAUSED'

        depth_text = '--' if target_depth is None else f'{target_depth:.2f} m'
        if abs(pixel_error) <= self.args.align_tolerance:
            target_position = 'CENTERED'
        else:
            side = 'RIGHT' if pixel_error > 0.0 else 'LEFT'
            target_position = f'{side} {abs(pixel_error) * 100:.0f}%'

        linear, lateral, angular = self.low_level.last_command
        actions = []
        if linear > 1e-6:
            actions.append('FORWARD')
        if lateral > 1e-6:
            actions.append('LEFT')
        elif lateral < -1e-6:
            actions.append('RIGHT')
        if angular > 1e-6:
            actions.append('TURN LEFT')
        elif angular < -1e-6:
            actions.append('TURN RIGHT')
        if self.state == DockState.APPROACH and self.creep_paused:
            action = 'CREEP PAUSE'
        else:
            action = ' + '.join(actions) if actions else 'STOP'

        if self.state == DockState.WAIT_TARGET:
            lines = [
                f'WAIT TARGET | {run_mode}',
                'DINO detecting target (R: retry)',
            ]
        elif self.state == DockState.FAULT:
            reason = self.fault_reason[:70]
            lines = ['FAULT | STOPPED', reason]
        elif self.state == DockState.READY:
            lines = [
                'READY | STOPPED',
                f'Distance: {depth_text} | Goal: {self.args.stop_distance:.2f} m',
            ]
        else:
            if self.args.execute and self.execute_armed and self.safety_paused:
                action_label = 'Safety hold'
            elif self.args.execute and self.execute_armed:
                action_label = 'Motion'
            else:
                action_label = 'Plan'
            stability = (
                f'Tracking: {self.tracking_stable_frames}/'
                f'{self.args.tracking_stable_frames}'
            )
            inference_pending = bool(
                self.tracker is not None and self.tracker.inference_pending
            )
            compensation_pixels = 0.0
            if self.bbox is not None and self.kalman_prediction_bbox is not None:
                measured_center = (
                    self.bbox[0] + self.bbox[2] / 2.0,
                    self.bbox[1] + self.bbox[3] / 2.0,
                )
                predicted_center = (
                    self.kalman_prediction_bbox[0]
                    + self.kalman_prediction_bbox[2] / 2.0,
                    self.kalman_prediction_bbox[1]
                    + self.kalman_prediction_bbox[3] / 2.0,
                )
                compensation_pixels = math.hypot(
                    predicted_center[0] - measured_center[0],
                    predicted_center[1] - measured_center[1],
                )
            if inference_pending:
                sam2_text = (
                    f'SAM2 computing: {self.tracker.inference_age * 1000.0:.0f} ms '
                    f'| KF shift: {compensation_pixels:.1f} px'
                )
            else:
                sam2_text = (
                    f'SAM2 last latency: '
                    f'{self.sam2_latency_seconds * 1000.0:.0f} ms '
                    f'| KF shift: {compensation_pixels:.1f} px'
                )
            lines = [
                f'{self.state.name} | {run_mode}',
                f'Distance: {depth_text} | Goal: {self.args.stop_distance:.2f} m',
                f'Target: {target_position} | {action_label}: {action}',
                stability,
                sam2_text,
            ]

        panel_height = 14 + len(lines) * 24
        panel_width = min(output.shape[1] - 16, 580)
        panel = output.copy()
        cv2.rectangle(panel, (8, 8), (8 + panel_width, 8 + panel_height), (0, 0, 0), -1)
        cv2.addWeighted(panel, 0.62, output, 0.38, 0.0, output)
        for index, line in enumerate(lines):
            color = (90, 220, 90)
            if self.state == DockState.FAULT:
                color = (80, 80, 255)
            elif index > 0:
                color = (255, 255, 255)
            y = 31 + index * 24
            cv2.putText(output, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)
        return output

    @staticmethod
    def _align_delayed_measurement(
        point,
        covariance,
        capture_pose,
        current_pose,
        delay,
        target_velocity,
    ):
        """Bring an old SAM2/depth observation into the current camera frame."""
        point = np.asarray(point, dtype=np.float64)
        covariance = np.asarray(covariance, dtype=np.float64)
        if capture_pose is not None and current_pose is not None:
            relative = np.linalg.inv(current_pose) @ capture_pose
            rotation = relative[:3, :3]
            aligned_point = rotation @ point + relative[:3, 3]
            aligned_covariance = rotation @ covariance @ rotation.T
            return aligned_point, aligned_covariance
        velocity = np.asarray(target_velocity, dtype=np.float64)
        return point + velocity * max(0.0, delay), covariance

    def _reject_tracking_candidate(self, reason):
        if self.tracker is not None and self.tracker.pending_bbox is not None:
            try:
                self.tracker.reject_update()
            except Exception as exc:
                self.get_logger().warning(
                    f'Cannot remove rejected SAM2 memory: {exc}'
                )
        self.lost_frames += 1
        self.invalid_depth_frames += 1
        self.tracking_stable_frames = 0
        self.has_valid_target_measurement = False
        self.safety_paused = True
        self._publish_stop(force=True)
        self.pending_auto_arm = bool(
            getattr(self.args, 'auto_arm', False) and not self.execute_armed
        )
        self.target_locked_time = time.monotonic()
        self.tracking_gate_detail = reason
        self.get_logger().warning(
            'Tracking candidate rejected: '
            f'{reason}; lost={self.lost_frames}/{self.args.max_lost_frames}'
        )
        if self.lost_frames >= self.args.max_lost_frames:
            self._set_fault('target tracking lost')

    def _start_sam2_update(
        self,
        frame,
        depth,
        predicted_bbox,
        predicted_depth,
        camera_pose,
        timestamp,
    ):
        try:
            started = self.tracker.start_update(
                frame,
                predicted_bbox=predicted_bbox,
            )
        except Exception as exc:
            self._reject_tracking_candidate(f'SAM2 submission failed: {exc}')
            return False
        if not started:
            self._reject_tracking_candidate('SAM2 tracker is not initialized')
            return False
        self.sam2_request_context = {
            'frame': frame.copy(),
            'depth': depth.copy(),
            'predicted_bbox': predicted_bbox,
            'predicted_depth': predicted_depth,
            'camera_pose': None if camera_pose is None else camera_pose.copy(),
            'timestamp': float(timestamp),
            'latest_prediction_frame': frame.copy(),
            'latest_prediction_bbox': predicted_bbox,
            'latest_prediction_timestamp': float(timestamp),
        }
        return True

    def _consume_sam2_result(
        self,
        result,
        current_frame,
        predicted_bbox,
        current_pose,
        current_time,
    ):
        context = self.sam2_request_context
        self.sam2_request_context = None
        self.sam2_latency_seconds = self.tracker.last_inference_seconds
        if context is None:
            self._reject_tracking_candidate('SAM2 result has no capture context')
            return

        ok, tracked_bbox = result
        if not ok or tracked_bbox is None:
            self._reject_tracking_candidate(
                'SAM2 video propagation returned no target'
            )
            return

        pending_mask = (
            None
            if self.tracker.pending_mask is None
            else np.asarray(self.tracker.pending_mask, dtype=bool).copy()
        )

        x, y, width, height = tracked_bbox
        source_frame = context['frame']
        intersects_image = (
            x + width > 0
            and y + height > 0
            and x < source_frame.shape[1]
            and y < source_frame.shape[0]
        )
        if width < 10 or height < 10 or not intersects_image:
            self._reject_tracking_candidate(
                'candidate box is too small or outside the image'
            )
            return

        (
            candidate_measurement,
            candidate_depth,
            candidate_valid_ratio,
            candidate_pixel,
        ) = self._mask_observation(
            source_frame,
            context['depth'],
            mask=self.tracker.pending_mask,
        )
        if candidate_measurement is None:
            self._reject_tracking_candidate(
                'candidate mask has insufficient valid aligned depth'
            )
            return

        consistent, detail = validate_tracking_candidate(
            tracked_bbox,
            context['predicted_bbox'],
            candidate_depth,
            context['predicted_depth'],
            min_iou=self.args.track_min_iou,
            max_center_distance=self.args.track_max_center_distance,
            min_area_ratio=self.args.track_min_area_ratio,
            max_area_ratio=self.args.track_max_area_ratio,
            max_depth_relative_change=self.args.track_max_depth_relative_change,
        )
        self.tracking_gate_detail = detail
        if not consistent:
            self._reject_tracking_candidate(detail)
            return

        covariance = self.target_filter.measurement_covariance(
            candidate_pixel[0],
            candidate_pixel[1],
            candidate_depth,
        )
        aligned_measurement, aligned_covariance = self._align_delayed_measurement(
            candidate_measurement,
            covariance,
            context['camera_pose'],
            current_pose,
            current_time - context['timestamp'],
            self.target_filter.velocity,
        )
        filter_was_initialized = self.target_filter.initialized
        if not filter_was_initialized:
            self.target_filter.initialize(
                aligned_measurement,
                current_time,
                current_pose,
            )
        elif not self.target_filter.update(
            aligned_measurement,
            aligned_covariance,
        ):
            self._reject_tracking_candidate(
                'Kalman rejected delayed candidate '
                f'd2={self.target_filter.last_mahalanobis:.2f}'
            )
            return

        if not self.tracker.accept_update():
            self._reject_tracking_candidate('candidate commit failed')
            return
        self.bbox = tuple(tracked_bbox)
        self.last_target_depth = candidate_depth
        self.last_target_valid_ratio = candidate_valid_ratio
        self.lost_frames = 0
        self.invalid_depth_frames = 0
        self.tracking_stable_frames += 1
        self.has_valid_target_measurement = True
        self.tracking_gate_detail = (
            f'{detail}; latency={self.sam2_latency_seconds * 1000.0:.0f}ms; '
            f'stable={self.tracking_stable_frames}'
        )

        if filter_was_initialized and predicted_bbox is not None:
            cycle_predicted_bbox = context.get('latest_prediction_bbox')
            if cycle_predicted_bbox is None:
                cycle_predicted_bbox = predicted_bbox
            corrected_point = self.target_filter.position
            corrected_center = self.target_filter.project(corrected_point)
            corrected_bbox = motion_compensated_box(
                corrected_center,
                tracked_bbox,
                candidate_depth,
                float(corrected_point[2]),
                current_frame.shape,
            )
            prediction_frame = context.get('latest_prediction_frame')
            if prediction_frame is None:
                prediction_frame = current_frame
            cycle_delay = max(
                float(current_time) - float(context['timestamp']),
                float(self.sam2_latency_seconds),
            )
            try:
                cycle_dir = self.visualizer.save_aam_cycle(
                    measurement_frame=source_frame,
                    measurement_bbox=tracked_bbox,
                    measurement_mask=pending_mask,
                    prediction_frame=prediction_frame,
                    predicted_bbox=cycle_predicted_bbox,
                    correction_frame=current_frame,
                    corrected_bbox=corrected_bbox,
                    delay_seconds=cycle_delay,
                    monotonic_time=current_time,
                )
                if cycle_dir is not None:
                    self.get_logger().info(
                        f'Saved synchronized AAM stages: {cycle_dir}'
                    )
                    self.visualization_error_reported = False
            except (OSError, ValueError, cv2.error) as exc:
                if not self.visualization_error_reported:
                    self.get_logger().warning(
                        f'Cannot save synchronized AAM stages: {exc}'
                    )
                    self.visualization_error_reported = True

    def _step(self):
        if self.shutdown_requested:
            self._publish_stop(force=True)
            rclpy.shutdown()
            return

        frame, depth = self._read_frames()
        if frame is None or depth is None:
            self._set_fault('camera frame unavailable')
            return
        self.latest_frame = frame

        target_depth = None
        valid_ratio = 0.0
        pixel_error = 0.0
        safety_depth = None
        depth_roi = None
        filter_time = time.monotonic()
        camera_pose = self._camera_pose()
        predicted_point = None
        predicted_depth = self.last_target_depth
        predicted_center = None
        if self.target_filter.initialized:
            predicted_point = self.target_filter.predict(filter_time, camera_pose)
            if predicted_point is not None and predicted_point[2] > 0.0:
                predicted_depth = float(predicted_point[2])
                predicted_center = self.target_filter.project(predicted_point)
        predicted_bbox = motion_compensated_box(
            predicted_center,
            self.bbox,
            self.last_target_depth,
            predicted_depth,
            frame.shape,
        )

        tracking_active = (
            self.tracker is not None
            and self.state != DockState.WAIT_TARGET
        )
        if tracking_active and self.tracker.inference_pending:
            if self.sam2_request_context is not None:
                self.sam2_request_context['latest_prediction_frame'] = frame.copy()
                self.sam2_request_context['latest_prediction_bbox'] = predicted_bbox
                self.sam2_request_context['latest_prediction_timestamp'] = filter_time
            try:
                sam2_result = self.tracker.poll_update()
            except Exception as exc:
                self.get_logger().error(f'SAM2 tracking worker failed: {exc}')
                if self.tracker is not None:
                    self.tracker.close()
                self.tracker = None
                self.sam2_request_context = None
                self._set_fault('target tracking lost')
                sam2_result = None
            if sam2_result is not None and self.tracker is not None:
                if self.state in (DockState.ALIGN, DockState.APPROACH):
                    self._consume_sam2_result(
                        sam2_result,
                        frame,
                        predicted_bbox,
                        camera_pose,
                        filter_time,
                    )
                else:
                    if self.tracker.pending_bbox is not None:
                        try:
                            self.tracker.reject_update()
                        except Exception as exc:
                            self.get_logger().warning(
                                f'Cannot discard late SAM2 result: {exc}'
                            )
                    self.sam2_request_context = None

        tracking_active = (
            self.tracker is not None
            and self.state in (DockState.ALIGN, DockState.APPROACH)
        )
        if tracking_active and not self.tracker.inference_pending:
            if self.target_filter.initialized:
                current_point = self.target_filter.position
                predicted_depth = float(current_point[2])
                predicted_center = self.target_filter.project(current_point)
                predicted_bbox = motion_compensated_box(
                    predicted_center,
                    self.bbox,
                    self.last_target_depth,
                    predicted_depth,
                    frame.shape,
                )
            self._start_sam2_update(
                frame,
                depth,
                predicted_bbox,
                predicted_depth,
                camera_pose,
                filter_time,
            )

        self.kalman_prediction_bbox = predicted_bbox
        valid_ratio = self.last_target_valid_ratio

        if self.bbox is not None:
            depth_roi = self._map_rgb_roi_to_depth(
                self.bbox, frame.shape, depth.shape, inner_scale=self.args.depth_inner_scale
            )

        if (
            self.target_filter.initialized
            and self.invalid_depth_frames < self.args.max_lost_frames
        ):
            filtered_point = self.target_filter.position
            if np.all(np.isfinite(filtered_point)) and filtered_point[2] > 0.0:
                target_depth = float(filtered_point[2])
                target_u, _target_v = self.target_filter.project(filtered_point)
                pixel_error = (target_u - frame.shape[1] / 2.0) / max(
                    frame.shape[1] / 2.0, 1.0
                )

        active = self.state in (DockState.ALIGN, DockState.APPROACH)
        if active and target_depth is not None and target_depth < self.args.hard_stop_distance:
            self._set_fault(f'target inside hard-stop distance at {target_depth:.3f} m')
        elif active and self.execute_armed and self.invalid_depth_frames >= self.args.max_lost_frames:
            self._set_fault('target depth invalid')

        kalman_only_age = (
            self.tracker.inference_age
            if self.tracker is not None and self.tracker.inference_pending
            else 0.0
        )
        prediction_fresh = kalman_only_age <= self.args.max_kalman_only_time
        tracking_ready = (
            self.tracking_stable_frames >= self.args.tracking_stable_frames
            and prediction_fresh
        )
        if self.execute_armed and not tracking_ready:
            was_paused = self.safety_paused
            self.safety_paused = True
            self._publish_stop(force=True)
            if not prediction_fresh and not was_paused:
                self.get_logger().warning(
                    'Controller safety-paused: SAM2 latency exceeded Kalman-only '
                    f'limit ({kalman_only_age:.3f}s > '
                    f'{self.args.max_kalman_only_time:.3f}s)'
                )
        elif tracking_ready:
            self.safety_paused = False
        if (
            self.state in (DockState.ALIGN, DockState.APPROACH)
            and target_depth is not None
            and tracking_ready
        ):
            linear, lateral, angular = self._compute_control(target_depth, pixel_error)
            safety_depth = self._motion_safety_depth(depth, linear, lateral)
            safety_limit = self.args.hard_stop_distance
            if abs(lateral) > 1e-6:
                safety_limit = max(safety_limit, self.args.lateral_hard_stop_distance)
            if safety_depth is not None and safety_depth < safety_limit:
                self._set_fault(f'hard-stop obstacle at {safety_depth:.3f} m')
                linear, lateral, angular = 0.0, 0.0, 0.0
            self._publish_command(linear, lateral, angular)
        else:
            self._publish_command(0.0, 0.0, 0.0)

        now = time.time()
        if now - self.last_log_time >= 1.0:
            self.last_log_time = now
            command_status = (
                'sent'
                if self.args.execute and self.execute_armed and tracking_ready
                else 'planned-only'
            )
            kf_position = (
                np.round(self.target_filter.position, 3).tolist()
                if self.target_filter.initialized
                else None
            )
            kf_velocity = (
                np.round(self.target_filter.velocity, 3).tolist()
                if self.target_filter.initialized
                else None
            )
            self.get_logger().info(
                f'state={self.state.name} armed={self.execute_armed} depth={target_depth} '
                f'safety_paused={self.safety_paused} '
                f'pixel_error={pixel_error:.3f} command={command_status} '
                f'vx={self.low_level.last_command[0]:.3f} '
                f'actual_vx={self.low_level.linear_velocity:.3f} '
                f'vy={self.low_level.last_command[1]:.3f} '
                f'w={self.low_level.last_command[2]:.3f} '
                f'actual_w={self.low_level.angular_velocity:.3f} '
                f'creep_pause={self.creep_paused} '
                f'target_valid={valid_ratio:.3f} roi={depth_roi} '
                f'kf_xyz={kf_position} kf_vxyz={kf_velocity} '
                f'kf_d2={self.target_filter.last_mahalanobis} '
                f'track_stable={self.tracking_stable_frames} '
                f'sam2_pending={bool(self.tracker and self.tracker.inference_pending)} '
                f'sam2_age={kalman_only_age:.3f} '
                f'sam2_latency={self.sam2_latency_seconds:.3f} '
                f'track_gate={self.tracking_gate_detail} '
                f'{self.low_level.depth_debug}'
            )

        if (
            self.pending_auto_arm
            and self.args.execute
            and self.state in (DockState.ALIGN, DockState.APPROACH)
            and self.has_valid_target_measurement
            and self.tracking_stable_frames
            >= self.args.tracking_stable_frames
            and prediction_fresh
            and self.target_locked_time is not None
            and time.monotonic() - self.target_locked_time
            >= self.args.auto_arm_settle_time
            and abs(self.low_level.linear_velocity)
            <= self.args.ready_velocity_tolerance
        ):
            self.execute_armed = True
            self.safety_paused = False
            self.pending_auto_arm = False
            self.get_logger().warning(
                'Controller auto-armed after target and depth validation'
            )
        if (
            self.args.redetect_on_loss
            and self.state == DockState.FAULT
            and self.fault_reason == 'target tracking lost'
        ):
            self._reset_target(self.args.redetect_interval)

        display = self._draw_overlay(frame, target_depth, pixel_error, valid_ratio, safety_depth)
        try:
            if self.state == DockState.READY and not self.ready_visualization_saved:
                ready_path = self.visualizer.save_ready(
                    frame,
                    self.kalman_prediction_bbox or self.bbox,
                    target_depth,
                    pixel_error,
                )
                self.ready_visualization_saved = True
                if ready_path is not None:
                    self.get_logger().info(
                        f'Saved AAM READY endpoint: {ready_path}'
                    )
            saved_path = self.visualizer.save_tracking(
                frame,
                # A committed SAM2 mask belongs to an older capture frame and
                # must not be overlaid on the current frame.  The synchronized
                # t_k -> t views are saved separately by save_aam_cycle().
                sam2_bbox=None,
                kalman_bbox=self.kalman_prediction_bbox,
                sam2_mask=None,
                state=self.state.name,
                target_depth=target_depth,
                monotonic_time=filter_time,
            )
            if saved_path is not None:
                self.visualization_error_reported = False
        except (OSError, ValueError, cv2.error) as exc:
            if not self.visualization_error_reported:
                self.get_logger().warning(
                    f'Cannot save perception visualization: {exc}'
                )
                self.visualization_error_reported = True
        cv2.imshow(self.args.window_name, display)
        self._handle_key(cv2.waitKey(1) & 0xFF)

    def close(self):
        self.execute_armed = False
        self.safety_paused = False
        for _ in range(3):
            self._publish_stop(force=True)
        self.low_level.close()
        if self.tracker is not None:
            self.tracker.close()
        if self.target_detector is not None:
            self.target_detector.close()
            self.target_detector = None
        cv2.destroyAllWindows()
