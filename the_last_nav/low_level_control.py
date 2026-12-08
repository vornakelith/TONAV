#!/usr/bin/env python3
"""Low-level RGB-D and Unitree chassis I/O used by docking.

This module does not contain target detection, tracking, filtering or docking
state transitions.  It only owns hardware resources and exposes a small API:
``capture_frames()``, ``publish_command()``, ``publish_stop()`` and ``close()``.
"""

import json
import time

import cv2
import numpy as np

try:
    from unitree_api.msg import Request, RequestHeader
    from unitree_go.msg import SportModeState
except (ImportError, ModuleNotFoundError):
    Request = RequestHeader = SportModeState = None


class LowLevelControl:
    """Own RGB-D inputs, odometry feedback and Unitree velocity publishing."""

    def __init__(self, node, args):
        if Request is None or SportModeState is None:
            raise RuntimeError(
                'Unitree ROS2 message packages are unavailable; '
                'source unitree_ros2/setup.sh'
            )
        self.node = node
        self.args = args
        self.rgb_cap = None
        self.depth_cap = None
        self.rs_pipeline = None
        self.rs_align = None
        self.rs_depth_scale = None
        self.ros_rgb = None
        self.ros_depth = None
        self.ros_rgb_topic = ''
        self.ros_depth_topic = ''

        self.linear_velocity = 0.0
        self.lateral_velocity = 0.0
        self.angular_velocity = 0.0
        self.odom_pose = None
        self.last_command = (0.0, 0.0, 0.0)
        self.depth_debug = 'depth frame not received'
        self.depth_frame_median = None
        self.depth_frame_valid_ratio = 0.0

        if args.realsense:
            self._start_realsense()
        elif args.rgb_topic or args.depth_topic:
            if not args.rgb_topic or not args.depth_topic:
                raise ValueError('--rgb-topic and --depth-topic must be supplied together')
            self._start_ros_image_topics(args.rgb_topic, args.depth_topic)
        else:
            self.rgb_cap = self._open_camera(args.rgb_camera, is_depth=False)
            self.depth_cap = self._open_camera(args.depth_camera, is_depth=True)

        self.control_pub = node.create_publisher(Request, args.control_topic, 5)
        self.odom_sub = node.create_subscription(
            SportModeState, args.odom_topic, self._odom_callback, 10
        )

    def _start_ros_image_topics(self, rgb_topic, depth_topic):
        try:
            from sensor_msgs.msg import Image
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError('ROS image topics require sensor_msgs') from exc
        self.ros_rgb_topic = rgb_topic
        self.ros_depth_topic = depth_topic
        self.rgb_image_sub = self.node.create_subscription(
            Image, rgb_topic, self._ros_rgb_callback, 5
        )
        self.depth_image_sub = self.node.create_subscription(
            Image, depth_topic, self._ros_depth_callback, 5
        )
        self.node.get_logger().info(
            f'ROS image input enabled: rgb={rgb_topic}, depth={depth_topic}'
        )

    @staticmethod
    def _decode_ros_image(message):
        encoding = str(message.encoding).lower()
        channels = 1 if encoding in ('mono8', 'mono16', '16uc1', '32fc1') else 3
        if encoding in ('rgb8', 'bgr8'):
            dtype = np.uint8
        elif encoding in ('mono16', '16uc1'):
            dtype = np.uint16
        elif encoding == '32fc1':
            dtype = np.float32
        else:
            raise ValueError(f'unsupported ROS image encoding: {message.encoding}')
        item_bytes = np.dtype(dtype).itemsize * channels
        row_bytes = int(message.step or message.width * item_bytes)
        raw = np.frombuffer(message.data, dtype=dtype)
        expected = int(message.height) * row_bytes // np.dtype(dtype).itemsize
        if raw.size < expected:
            raise ValueError('ROS image payload is shorter than its declared step/height')
        rows = raw[:expected].reshape(
            int(message.height), row_bytes // np.dtype(dtype).itemsize
        )
        rows = rows[:, : int(message.width) * channels]
        if channels == 1:
            image = rows.reshape(int(message.height), int(message.width)).copy()
        else:
            image = rows.reshape(
                int(message.height), int(message.width), channels
            ).copy()
            if encoding == 'rgb8':
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if bool(getattr(message, 'is_bigendian', False)) and dtype != np.float32:
            image = image.byteswap()
        return image

    def _ros_rgb_callback(self, message):
        try:
            image = self._decode_ros_image(message)
            if image.ndim != 3:
                raise ValueError('RGB ROS image must have three channels')
            self.ros_rgb = image
        except (TypeError, ValueError) as exc:
            self.node.get_logger().warning(f'Cannot decode RGB ROS image: {exc}')

    def _ros_depth_callback(self, message):
        try:
            image = self._decode_ros_image(message)
            if image.ndim == 3:
                image = image[:, :, 0]
            if str(message.encoding).lower() != '32fc1':
                image = image.astype(np.float32) / self.args.depth_scale
            else:
                image = image.astype(np.float32)
            image[~np.isfinite(image)] = 0.0
            self.ros_depth = image
        except (TypeError, ValueError) as exc:
            self.node.get_logger().warning(f'Cannot decode depth ROS image: {exc}')

    def _start_realsense(self):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError(
                'RealSense mode requires pyrealsense2. Install the Intel '
                'librealsense Python bindings first.'
            ) from exc

        pipeline = rs.pipeline()
        config = rs.config()
        if self.args.realsense_serial:
            config.enable_device(self.args.realsense_serial)
        config.enable_stream(
            rs.stream.depth,
            self.args.width,
            self.args.height,
            rs.format.z16,
            self.args.camera_fps,
        )
        config.enable_stream(
            rs.stream.color,
            self.args.width,
            self.args.height,
            rs.format.bgr8,
            self.args.camera_fps,
        )
        try:
            profile = pipeline.start(config)
        except RuntimeError as exc:
            raise RuntimeError(f'Cannot start RealSense RGB-D pipeline: {exc}') from exc

        self.rs_pipeline = pipeline
        self.rs_align = rs.align(rs.stream.color)
        self.rs_depth_scale = float(
            profile.get_device().first_depth_sensor().get_depth_scale()
        )
        device = profile.get_device()
        serial = device.get_info(rs.camera_info.serial_number)
        self.node.get_logger().info(
            f'RealSense started: serial={serial}, aligned depth-to-color, '
            f'depth_scale={self.rs_depth_scale:.8f} m/unit'
        )

    def _open_camera(self, device, is_depth):
        camera = int(device) if str(device).isdigit() else device
        cap = cv2.VideoCapture(camera, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
        if is_depth:
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        if not cap.isOpened():
            kind = 'depth' if is_depth else 'RGB'
            raise RuntimeError(f'Cannot open {kind} camera: {device}')
        return cap

    def _odom_callback(self, message):
        self.linear_velocity = float(message.velocity[0])
        self.lateral_velocity = float(message.velocity[1])
        self.angular_velocity = float(message.yaw_speed)
        self.odom_pose = np.array(
            [message.position[0], message.position[1], message.imu_state.rpy[2]],
            dtype=np.float64,
        )

    def capture_frames(self):
        """Return one aligned ``(BGR, depth_metres)`` pair."""
        if self.ros_rgb_topic:
            if self.ros_rgb is None or self.ros_depth is None:
                return None, None
            return self.ros_rgb.copy(), self.ros_depth.copy()

        if self.rs_pipeline is not None:
            try:
                frames = self.rs_pipeline.wait_for_frames(timeout_ms=1500)
                aligned = self.rs_align.process(frames)
                color_frame = aligned.get_color_frame()
                depth_frame = aligned.get_depth_frame()
            except RuntimeError:
                return None, None
            if not color_frame or not depth_frame:
                return None, None
            rgb = np.asanyarray(color_frame.get_data())
            raw_depth = np.asanyarray(depth_frame.get_data())
            depth_m = raw_depth.astype(np.float32) * self.rs_depth_scale
            self._update_depth_diagnostics(raw_depth, depth_m, 'realsense_aligned')
            return rgb, depth_m

        ok_rgb, rgb = self.rgb_cap.read()
        ok_depth, raw_depth = self.depth_cap.read()
        if not ok_rgb or not ok_depth:
            return None, None
        original_shape, original_dtype = raw_depth.shape, raw_depth.dtype
        if raw_depth.ndim == 3:
            if raw_depth.shape[2] == 2 and raw_depth.dtype == np.uint8:
                first = raw_depth[:, :, 0].astype(np.uint16)
                second = raw_depth[:, :, 1].astype(np.uint16)
                raw_depth = (
                    first | (second << 8)
                    if self.args.depth_byte_order == 'little'
                    else (first << 8) | second
                )
            else:
                raw_depth = raw_depth[:, :, 0]
        depth_m = raw_depth.astype(np.float32) / self.args.depth_scale
        self._update_depth_diagnostics(
            raw_depth,
            depth_m,
            f'raw_shape={original_shape} dtype={original_dtype}',
        )
        return rgb, depth_m

    def _update_depth_diagnostics(self, raw_depth, depth_m, source):
        depth_m[~np.isfinite(depth_m)] = 0.0
        valid = depth_m[
            (depth_m >= self.args.min_valid_depth)
            & (depth_m <= self.args.max_valid_depth)
        ]
        self.depth_frame_valid_ratio = len(valid) / max(depth_m.size, 1)
        self.depth_frame_median = float(np.median(valid)) if len(valid) else None
        raw_min = float(np.min(raw_depth)) if raw_depth.size else 0.0
        raw_max = float(np.max(raw_depth)) if raw_depth.size else 0.0
        self.depth_debug = (
            f'{source} raw=[{raw_min:.0f},{raw_max:.0f}] '
            f'frame_valid={self.depth_frame_valid_ratio:.3f}'
        )

    def publish_command(self, linear, lateral, angular, armed):
        self.last_command = (linear, lateral, angular)
        if max(abs(linear), abs(lateral), abs(angular)) < 1e-9:
            self.publish_stop()
            return
        if not self.args.execute or not armed:
            return
        self._publish_velocity(linear, lateral, angular)

    def publish_stop(self):
        self.last_command = (0.0, 0.0, 0.0)
        if self.args.execute:
            self._publish_velocity(0.0, 0.0, 0.0)

    def _publish_velocity(self, linear, lateral, angular):
        parameter = json.dumps(
            {'x': float(linear), 'y': float(lateral), 'z': float(angular)}
        )
        header = RequestHeader()
        header.identity._api_id = 1008
        header.identity.id = time.monotonic_ns()
        self.control_pub.publish(Request(parameter=parameter, header=header))

    def close(self):
        self.publish_stop()
        if self.rs_pipeline is not None:
            self.rs_pipeline.stop()
        if self.rgb_cap is not None:
            self.rgb_cap.release()
        if self.depth_cap is not None:
            self.depth_cap.release()
