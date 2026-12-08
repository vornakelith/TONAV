#!/usr/bin/env python3
"""Test manual S2 pixel -> goal latent -> S1 trajectory -> MPC -> Go2.

The clicked (x, y) replaces only S2's generated coordinate.  The server embeds
that coordinate with the image/prompt, generates the normal goal latent, and
uses S1/NavDP to predict the reference trajectory.  The default mode is dry-run;
--execute and a SPACE key press are both required before commands are published.
"""

import argparse
import json
import math
import time

import cv2
import numpy as np
import requests
import rclpy
from rclpy.node import Node
from unitree_api.msg import Request, RequestHeader
from unitree_go.msg import SportModeState

from controllers import Mpc_controller


class ManualMpcTest(Node):
    def __init__(self, args):
        super().__init__('manual_mpc_test')
        self.args = args
        self.rgb_cap = self._open_camera(args.rgb_camera, is_depth=False)
        self.depth_cap = self._open_camera(args.depth_camera, is_depth=True)
        self.control_pub = self.create_publisher(Request, args.control_topic, 5)
        self.odom_sub = self.create_subscription(SportModeState, args.odom_topic, self._odom_callback, 10)

        self.odom = None
        self.rgb = None
        self.depth_m = None
        self.clicked_pixel = None
        self.local_goal = None
        self.world_goal = None
        self.world_path = None
        self.mpc = None
        self.armed = False
        self.started_at = None
        self.finished = False

        # Keep a 1:1 display so mouse coordinates exactly match the 640x480 image.
        cv2.namedWindow(args.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(args.window_name, self._mouse_callback)
        self.control_timer = self.create_timer(1.0 / args.control_hz, self._control_step)

    def _open_camera(self, device, is_depth):
        device = int(device) if str(device).isdigit() else device
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
        if is_depth:
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open {"depth" if is_depth else "RGB"} camera: {device}')
        return cap

    def _odom_callback(self, msg):
        self.odom = np.array([msg.position[0], msg.position[1], msg.imu_state.rpy[2]], dtype=np.float64)

    def read_cameras(self):
        ok_rgb, raw_rgb = self.rgb_cap.read()
        ok_depth, raw_depth = self.depth_cap.read()
        if not ok_rgb or not ok_depth:
            return False
        if raw_depth.ndim == 3:
            raw_depth = raw_depth[:, :, 0]
        self.rgb = raw_rgb
        self.depth_m = raw_depth.astype(np.float32) / self.args.depth_scale
        return True

    def _mouse_callback(self, event, u, v, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN or self.depth_m is None:
            return
        if self.armed:
            self.get_logger().warning('Disarm with SPACE before selecting another goal')
            return
        self._set_goal_from_pixel(u, v)

    def _set_goal_from_pixel(self, u, v):
        if self.odom is None:
            self.get_logger().warning('No odometry received yet')
            return
        try:
            local_path, visualization = self._request_s1_trajectory(u, v)
        except Exception as exc:
            self.get_logger().error(f'Manual-pixel S1 request failed: {exc}')
            return
        if len(local_path) < 2:
            self.get_logger().error('S1 returned fewer than two trajectory points')
            return
        self.clicked_pixel = (u, v)
        self.local_goal = local_path[-1].copy()
        self._build_world_path(local_path)
        self.get_logger().info(
            f'pixel=({u}, {v}), S1 endpoint=({self.local_goal[0]:.3f}, '
            f'{self.local_goal[1]:.3f}) m, visualization={visualization}. Press SPACE to arm.'
        )

    def _request_s1_trajectory(self, u, v):
        ok_rgb, rgb_encoded = cv2.imencode('.jpg', self.rgb)
        depth_u16 = np.clip(self.depth_m * 10000.0, 0, 65535).astype(np.uint16)
        ok_depth, depth_encoded = cv2.imencode('.png', depth_u16)
        if not ok_rgb or not ok_depth:
            raise RuntimeError('Failed to encode current RGB/depth frame')
        data = json.dumps({'pixel': [int(u), int(v)], 'instruction': self.args.instruction})
        files = {
            'image': ('rgb_image.jpg', rgb_encoded.tobytes(), 'image/jpeg'),
            'depth': ('depth_image.png', depth_encoded.tobytes(), 'image/png'),
        }
        response = requests.post(self.args.server_url, files=files, data={'json': data}, timeout=120)
        response.raise_for_status()
        payload = response.json()
        if 'trajectory' not in payload:
            raise RuntimeError(f'Server returned no trajectory: {payload}')
        trajectory = np.asarray(payload['trajectory'], dtype=np.float64)
        if trajectory.ndim != 2 or trajectory.shape[1] < 2:
            raise RuntimeError(f'Invalid trajectory shape: {trajectory.shape}')
        # Match http_internvla_client.py: discard the first three near-origin points.
        trajectory = trajectory[3:, :2] if len(trajectory) > 4 else trajectory[:, :2]
        return trajectory, payload.get('visualization', '')

    def _build_world_path(self, local_path):
        x, y, yaw = self.odom
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                             [math.sin(yaw), math.cos(yaw)]])
        self.world_path = local_path @ rotation.T + np.array([x, y])
        self.world_goal = self.world_path[-1].copy()
        self.mpc = Mpc_controller(
            self.world_path,
            desired_v=self.args.desired_v,
            v_max=self.args.max_v,
            w_max=self.args.max_w,
        )

    def toggle_arm(self):
        if self.finished:
            return
        if not self.args.execute:
            self.get_logger().warning('Dry-run mode: restart with --execute to enable motion')
            return
        if self.mpc is None or self.odom is None:
            self.get_logger().warning('Select a valid ground pixel and wait for odometry first')
            return
        self.armed = not self.armed
        if self.armed:
            self.started_at = time.monotonic()
            self.get_logger().warning('MPC ARMED; press SPACE or Q to stop immediately')
        else:
            self.stop_robot()
            self.get_logger().info('MPC disarmed')

    def _control_step(self):
        if not self.armed or self.mpc is None or self.odom is None:
            return
        if time.monotonic() - self.started_at >= self.args.timeout:
            self.finish('Safety timeout reached')
            return
        remaining = float(np.linalg.norm(self.world_goal - self.odom[:2]))
        if remaining <= self.args.goal_tolerance:
            self.finish(f'Goal reached; remaining distance={remaining:.3f} m')
            return
        try:
            controls, _ = self.mpc.solve(self.odom)
            v = float(np.clip(controls[0, 0], 0.0, self.args.max_v))
            w = float(np.clip(controls[0, 1], -self.args.max_w, self.args.max_w))
            self.publish_velocity(v, w)
            self.get_logger().info(f'v={v:.3f}, w={w:.3f}, remaining={remaining:.3f}')
        except Exception as exc:
            self.finish(f'MPC solve failed: {exc}')

    def publish_velocity(self, vx, vyaw):
        parameter = json.dumps({'x': vx, 'y': 0.0, 'z': vyaw})
        header = RequestHeader()
        header.identity._api_id = 1008
        header.identity.id = time.monotonic_ns()
        self.control_pub.publish(Request(parameter=parameter, header=header))

    def stop_robot(self):
        # Publish repeatedly so a transient packet loss cannot leave a stale command.
        for _ in range(3):
            self.publish_velocity(0.0, 0.0)

    def finish(self, reason):
        self.armed = False
        self.finished = True
        self.stop_robot()
        self.get_logger().info(reason)

    def draw(self):
        if self.rgb is None:
            return
        vis = self.rgb.copy()
        if self.clicked_pixel is not None:
            cv2.drawMarker(vis, self.clicked_pixel, (0, 255, 255), cv2.MARKER_CROSS, 24, 3)
        mode = 'ARMED' if self.armed else ('DRY RUN' if not self.args.execute else 'DISARMED')
        color = (0, 0, 255) if self.armed else (0, 255, 255)
        cv2.putText(vis, mode, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(vis, 'Click ground goal | SPACE arm/disarm | Q quit',
                    (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow(self.args.window_name, vis)

    def close(self):
        self.stop_robot()
        self.rgb_cap.release()
        self.depth_cap.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description='Manual pixel-to-MPC chassis test')
    parser.add_argument('--rgb-camera', default='4')
    parser.add_argument('--depth-camera', default='2')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--depth-scale', type=float, default=1000.0)
    parser.add_argument('--server-url', default='http://127.0.0.1:5801/eval_manual_pixel')
    parser.add_argument('--instruction', default='Go to the brown drawer and stop in front of it.')
    parser.add_argument('--goal-tolerance', type=float, default=0.12)
    parser.add_argument('--desired-v', type=float, default=0.15)
    parser.add_argument('--max-v', type=float, default=0.50)
    parser.add_argument('--max-w', type=float, default=0.50)
    parser.add_argument('--control-hz', type=float, default=10.0)
    parser.add_argument('--timeout', type=float, default=15.0)
    parser.add_argument('--odom-topic', default='/lf/sportmodestate')
    parser.add_argument('--control-topic', default='/api/sport/request')
    parser.add_argument('--window-name', default='Manual MPC test')
    parser.add_argument('--execute', action='store_true', help='Allow motion after an additional SPACE confirmation')
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = ManualMpcTest(args)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            node.read_cameras()
            node.draw()
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord(' '):
                node.toggle_arm()
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
