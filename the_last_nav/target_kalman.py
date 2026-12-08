#!/usr/bin/env python3
"""Visual-odometry compensated Kalman filter for one 3-D operation point.

State and measurement layouts follow the repository's batch visual-odometry
filter, reduced to one point:

    state       [X, Y, Z, Vx, Vy, Vz]  in the current camera frame
    measurement [X, Y, Z]              from SAM2 mask + aligned depth

The camera pose transforms the state from the previous camera frame into the
current camera frame before each measurement update.
"""

import math

import numpy as np


def camera_pose_from_planar_odom(x, y, yaw, camera_offset=(0.0, 0.0, 0.0)):
    """Return world-from-camera pose for a forward-facing robot camera.

    Robot axes are x-forward, y-left, z-up. Camera axes are x-right, y-down,
    z-forward, matching pinhole back-projection.
    """
    cosine, sine = math.cos(yaw), math.sin(yaw)
    rotation_wb = np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rotation_bc = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=np.float64,
    )
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation_wb @ rotation_bc
    pose[:3, 3] = np.array([x, y, 0.0]) + rotation_wb @ np.asarray(
        camera_offset, dtype=np.float64
    )
    return pose


class OperationPointKalmanFilter:
    """Constant-velocity 3-D filter with camera-motion compensation."""

    def __init__(
        self,
        fx,
        fy,
        cx,
        cy,
        acceleration_std=0.35,
        pixel_std=4.0,
        depth_std=0.03,
        gate_threshold=16.27,
    ):
        if min(fx, fy, acceleration_std, pixel_std, depth_std) <= 0.0:
            raise ValueError("Kalman camera/noise parameters must be positive")
        self.fx, self.fy = float(fx), float(fy)
        self.cx, self.cy = float(cx), float(cy)
        self.acceleration_std = float(acceleration_std)
        self.pixel_std = float(pixel_std)
        self.depth_std = float(depth_std)
        self.gate_threshold = float(gate_threshold)
        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[:, :3] = np.eye(3)
        self.reset()

    def reset(self):
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.diag([0.01, 0.01, 0.01, 0.1, 0.1, 0.1]).astype(np.float64)
        self.initialized = False
        self.last_pose_wc = None
        self.last_timestamp = None
        self.last_mahalanobis = None

    def back_project(self, u, v, depth):
        return np.array(
            [
                (float(u) - self.cx) * depth / self.fx,
                (float(v) - self.cy) * depth / self.fy,
                depth,
            ],
            dtype=np.float64,
        )

    def project(self, point=None):
        X, Y, Z = self.position if point is None else np.asarray(point, dtype=np.float64)
        Z = max(float(Z), 1e-6)
        return self.fx * X / Z + self.cx, self.fy * Y / Z + self.cy

    def measurement_covariance(self, u, v, depth):
        depth = max(float(depth), 0.05)
        std_x = math.hypot(depth * self.pixel_std / self.fx,
                           abs(float(u) - self.cx) * self.depth_std / self.fx)
        std_y = math.hypot(depth * self.pixel_std / self.fy,
                           abs(float(v) - self.cy) * self.depth_std / self.fy)
        return np.diag([std_x**2, std_y**2, self.depth_std**2])

    def initialize(self, measurement, timestamp, camera_pose_wc=None):
        self.x[:3] = np.asarray(measurement, dtype=np.float64).reshape(3)
        self.x[3:] = 0.0
        self.P = np.diag([0.01, 0.01, 0.01, 0.1, 0.1, 0.1]).astype(np.float64)
        self.initialized = True
        self.last_timestamp = float(timestamp)
        self.last_pose_wc = self._valid_pose(camera_pose_wc)
        self.last_mahalanobis = 0.0

    @staticmethod
    def _valid_pose(pose):
        if pose is None:
            return None
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            raise ValueError("camera pose must be a finite 4x4 matrix")
        return pose.copy()

    def _process_noise(self, dt):
        variance = self.acceleration_std**2
        identity = np.eye(3)
        noise = np.zeros((6, 6), dtype=np.float64)
        noise[:3, :3] = identity * (0.25 * dt**4 * variance)
        noise[:3, 3:] = identity * (0.5 * dt**3 * variance)
        noise[3:, :3] = noise[:3, 3:]
        noise[3:, 3:] = identity * (dt**2 * variance)
        return noise

    def predict(self, timestamp, camera_pose_wc=None):
        if not self.initialized:
            return None
        timestamp = float(timestamp)
        dt = max(1e-3, min(timestamp - self.last_timestamp, 0.5))
        current_pose = self._valid_pose(camera_pose_wc)
        rotation = np.eye(3)
        translation = np.zeros(3)
        if current_pose is not None and self.last_pose_wc is not None:
            relative = np.linalg.inv(current_pose) @ self.last_pose_wc
            rotation = relative[:3, :3]
            translation = relative[:3, 3]

        transition = np.zeros((6, 6), dtype=np.float64)
        transition[:3, :3] = rotation
        transition[:3, 3:] = rotation * dt
        transition[3:, 3:] = rotation
        self.x = transition @ self.x
        self.x[:3] += translation
        self.P = transition @ self.P @ transition.T + self._process_noise(dt)
        self.P = 0.5 * (self.P + self.P.T)
        self.last_timestamp = timestamp
        if current_pose is not None:
            self.last_pose_wc = current_pose
        return self.position

    def update(self, measurement, covariance=None):
        if not self.initialized:
            raise RuntimeError("Kalman filter is not initialized")
        measurement = np.asarray(measurement, dtype=np.float64).reshape(3)
        covariance = (
            np.diag([0.01, 0.01, self.depth_std**2])
            if covariance is None
            else np.asarray(covariance, dtype=np.float64)
        )
        innovation = measurement - self.H @ self.x
        innovation_covariance = self.H @ self.P @ self.H.T + covariance
        inverse = np.linalg.inv(innovation_covariance)
        self.last_mahalanobis = float(innovation.T @ inverse @ innovation)
        if self.gate_threshold > 0.0 and self.last_mahalanobis > self.gate_threshold:
            return False
        gain = self.P @ self.H.T @ inverse
        self.x = self.x + gain @ innovation
        identity = np.eye(6)
        residual = identity - gain @ self.H
        self.P = residual @ self.P @ residual.T + gain @ covariance @ gain.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    @property
    def position(self):
        return self.x[:3].copy()

    @property
    def velocity(self):
        return self.x[3:].copy()

