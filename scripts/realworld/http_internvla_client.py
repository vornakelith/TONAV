import argparse
import copy
import io
import json
import math
import os
import threading
import time
from collections import deque
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
import rclpy
import requests
from PIL import Image as PIL_Image
from std_msgs.msg import String
from unitree_api.msg import Request, RequestHeader
from unitree_go.msg import SportModeState

frame_data = {}
frame_idx = 0
SERVER_URL = os.environ.get('INTERNVLA_SERVER_URL', 'http://127.0.0.1:5801/eval_dual')
# user-specific
from controllers import Mpc_controller, PID_controller
from rclpy.node import Node
from thread_utils import ReadWriteLock


class ControlMode(Enum):
    PID_Mode = 1
    MPC_Mode = 2


# global variable
policy_init = True
mpc = None
pid = PID_controller(Kp_trans=2.0, Kd_trans=0.0, Kp_yaw=1.5, Kd_yaw=0.0, max_v=0.6, max_w=0.5)
http_idx = -1
first_running_time = 0.0
last_pixel_goal = None
last_s2_step = -1
manager = None
current_control_mode = ControlMode.MPC_Mode
trajs_in_world = None
navigation_stopped = False

desired_v, desired_w = 0.0, 0.0
rgb_depth_rw_lock = ReadWriteLock()
odom_rw_lock = ReadWriteLock()
mpc_rw_lock = ReadWriteLock()
last_control_print_time = 0.0


def fmt_array(value):
    return np.array2string(np.asarray(value), precision=3, suppress_small=True)


def print_control(mode, v, w, e_p=None, e_r=None, homo_odom=None, homo_goal=None, vel=None):
    global last_control_print_time
    now = time.time()
    interval = getattr(manager.args, 'control_print_interval', 1.0) if manager is not None else 1.0
    if now - last_control_print_time < interval:
        return
    last_control_print_time = now
    motion = 'disabled' if manager is not None and getattr(manager.args, 'dry_run', False) else 'enabled'
    print(f"[control] mode={mode.name} motion={motion} v={v:.3f} w={w:.3f}", flush=True)
    if e_p is not None:
        print(f"  e_p={e_p:.3f} e_r={e_r:.3f}", flush=True)
        print(f"  vel={fmt_array(vel)}", flush=True)
        print(f"  homo_odom=\n{fmt_array(homo_odom)}", flush=True)
        print(f"  homo_goal=\n{fmt_array(homo_goal)}", flush=True)


def dual_sys_eval(image_bytes, depth_bytes, front_image_bytes, url=None):
    global policy_init, http_idx, first_running_time
    url = url or SERVER_URL
    data = {"reset": policy_init, "idx": http_idx}
    json_data = json.dumps(data)

    policy_init = False
    files = {
        'image': ('rgb_image', image_bytes, 'image/jpeg'),
        'depth': ('depth_image', depth_bytes, 'image/png'),
    }
    start = time.time()
    response = requests.post(url, files=files, data={'json': json_data}, timeout=100)
    print(f"response {response.text}")
    http_idx += 1
    if http_idx == 0:
        first_running_time = time.time()
    print(f"idx: {http_idx} after http {time.time() - start}")

    return json.loads(response.text)


def control_thread():
    global desired_v, desired_w
    while True:
        global current_control_mode
        if navigation_stopped:
            time.sleep(0.1)
            continue
        if current_control_mode == ControlMode.MPC_Mode:
            odom_rw_lock.acquire_read()
            odom = manager.odom.copy() if manager.odom else None
            odom_rw_lock.release_read()
            if mpc is not None and manager is not None and odom is not None:
                local_mpc = mpc
                opt_u_controls, opt_x_states = local_mpc.solve(np.array(odom))
                v, w = opt_u_controls[0, 0], opt_u_controls[0, 1]

                desired_v, desired_w = v, w
                manager.move(v, 0.0, w)
                print_control(ControlMode.MPC_Mode, v, w)
        elif current_control_mode == ControlMode.PID_Mode:
            odom_rw_lock.acquire_read()
            odom = manager.odom.copy() if manager.odom else None
            odom_rw_lock.release_read()
            homo_odom = manager.homo_odom.copy() if manager.homo_odom is not None else None
            vel = manager.vel.copy() if manager.vel is not None else None
            homo_goal = manager.homo_goal.copy() if manager.homo_goal is not None else None

            if homo_odom is not None and vel is not None and homo_goal is not None:
                v, w, e_p, e_r = pid.solve(homo_odom, homo_goal, vel)
                if v < 0.0:
                    v = 0.0
                desired_v, desired_w = v, w
                manager.move(v, 0.0, w)
                print_control(ControlMode.PID_Mode, v, w, e_p, e_r, homo_odom, homo_goal, vel)

        time.sleep(0.1)


def planning_thread():
    global trajs_in_world, navigation_stopped

    while True:
        start_time = time.time()
        DESIRED_TIME = 0.3
        time.sleep(0.05)

        if navigation_stopped:
            time.sleep(0.1)
            continue

        if not manager.new_image_arrived:
            time.sleep(0.01)
            continue
        manager.new_image_arrived = False
        rgb_depth_rw_lock.acquire_read()
        rgb_bytes = copy.deepcopy(manager.rgb_bytes)
        depth_bytes = copy.deepcopy(manager.depth_bytes)
        infer_rgb = copy.deepcopy(manager.rgb_image)
        infer_depth = copy.deepcopy(manager.depth_image)
        rgb_time = manager.rgb_time
        rgb_depth_rw_lock.release_read()
        odom_rw_lock.acquire_read()
        min_diff = 1e10
        # time_diff = 1e10
        odom_infer = None
        for odom in manager.odom_queue:
            diff = abs(odom[0] - rgb_time)
            if diff < min_diff:
                min_diff = diff
                odom_infer = copy.deepcopy(odom[1])
                # time_diff = odom[0] - rgb_time
        # odom_time = manager.odom_timestamp
        odom_rw_lock.release_read()

        if odom_infer is not None and rgb_bytes is not None and depth_bytes is not None:
            global frame_data
            frame_data[http_idx] = {
                'infer_rgb': copy.deepcopy(infer_rgb),
                'infer_depth': copy.deepcopy(infer_depth),
                'infer_odom': copy.deepcopy(odom_infer),
            }
            if len(frame_data) > 100:
                del frame_data[min(frame_data.keys())]
            response = dual_sys_eval(rgb_bytes, depth_bytes, None)

            global current_control_mode
            traj_len = 0.0
            if 'trajectory' in response:
                trajectory = response['trajectory']
                trajs_in_world = []
                odom = odom_infer
                traj_len = np.linalg.norm(trajectory[-1][:2])
                print(f"traj len {traj_len}")
                for i, traj in enumerate(trajectory):
                    if i < 3:
                        continue
                    x_, y_, yaw_ = odom[0], odom[1], odom[2]

                    w_T_b = np.array(
                        [
                            [np.cos(yaw_), -np.sin(yaw_), 0, x_],
                            [np.sin(yaw_), np.cos(yaw_), 0, y_],
                            [0.0, 0.0, 1.0, 0],
                            [0.0, 0.0, 0.0, 1.0],
                        ]
                    )
                    w_P = (w_T_b @ (np.array([traj[0], traj[1], 0.0, 1.0])).T)[:2]
                    trajs_in_world.append(w_P)
                trajs_in_world = np.array(trajs_in_world)
                print(f"{time.time()} update traj")

                manager.last_trajs_in_world = trajs_in_world
                mpc_rw_lock.acquire_write()
                global mpc
                if mpc is None:
                    mpc = Mpc_controller(np.array(trajs_in_world))
                else:
                    mpc.update_ref_traj(np.array(trajs_in_world))
                manager.request_cnt += 1
                mpc_rw_lock.release_write()
                current_control_mode = ControlMode.MPC_Mode
            elif 'discrete_action' in response:
                actions = response['discrete_action']
                if actions == [0]:
                    if not navigation_stopped:
                        navigation_stopped = True
                        instruction = response.get('instruction', '')
                        manager.move(0.0, 0.0, 0.0)
                        manager.release_cameras()
                        manager.publish_status('STOP', instruction)
                        manager.get_logger().warning(
                            'InternNav STOP published; navigation controller halted'
                        )
                        manager.request_stop_handoff(instruction)
                elif actions != [5] and actions != [9]:
                    manager.incremental_change_goal(actions)
                    current_control_mode = ControlMode.PID_Mode
        else:
            print(
                f"skip planning. odom_infer: {odom_infer is not None} rgb_bytes: {rgb_bytes is not None} depth_bytes: {depth_bytes is not None}"
            )
            time.sleep(0.1)

        time.sleep(max(0, DESIRED_TIME - (time.time() - start_time)))


class Go2Manager(Node):
    def __init__(self, args):
        super().__init__('go2_manager')
        self.args = args
        if getattr(args, 'dry_run', False):
            self.get_logger().warning('DRY RUN: planning and inference enabled; motion commands disabled.')
        self.stop_handoff_requested = False

        self.odom_sub = self.create_subscription(SportModeState, args.odom_topic, self.odom_callback, 10)

        # publisher
        self.control_pub = self.create_publisher(Request, args.control_topic, 5)
        self.status_pub = self.create_publisher(String, args.status_topic, 10)

        # class member variable
        self.rgb_image = None
        self.rgb_bytes = None
        self.depth_image = None
        self.depth_bytes = None
        self.new_image_arrived = False
        self.new_vis_image_arrived = False
        self.rgb_time = 0.0
        self.camera_start_time = time.time()
        self.camera_released = False
        self.camera_failures = 0
        self.camera_failure_limit = 10
        self.first_infer_start_time = self.camera_start_time + args.camera_warmup + args.first_infer_delay
        self.rgb_cap = None
        self.depth_cap = None
        self.rs_pipeline = None
        self.rs_align = None
        if args.realsense:
            self.start_realsense()
        else:
            self.rgb_cap = self.open_camera(args.rgb_camera)
            self.depth_cap = self.open_depth_camera(args.depth_camera) if args.depth_camera else None
        self.rgb_usb_queue = deque(maxlen=args.usb_sync_queue_size)
        self.depth_usb_queue = deque(maxlen=args.usb_sync_queue_size)
        self.usb_sync_slop = args.usb_sync_slop
        self.create_timer(1.0 / args.camera_fps, self.camera_callback)

        self.odom = None
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.request_cnt = 0
        self.odom_cnt = 0
        self.odom_queue = deque(maxlen=50)
        self.odom_timestamp = 0.0

        self.last_s2_step = -1
        self.last_trajs_in_world = None
        self.last_all_trajs_in_world = None
        self.homo_odom = None
        self.homo_goal = None
        self.vel = None

    def publish_status(self, status, instruction=''):
        payload = {'status': status, 'instruction': instruction, 'time': time.time()}
        self.status_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def request_stop_handoff(self, instruction):
        """Atomically persist STOP metadata and ask the main spin loop to exit."""
        if not self.args.stop_handoff_file:
            return False

        handoff_path = Path(self.args.stop_handoff_file).expanduser().resolve()
        temporary_path = handoff_path.with_name(
            f'.{handoff_path.name}.{os.getpid()}.tmp'
        )
        payload = {
            'status': 'STOP',
            'instruction': str(instruction),
            'time': time.time(),
        }
        try:
            temporary_path.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding='utf-8',
            )
            os.replace(temporary_path, handoff_path)
        except OSError as exc:
            self.get_logger().error(f'Failed to write STOP handoff: {exc}')
            return False

        self.get_logger().warning(
            'STOP handoff saved; exiting InternNav client before final-metre startup'
        )
        self.stop_handoff_requested = True
        return True

    def release_cameras(self):
        self.camera_released = True
        if self.rs_pipeline is not None:
            self.rs_pipeline.stop()
            self.rs_pipeline = None
        if self.rgb_cap is not None and self.rgb_cap.isOpened():
            self.rgb_cap.release()
        if self.depth_cap is not None and self.depth_cap.isOpened():
            self.depth_cap.release()

    def handle_camera_failure(self, detail):
        global navigation_stopped
        self.camera_failures += 1
        if self.camera_failures == 1 or self.camera_failures % self.camera_failure_limit == 0:
            self.get_logger().warning(
                f'{detail}; consecutive failures={self.camera_failures}/{self.camera_failure_limit}'
            )
        if self.camera_failures >= self.camera_failure_limit and not navigation_stopped:
            navigation_stopped = True
            self.move(0.0, 0.0, 0.0)
            self.get_logger().error(
                'Camera input lost; navigation control halted'
            )
            self.release_cameras()

    def start_realsense(self):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError('RealSense mode requires pyrealsense2') from exc
        pipeline = rs.pipeline()
        config = rs.config()
        if self.args.realsense_serial:
            config.enable_device(self.args.realsense_serial)
        config.enable_stream(
            rs.stream.depth, self.args.width, self.args.height, rs.format.z16,
            int(self.args.camera_fps),
        )
        config.enable_stream(
            rs.stream.color, self.args.width, self.args.height, rs.format.bgr8,
            int(self.args.camera_fps),
        )
        profile = pipeline.start(config)
        depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        self.args.depth_scale = 1.0 / depth_scale
        self.rs_pipeline = pipeline
        self.rs_align = rs.align(rs.stream.color)
        serial = profile.get_device().get_info(rs.camera_info.serial_number)
        self.get_logger().info(
            f'opened RealSense: serial={serial}, aligned RGB-D, depth_scale={depth_scale:.8f} m/unit'
        )

    def open_camera(self, camera):
        camera_id = int(camera) if str(camera).isdigit() else camera
        cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
        if self.args.width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
        if self.args.height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
        if cap.isOpened():
            self.get_logger().info(f"opened USB camera: {camera}")
        else:
            self.get_logger().error(f"failed to open USB camera: {camera}")
        return cap

    def open_depth_camera(self, camera):
        cap = self.open_camera(camera)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        return cap

    def camera_callback(self):
        if self.camera_released:
            return
        if self.rs_pipeline is not None:
            try:
                frames = self.rs_align.process(self.rs_pipeline.wait_for_frames(timeout_ms=1000))
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
            except RuntimeError as exc:
                self.handle_camera_failure(f'failed to read RealSense frame: {exc}')
                return
            if not color_frame or not depth_frame:
                self.handle_camera_failure('RealSense RGB-D frame is incomplete')
                return
            self.camera_failures = 0
            if time.time() < self.first_infer_start_time:
                return
            self.rgb_depth_usb_callback(
                np.asanyarray(color_frame.get_data()),
                np.asanyarray(depth_frame.get_data()),
                time.time(),
            )
            return
        if not self.rgb_cap.isOpened():
            self.handle_camera_failure('RGB camera is not open')
            return

        ok, raw_image = self.rgb_cap.read()
        if not ok:
            self.handle_camera_failure('failed to read RGB image from USB camera')
            return
        self.camera_failures = 0
        if time.time() < self.first_infer_start_time:
            return

        rgb_time = time.time()
        self.rgb_usb_queue.append((rgb_time, raw_image))

        if self.depth_cap is not None and self.depth_cap.isOpened():
            ok, raw_depth = self.depth_cap.read()
            if not ok:
                self.handle_camera_failure('failed to read depth image from USB camera')
                return
            if raw_depth.ndim == 3:
                raw_depth = raw_depth[:, :, 0]
        else:
            raw_depth = np.zeros(raw_image.shape[:2], dtype=np.float32)

        depth_time = time.time()
        self.depth_usb_queue.append((depth_time, raw_depth))

        self.sync_usb_rgb_depth()

    def sync_usb_rgb_depth(self):
        if not self.rgb_usb_queue or not self.depth_usb_queue:
            return

        rgb_time, raw_image = self.rgb_usb_queue[-1]
        best_depth_time = None
        best_raw_depth = None
        min_diff = 1e10

        for depth_time, raw_depth in self.depth_usb_queue:
            diff = abs(depth_time - rgb_time)
            if diff < min_diff:
                min_diff = diff
                best_depth_time = depth_time
                best_raw_depth = raw_depth

        if best_raw_depth is None:
            return

        if min_diff > self.usb_sync_slop:
            self.get_logger().warning(
                f"skip USB rgb/depth pair. time diff {min_diff:.3f}s > {self.usb_sync_slop:.3f}s"
            )
            return

        sync_time = max(rgb_time, best_depth_time)
        self.rgb_depth_usb_callback(raw_image, best_raw_depth, sync_time)

    def rgb_depth_usb_callback(self, raw_image, raw_depth, sync_time):
        self.rgb_image = raw_image[:, :, ::-1]
        image = PIL_Image.fromarray(self.rgb_image)
        image_bytes = io.BytesIO()
        image.save(image_bytes, format='JPEG')
        image_bytes.seek(0)

        raw_depth = raw_depth.astype(np.float32)
        print(f"raw_depth.shape {raw_depth.shape}")
        raw_depth[np.isnan(raw_depth)] = 0
        raw_depth[np.isinf(raw_depth)] = 0
        self.depth_image = raw_depth / self.args.depth_scale
        self.depth_image -= 0.0
        self.depth_image[np.where(self.depth_image < 0)] = 0
        depth = (np.clip(self.depth_image * 10000.0, 0, 65535)).astype(np.uint16)
        depth = PIL_Image.fromarray(depth)
        depth_bytes = io.BytesIO()
        depth.save(depth_bytes, format='PNG')
        depth_bytes.seek(0)

        rgb_depth_rw_lock.acquire_write()
        self.rgb_bytes = image_bytes

        self.rgb_time = sync_time
        self.last_rgb_time = self.rgb_time

        self.depth_bytes = depth_bytes
        self.depth_time = sync_time
        self.last_depth_time = self.depth_time

        rgb_depth_rw_lock.release_write()

        self.new_vis_image_arrived = True
        self.new_image_arrived = True

    def odom_callback(self, msg):
        self.odom_cnt += 1
        odom_rw_lock.acquire_write()
        yaw = msg.imu_state.rpy[2]
        self.odom = [msg.position[0], msg.position[1], yaw]
        self.linear_vel = msg.velocity[0]
        self.angular_vel = msg.yaw_speed
        self.odom_queue.append((time.time(), copy.deepcopy(self.odom)))
        self.odom_timestamp = time.time()
        odom_rw_lock.release_write()

        R0 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        self.homo_odom = np.eye(4)
        self.homo_odom[:2, :2] = R0
        self.homo_odom[:2, 3] = self.odom[:2]
        self.vel = [self.linear_vel, self.angular_vel]

        if self.odom_cnt == 1:
            self.homo_goal = self.homo_odom.copy()

    def incremental_change_goal(self, actions):
        if self.homo_goal is None:
            raise ValueError("Please initialize homo_goal before change it!")
        homo_goal = self.homo_odom.copy()
        for each_action in actions:
            if each_action == 0:
                pass
            elif each_action == 1:
                yaw = math.atan2(homo_goal[1, 0], homo_goal[0, 0])
                homo_goal[0, 3] += 0.12 * np.cos(yaw)
                homo_goal[1, 3] += 0.12 * np.sin(yaw)
            elif each_action == 2:
                angle = math.radians(10)
                rotation_matrix = np.array(
                    [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
                )
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
            elif each_action == 3:
                angle = -math.radians(10.0)
                rotation_matrix = np.array(
                    [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
                )
                homo_goal[:3, :3] = np.dot(rotation_matrix, homo_goal[:3, :3])
        self.homo_goal = homo_goal

    def move(self, vx, vy, vyaw):
        if getattr(self.args, 'dry_run', False):
            return
        parameter = json.dumps({"x": vx, "y": vy, "z": vyaw})
        header = RequestHeader()
        header.identity._api_id = 1008
        header.identity.id = time.monotonic_ns()
        request = Request(parameter=parameter, header=header)

        self.control_pub.publish(request)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb_camera", default="4", help="USB RGB camera index or device path")
    parser.add_argument("--depth_camera", default="2", help="USB depth camera index or device path")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera_fps", type=float, default=30.0)
    parser.add_argument("--realsense", action="store_true", help="Use aligned RealSense RGB-D")
    motion_mode = parser.add_mutually_exclusive_group()
    motion_mode.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="Run inference and planning without publishing motion commands (default)",
    )
    motion_mode.add_argument(
        "--execute",
        dest="dry_run",
        action="store_false",
        help="Explicitly allow publishing robot motion commands",
    )
    parser.add_argument("--realsense_serial", default="")
    parser.add_argument("--camera_warmup", type=float, default=2.0)
    parser.add_argument("--first_infer_delay", type=float, default=3.0)
    parser.add_argument("--depth_scale", type=float, default=1000.0)
    parser.add_argument("--usb_sync_queue_size", type=int, default=1)
    parser.add_argument("--usb_sync_slop", type=float, default=0.1)
    parser.add_argument("--odom_topic", default="/lf/sportmodestate")
    parser.add_argument("--control_topic", default="/api/sport/request")
    parser.add_argument("--status_topic", default="/internnav/status")
    parser.add_argument(
        "--stop_handoff_file",
        default="",
        help="Write STOP metadata here, then exit so the launcher can release InternVLA resources.",
    )
    parser.add_argument("--control_print_interval", type=float, default=1.0, help="Seconds between control prints")
    args = parser.parse_args()

    control_thread_instance = threading.Thread(target=control_thread)
    planning_thread_instance = threading.Thread(target=planning_thread)
    control_thread_instance.daemon = True
    planning_thread_instance.daemon = True
    rclpy.init()

    try:
        manager = Go2Manager(args)

        control_thread_instance.start()
        planning_thread_instance.start()

        while rclpy.ok() and not manager.stop_handoff_requested:
            rclpy.spin_once(manager, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if manager is not None:
            manager.release_cameras()
            manager.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
