#!/usr/bin/env python3
"""Command-line configuration for automatic DINO-based docking.

The docking algorithm lives in :mod:`docking`; RGB-D and chassis I/O live in
:mod:`low_level_control`.  This module creates and validates configuration only;
it does not create a ROS node or access hardware.
"""

import argparse
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def default_sam2_checkpoint():
    candidates = (
        PROJECT_ROOT / 'checkpoints' / 'sam2.1_hiera_small.pt',
        PROJECT_ROOT
        / 'third_party'
        / 'sam2'
        / 'checkpoints'
        / 'sam2.1_hiera_small.pt',
    )
    return str(next((path for path in candidates if path.is_file()), candidates[0]))


def build_parser():
    parser = argparse.ArgumentParser(
        description='Automatic DINO/SAM2 near-field docking controller'
    )

    camera = parser.add_argument_group('RGB-D input')
    camera.add_argument('--rgb-camera', default='4')
    camera.add_argument('--depth-camera', default='2')
    camera.add_argument('--width', type=int, default=640)
    camera.add_argument('--height', type=int, default=480)
    camera.add_argument('--camera-fps', type=int, default=30)
    camera.add_argument(
        '--camera-warmup-time',
        type=float,
        default=2.0,
        help='Seconds to stream frames before the first DINO detection',
    )
    camera.add_argument('--realsense', action='store_true')
    camera.add_argument('--realsense-serial', default='')
    camera.add_argument('--rgb-topic', default='')
    camera.add_argument('--depth-topic', default='')
    camera.add_argument('--depth-scale', type=float, default=1000.0)
    camera.add_argument(
        '--depth-byte-order', choices=('little', 'big'), default='little'
    )

    ros = parser.add_argument_group('ROS, display and visualization')
    ros.add_argument('--control-hz', type=float, default=10.0)
    ros.add_argument('--odom-topic', default='/lf/sportmodestate')
    ros.add_argument('--control-topic', default='/api/sport/request')
    ros.add_argument('--window-name', default='Near-field cabinet docking')
    ros.add_argument(
        '--visualization-output-dir',
        default=str(PROJECT_ROOT / 'output2' / 'approach_visualizations'),
        help='Root directory for DINO/SAM2/Kalman images in MMDDHH_index runs',
    )
    ros.add_argument(
        '--visualization-save-interval',
        type=float,
        default=2.0,
        help='Minimum seconds between saved SAM2/Kalman images',
    )
    ros.add_argument(
        '--visualization-frame-interval',
        type=int,
        default=10,
        help='Minimum tracking frames / completed SAM2 updates between saves; first result is always saved',
    )
    ros.add_argument(
        '--no-save-visualizations',
        dest='save_visualizations',
        action='store_false',
        help='Show the live window without saving perception images',
    )
    parser.set_defaults(save_visualizations=True)

    tracking = parser.add_argument_group('SAM2 tracking')
    tracking.add_argument(
        '--sam2-checkpoint',
        default=default_sam2_checkpoint(),
    )
    tracking.add_argument(
        '--sam2-config', default='configs/sam2.1/sam2.1_hiera_s.yaml'
    )
    tracking.add_argument('--sam2-device', default='auto')
    tracking.add_argument('--sam2-min-score', type=float, default=0.15)
    tracking.add_argument('--sam2-correction-iou', type=float, default=0.20)
    tracking.add_argument('--sam2-correction-mask-iou', type=float, default=0.10)
    tracking.add_argument('--sam2-conda-env', default='sam2')
    tracking.add_argument('--sam2-conda-executable', default='')
    tracking.add_argument('--track-min-iou', type=float, default=0.08)
    tracking.add_argument('--track-max-center-distance', type=float, default=0.85)
    tracking.add_argument('--track-min-area-ratio', type=float, default=0.35)
    tracking.add_argument('--track-max-area-ratio', type=float, default=2.80)
    tracking.add_argument(
        '--track-max-depth-relative-change', type=float, default=0.35
    )
    tracking.add_argument('--tracking-stable-frames', type=int, default=5)
    tracking.add_argument(
        '--max-kalman-only-time',
        type=float,
        default=0.50,
        help='Stop chassis output if SAM2 has not returned within this many seconds',
    )

    geometry = parser.add_argument_group('Camera geometry and filtering')
    geometry.add_argument('--camera-fx', type=float, default=608.72)
    geometry.add_argument('--camera-fy', type=float, default=608.72)
    geometry.add_argument('--camera-cx', type=float, default=329.76)
    geometry.add_argument('--camera-cy', type=float, default=252.42)
    geometry.add_argument('--camera-offset-x', type=float, default=0.0)
    geometry.add_argument('--camera-offset-y', type=float, default=0.0)
    geometry.add_argument('--camera-offset-z', type=float, default=0.0)
    geometry.add_argument('--mask-depth-dilate', type=int, default=2)
    geometry.add_argument('--kf-acceleration-std', type=float, default=0.35)
    geometry.add_argument('--kf-pixel-std', type=float, default=4.0)
    geometry.add_argument('--kf-depth-std', type=float, default=0.03)
    geometry.add_argument('--kf-gate-threshold', type=float, default=16.27)

    motion = parser.add_argument_group('Docking motion')
    # Calibrated presets: task1=0.61 m, task2=0.36 m, task3=0.53 m.
    # Override this default with --stop-distance for another task preset.
    # motion.add_argument('--stop-distance', type=float, default=0.68) #柜子0.68
    # motion.add_argument('--stop-distance', type=float, default=0.55)  #台灯0.62
    # motion.add_argument('--stop-distance', type=float, default=0.68)   #马桶 0.65
    # motion.add_argument('--stop-distance', type=float, default=0.56)   #laptop 0.6
    motion.add_argument('--stop-distance', type=float, default=0.52)   #
    motion.add_argument('--distance-tolerance', type=float, default=0.03)
    motion.add_argument('--hard-stop-distance', type=float, default=0.20)
    motion.add_argument('--lateral-hard-stop-distance', type=float, default=0.28)
    motion.add_argument('--slow-zone', type=float, default=0.25)
    motion.add_argument('--linear-gain', type=float, default=0.35)
    motion.add_argument('--min-linear', type=float, default=0.16)
    motion.add_argument('--max-linear', type=float, default=0.22)
    motion.add_argument('--slow-linear', type=float, default=0.18)
    motion.add_argument('--creep-zone', type=float, default=0.20)
    motion.add_argument('--creep-on-time', type=float, default=0.30)
    motion.add_argument('--creep-off-time', type=float, default=0.23)
    motion.add_argument('--angular-gain', type=float, default=0.95)
    motion.add_argument('--min-angular', type=float, default=0.22)
    motion.add_argument('--max-angular', type=float, default=0.30)
    motion.add_argument('--approach-angular-gain', type=float, default=0.40)
    motion.add_argument('--approach-min-angular', type=float, default=0.08)
    motion.add_argument('--approach-max-angular', type=float, default=0.12)
    motion.add_argument(
        '--alignment-mode', choices=('lateral', 'rotate'), default='rotate'
    )
    motion.add_argument('--lateral-gain', type=float, default=0.12)
    motion.add_argument('--min-lateral', type=float, default=0.015)
    motion.add_argument('--max-lateral', type=float, default=0.05)
    motion.add_argument('--approach-max-lateral', type=float, default=0.025)
    motion.add_argument('--align-tolerance', type=float, default=0.08)
    motion.add_argument('--realign-tolerance', type=float, default=0.20)

    safety = parser.add_argument_group('Depth safety and readiness')
    safety.add_argument('--depth-inner-scale', type=float, default=0.55)
    safety.add_argument('--min-valid-depth', type=float, default=0.15)
    safety.add_argument('--max-valid-depth', type=float, default=4.0)
    safety.add_argument('--min-valid-ratio', type=float, default=0.10)
    safety.add_argument('--depth-roi-scale-x', type=float, default=1.0)
    safety.add_argument('--depth-roi-scale-y', type=float, default=1.0)
    safety.add_argument('--depth-roi-offset-x', type=float, default=0.0)
    safety.add_argument('--depth-roi-offset-y', type=float, default=0.0)
    safety.add_argument('--max-lost-frames', type=int, default=5)
    safety.add_argument('--ready-frames', type=int, default=30)
    safety.add_argument('--ready-velocity-tolerance', type=float, default=0.015)
    safety.add_argument('--execute', action='store_true')
    return parser


def ensure_ros_interpreter():
    """Re-exec with the system ROS Python when launched from Conda."""
    try:
        __import__('rclpy')
    except (ImportError, ModuleNotFoundError):
        pass
    else:
        return

    candidates = [os.environ.get('ROS_PYTHON_EXECUTABLE'), '/usr/bin/python3']
    current = os.path.realpath(sys.executable)
    candidate = next(
        (
            Path(item).expanduser()
            for item in candidates
            if item
            and Path(item).expanduser().exists()
            and os.path.realpath(Path(item).expanduser()) != current
        ),
        None,
    )
    if candidate is None:
        raise RuntimeError(
            'rclpy is unavailable and no alternate ROS Python interpreter was found'
        )

    environment = os.environ.copy()
    environment.pop('PYTHONHOME', None)
    environment.pop('VIRTUAL_ENV', None)
    python_path = environment.get('PYTHONPATH', '')
    if python_path:
        environment['PYTHONPATH'] = os.pathsep.join(
            item for item in python_path.split(os.pathsep) if 'conda' not in item.lower()
        )
    print(f'Switching to ROS Python: {candidate}', file=sys.stderr)
    os.execve(str(candidate), [str(candidate), *sys.argv], environment)


def validate_docking_args(args):
    if args.visualization_frame_interval < 1:
        raise ValueError('visualization-frame-interval must be positive')
    if args.realsense and (args.rgb_topic or args.depth_topic):
        raise ValueError('--realsense cannot be combined with ROS image topics')
    if bool(args.rgb_topic) != bool(args.depth_topic):
        raise ValueError('--rgb-topic and --depth-topic must be supplied together')
    if args.depth_scale <= 0 or args.control_hz <= 0:
        raise ValueError('depth-scale and control-hz must be positive')
    if args.camera_warmup_time < 0.0:
        raise ValueError('camera-warmup-time cannot be negative')
    if args.visualization_save_interval <= 0.0:
        raise ValueError('visualization-save-interval must be positive')
    if not 0.0 <= args.sam2_min_score <= 1.0:
        raise ValueError('sam2-min-score must be between 0 and 1')
    if not 0.0 <= args.sam2_correction_iou <= 1.0:
        raise ValueError('sam2-correction-iou must be between 0 and 1')
    if not 0.0 <= args.sam2_correction_mask_iou <= 1.0:
        raise ValueError('sam2-correction-mask-iou must be between 0 and 1')
    if not 0.0 <= args.track_min_iou <= 1.0:
        raise ValueError('track-min-iou must be between 0 and 1')
    if args.track_max_center_distance <= 0.0:
        raise ValueError('track-max-center-distance must be positive')
    if not 0.0 < args.track_min_area_ratio <= args.track_max_area_ratio:
        raise ValueError(
            'require 0 < track-min-area-ratio <= track-max-area-ratio'
        )
    if not 0.0 <= args.track_max_depth_relative_change <= 1.0:
        raise ValueError(
            'track-max-depth-relative-change must be between 0 and 1'
        )
    if args.tracking_stable_frames <= 0:
        raise ValueError('tracking-stable-frames must be positive')
    if args.max_kalman_only_time <= 0.0:
        raise ValueError('max-kalman-only-time must be positive')
    if args.camera_fx <= 0 or args.camera_fy <= 0:
        raise ValueError('camera focal lengths must be positive')
    if args.mask_depth_dilate < 0:
        raise ValueError('mask-depth-dilate cannot be negative')
    if min(
        args.kf_acceleration_std,
        args.kf_pixel_std,
        args.kf_depth_std,
        args.kf_gate_threshold,
    ) <= 0:
        raise ValueError('Kalman filter parameters must be positive')
    if args.stop_distance <= args.distance_tolerance:
        raise ValueError('stop-distance must exceed distance-tolerance')
    if args.hard_stop_distance < args.min_valid_depth:
        raise ValueError('hard-stop-distance cannot be below min-valid-depth')
    if args.hard_stop_distance >= args.stop_distance - args.distance_tolerance:
        raise ValueError('hard-stop-distance must be below the stopping band')
    if not 0 < args.min_linear <= args.slow_linear <= args.max_linear:
        raise ValueError('require 0 < min-linear <= slow-linear <= max-linear')
    if args.creep_zone <= args.distance_tolerance:
        raise ValueError('creep-zone must exceed distance-tolerance')
    if args.creep_on_time <= 0 or args.creep_off_time <= 0:
        raise ValueError('creep timing must be positive')
    if args.ready_frames <= 0 or args.ready_velocity_tolerance <= 0:
        raise ValueError('readiness parameters must be positive')
    if not 0 <= args.min_angular <= args.max_angular:
        raise ValueError('require 0 <= min-angular <= max-angular')
    if not 0 <= args.approach_min_angular <= args.approach_max_angular:
        raise ValueError(
            'require 0 <= approach-min-angular <= approach-max-angular'
        )
    if args.align_tolerance >= args.realign_tolerance:
        raise ValueError('align-tolerance must be below realign-tolerance')


__all__ = [
    'build_parser',
    'ensure_ros_interpreter',
    'validate_docking_args',
]
