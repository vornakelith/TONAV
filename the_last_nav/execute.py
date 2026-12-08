#!/usr/bin/env python3
"""Orchestrate the final-metre detection, tracking and docking task.

This is the only automatic-docking entry point.  The imported modules remain
small reusable tools: DINO selects an initial pixel box, SAM2 tracks it,
the Kalman filter estimates its 3-D operation point, the docking controller
runs the state machine, and the low-level controller owns hardware I/O.
"""

try:
    from dino_detection import (
        DinoDetectorProcess,
        add_detection_arguments,
        validate_detection_args,
    )
    from docking import NearFieldDockingNode
    from docking_config import (
        build_parser as build_docking_parser,
        ensure_ros_interpreter,
        validate_docking_args,
    )
    from low_level_control import LowLevelControl
    from target_kalman import OperationPointKalmanFilter
    from tracking import SAM2Tracker
except ModuleNotFoundError:  # package-style imports
    from the_last_nav.dino_detection import (
        DinoDetectorProcess,
        add_detection_arguments,
        validate_detection_args,
    )
    from the_last_nav.docking import NearFieldDockingNode
    from the_last_nav.docking_config import (
        build_parser as build_docking_parser,
        ensure_ros_interpreter,
        validate_docking_args,
    )
    from the_last_nav.low_level_control import LowLevelControl
    from the_last_nav.target_kalman import OperationPointKalmanFilter
    from the_last_nav.tracking import SAM2Tracker


def build_parser():
    parser = build_docking_parser()
    parser.description = "Execute the final-metre DINO/SAM2 docking task"
    parser.set_defaults(window_name="Final-metre target docking")
    return add_detection_arguments(parser)


def create_controller(args):
    """Compose the four tools used by the final-metre controller."""
    detector = DinoDetectorProcess(args)
    try:
        return NearFieldDockingNode(
            args,
            target_detector=detector,
            tracker_factory=SAM2Tracker,
            target_filter_factory=OperationPointKalmanFilter,
            low_level_factory=LowLevelControl,
        )
    except Exception:
        detector.close()
        raise


def main():
    args = build_parser().parse_args()
    validate_docking_args(args)
    validate_detection_args(args)
    ensure_ros_interpreter()

    import rclpy

    rclpy.init()
    node = None
    try:
        node = create_controller(args)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
