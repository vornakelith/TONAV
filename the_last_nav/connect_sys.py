#!/usr/bin/env python3
"""Start the final-metre executor for an InternNav STOP instruction.

Data flow::

    /internnav/status {"status": "STOP", "instruction": "..."}
        -> extract_target(instruction)
        -> execute.py --target-hint TARGET
"""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
except (ImportError, ModuleNotFoundError):
    rclpy = None
    Node = object
    String = None


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_EXECUTION_SCRIPT = SCRIPT_DIR / "execute.py"
PRONOUNS = {"it", "this", "that", "this object", "that object"}


def parse_stop_message(payload):
    """Return ``(is_stop, instruction)`` for the client's status message."""
    text = str(payload).strip()
    if text.upper() == "STOP":
        return True, ""
    try:
        message = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False, ""
    if not isinstance(message, dict):
        return False, ""
    stopped = str(message.get("status", "")).strip().upper() == "STOP"
    instruction = str(message.get("instruction", "")).strip()
    return stopped, instruction


def _clean_target(value):
    target = re.sub(r"\s+", " ", value).strip(" .,;:!?\"'")
    target = re.sub(r"^(?:the|a|an)\s+", "", target, flags=re.IGNORECASE)
    # Cut off navigation details that are not part of the visual object name.
    target = re.split(
        r"\s+(?:and\s+(?=(?:go|turn|move|approach|stop|enter|continue|head|walk|pass)\b)"
        r"|when\b|until\b|directly\s+ahead\b|on\s+your\b|inside\s+the\s+room\b"
        r"|about\s+\d)",
        target,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    target = re.sub(r"\s+and$", "", target, flags=re.IGNORECASE)
    return target.strip(" .,;:!?\"'")


def _targets_before_stop(text):
    """Collect visual objects mentioned as navigation destinations."""
    patterns = (
        r"\b(?:approach|approaching|reach|reaching|find|enter|entering)\s+"
        r"(?:directly\s+)?(?:the|a|an)\s+([^.!?;,]+)",
        r"\b(?:go|move|head|walk|proceed|continue|turn)(?:\s+\w+){0,3}\s+"
        r"(?:toward|towards|to)\s+(?:the|a|an)\s+([^.!?;,]+)",
        r"\b(?:pass|passed|go|walk|move)(?:\s+\w+){0,2}\s+through\s+"
        r"(?:the|a|an)\s+([^.!?;,]+)",
        r"\balongside\s+(?:the|a|an)\s+([^.!?;,]+)",
    )
    matches = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            target = _clean_target(match.group(1))
            if target:
                matches.append((match.start(), target))
    return [target for _, target in sorted(matches)]


def _most_descriptive(reference, candidates):
    """Resolve ``cabinet``/``it`` to an earlier, more descriptive phrase."""
    reference = _clean_target(reference)
    if reference.lower() in PRONOUNS or not reference:
        if not candidates:
            return ""
        reference = candidates[-1]
    related = [
        candidate
        for candidate in candidates
        if re.search(rf"\b{re.escape(reference)}\b", candidate, flags=re.IGNORECASE)
        or re.search(rf"\b{re.escape(candidate)}\b", reference, flags=re.IGNORECASE)
    ]
    return max([reference, *related], key=lambda item: len(item.split()))


def extract_target(instruction):
    """Extract the object that InternNav intends to stop in front of."""
    instruction = re.sub(r"\s+", " ", str(instruction)).strip()
    stop_matches = list(re.finditer(r"\bstop\b", instruction, flags=re.IGNORECASE))
    if not instruction or not stop_matches:
        return ""

    stop = stop_matches[-1]
    before, after = instruction[: stop.start()], instruction[stop.end() :]
    candidates = _targets_before_stop(before)

    # Prefer an object explicitly named in the STOP clause.
    direct_patterns = (
        r"\b(?:in\s+front\s+of|near|beside|next\s+to|at|by|facing)\s+"
        r"(?:the|a|an)?\s*([^.!?;,]+)",
        r"\b(?:through|past)\s+(?:the|a|an)\s+([^.!?;,]+)",
    )
    for pattern in direct_patterns:
        match = re.search(pattern, after, flags=re.IGNORECASE)
        if match:
            return _most_descriptive(match.group(1), candidates)
    return candidates[-1] if candidates else ""


class LastMeterTaskLauncher:
    """Start and stop one instruction-targeted final-metre task."""

    def __init__(self, script, python_executable, execution_args):
        self.script = Path(script).expanduser().resolve()
        self.python_executable = python_executable
        self.execution_args = list(execution_args)
        self.process = None

    @property
    def started(self):
        return self.process is not None

    def start(self, target):
        if self.started:
            return False
        command = [
            self.python_executable,
            "-u",
            str(self.script),
            *self.execution_args,
            "--target-hint",
            target,
        ]
        environment = os.environ.copy()
        environment.pop("PYTHONHOME", None)
        self.process = subprocess.Popen(
            command,
            cwd=str(SCRIPT_DIR.parent),
            env=environment,
            start_new_session=True,
        )
        return True

    def close(self):
        if self.process is None or self.process.poll() is not None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGINT)
            self.process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            if self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGTERM)


class InternNavExecutionBridge(Node):
    """Receive InternNav STOP messages and dispatch the final-metre task."""

    def __init__(self, stop_topic, launcher):
        if rclpy is None:
            raise RuntimeError("ROS2 Python packages are unavailable")
        super().__init__("internnav_execution_bridge")
        self.launcher = launcher
        self.create_subscription(String, stop_topic, self.on_status, 10)
        self.get_logger().info(f"Waiting for STOP on {stop_topic}")

    def on_status(self, message):
        stopped, instruction = parse_stop_message(message.data)
        if not stopped or self.launcher.started:
            return
        target = extract_target(instruction)
        if not target:
            self.get_logger().error(
                "STOP received, but no detection target could be extracted from instruction"
            )
            return

        self.get_logger().warning(
            f"STOP target: {target!r}; starting final-metre executor"
        )
        self.launcher.start(target)

    def close(self):
        self.launcher.close()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Launch the final-metre executor after InternNav STOP"
    )
    parser.add_argument("--stop-topic", default="/internnav/status")
    parser.add_argument(
        "--extract-target-from",
        type=Path,
        default=None,
        help="Read a STOP handoff JSON file, print its target, and exit.",
    )
    parser.add_argument("--execution-script", type=Path, default=DEFAULT_EXECUTION_SCRIPT)
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("execution_args", nargs=argparse.REMAINDER)
    return parser


def main():
    args = build_parser().parse_args()
    if args.extract_target_from is not None:
        handoff_path = args.extract_target_from.expanduser().resolve()
        payload = json.loads(handoff_path.read_text(encoding="utf-8"))
        if str(payload.get("status", "")).strip().upper() != "STOP":
            raise SystemExit(f"handoff does not contain STOP: {handoff_path}")
        target = extract_target(payload.get("instruction", ""))
        if not target:
            raise SystemExit(f"cannot extract target from handoff: {handoff_path}")
        print(target)
        return

    execution_args = (
        args.execution_args[1:]
        if args.execution_args[:1] == ["--"]
        else args.execution_args
    )
    script = args.execution_script.expanduser().resolve()
    if not script.is_file():
        raise FileNotFoundError(f"detection script not found: {script}")

    if rclpy is None:
        raise SystemExit("Run connect_sys.py with the ROS Python interpreter (/usr/bin/python3)")

    launcher = LastMeterTaskLauncher(script, args.python_executable, execution_args)

    rclpy.init()
    node = InternNavExecutionBridge(args.stop_topic, launcher)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
