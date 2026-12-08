"""No robot node is constructed; publishers and shell execution are intercepted."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]


class FullDryRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / 'scripts/realworld'))
        spec = importlib.util.spec_from_file_location('dry_run_client', ROOT / 'scripts/realworld/http_internvla_client.py')
        cls.client = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.client)

    def test_navigation_dry_run_never_publishes_motion(self):
        node = SimpleNamespace(args=SimpleNamespace(dry_run=True), control_pub=Mock())
        for command in ((.3, .2, -.4), (0., 0., 0.), (-.3, 0., .1)):
            self.client.Go2Manager.move(node, *command)
        node.control_pub.publish.assert_not_called()

    def test_navigation_execute_preserves_velocity_message(self):
        node = SimpleNamespace(args=SimpleNamespace(dry_run=False), control_pub=Mock())
        self.client.Go2Manager.move(node, .2, 0., -.3)
        node.control_pub.publish.assert_called_once()
        message = node.control_pub.publish.call_args.args[0]
        self.assertEqual(json.loads(message.parameter), {'x': .2, 'y': 0., 'z': -.3})
        self.assertEqual(message.header.identity._api_id, 1008)

    def test_last_meter_without_execute_cannot_publish_even_when_armed(self):
        from the_last_nav.low_level_control import LowLevelControl
        control = SimpleNamespace(args=SimpleNamespace(execute=False), _publish_velocity=Mock(),
                                  publish_stop=Mock(), last_command=None)
        LowLevelControl.publish_command(control, .2, .1, .3, armed=True)
        LowLevelControl.publish_stop(control)
        control._publish_velocity.assert_not_called()

    def test_full_entrypoint_forwards_one_explicit_mode_only(self):
        # Intercept the final `exec bash` so neither navigation nor motion runs.
        with tempfile.TemporaryDirectory() as directory:
            fake_bash = Path(directory) / 'bash'
            fake_bash.write_text('#!/usr/bin/python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
            fake_bash.chmod(0o755)
            environment = os.environ.copy()
            environment['PATH'] = directory + os.pathsep + environment['PATH']
            for pipeline in ('full', 'nav'):
                for mode in ('--dry-run', '--execute'):
                    result = subprocess.run(['/bin/bash', str(ROOT / 'deploy/internnav-real/entrypoint.sh'),
                                             pipeline, mode], env=environment, capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    expected = ['the_last_nav/run_all.sh', mode]
                    if pipeline == 'nav':
                        expected.append('--nav-only')
                    self.assertEqual(json.loads(result.stdout.strip().splitlines()[-1]), expected)
                for invalid in ([], ['--unknown'], ['--dry-run', '--execute']):
                    result = subprocess.run(['/bin/bash', str(ROOT / 'deploy/internnav-real/entrypoint.sh'),
                                             pipeline, *invalid], env=environment, capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.returncode, 2)


if __name__ == '__main__':
    unittest.main()
