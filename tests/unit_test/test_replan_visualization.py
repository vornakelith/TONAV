"""Exercise the HTTP save cadence without loading weights or robot control."""
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image


class ReplanVisualizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / 'scripts/realworld/http_internvla_server.py'
        spec = importlib.util.spec_from_file_location('replan_visualization_server', path)
        cls.server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.server)
        cls.server.app.testing = True

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root_patch = patch.object(self.server, 'PROJECT_ROOT', Path(self.temp.name))
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.server.frame_idx = 0
        self.server.output_dir = None
        self.server.reset_visualization_cadence()
        self.server.args = SimpleNamespace(
            instruction='Go to the cabinet and stop.',
            camera_intrinsic=np.eye(4), trajectory_vis_interval=3,
        )
        self.server.agent = SimpleNamespace(reset=Mock(), step=Mock(), step_manual_pixel=Mock())
        self.client = self.server.app.test_client()

    def trajectory(self, index, pixel=None):
        return SimpleNamespace(
            output_action=None, output_pixel=pixel,
            output_trajectory=np.array([[0., 0., 0.], [.5, .1, 0.], [1., .25 + index * .03, 0.]]),
        )

    def post(self, index, payload=None, route='/eval_dual'):
        image = io.BytesIO()
        Image.new('RGB', (640, 480), (index * 10, 30, 80)).save(image, format='PNG')
        image.seek(0)
        depth = io.BytesIO()
        Image.fromarray(np.zeros((480, 640), dtype=np.uint16)).save(depth, format='PNG')
        depth.seek(0)
        response = self.client.post(route, data={
            'image': (image, 'rgb.png'), 'depth': (depth, 'depth.png'),
            'json': json.dumps(payload or {}),
        })
        self.assertEqual(response.status_code, 200)
        return response.get_json()

    def test_same_goal_replans_saved_every_three_with_current_image_and_trajectory(self):
        results = [self.trajectory(i, [120, 220] if i == 0 else None) for i in range(7)]
        self.server.agent.step.side_effect = results
        with patch.object(self.server, 'annotate_image', wraps=self.server.annotate_image) as draw:
            for i, result in enumerate(results):
                # Every response still contains the latest plan, even if its image is skipped.
                self.assertEqual(self.post(i)['trajectory'], result.output_trajectory.tolist())
        self.assertEqual([call.args[0] for call in draw.call_args_list], [0, 3, 6])
        self.assertEqual(self.server.agent.step.call_count, 7)
        for call, index in zip(draw.call_args_list, (0, 3, 6)):
            self.assertTrue(call.args[5].is_relative_to(Path(self.temp.name) / 'output2'))
            self.assertEqual(call.args[3], results[index].output_trajectory.tolist())
            with Image.open(call.args[5] / f'rgb_{index:04d}_annotated.png') as saved:
                self.assertEqual(saved.getpixel((5, 479)), (index * 10, 30, 80))
        # A pixel measured on the previous S2 image must not be drawn on a new image.
        self.assertIsNone(draw.call_args_list[1].args[4])
        self.assertIn('S1 replan', draw.call_args_list[1].args[2])

    def test_interval_one_records_every_replan_without_goal_pixel(self):
        self.server.args.trajectory_vis_interval = 1
        self.server.agent.step.side_effect = [self.trajectory(i) for i in range(4)]
        with patch.object(self.server, 'annotate_image', wraps=self.server.annotate_image) as draw:
            for i in range(4):
                self.post(i)
        self.assertEqual([call.args[0] for call in draw.call_args_list], [0, 1, 2, 3])

    def test_new_goal_saves_immediately_and_restarts_interval(self):
        self.server.agent.step.side_effect = [
            self.trajectory(i, [100, 200] if i in (0, 2) else None) for i in range(6)
        ]
        with patch.object(self.server, 'annotate_image', wraps=self.server.annotate_image) as draw:
            for i in range(6):
                self.post(i)
        self.assertEqual([call.args[0] for call in draw.call_args_list], [0, 2, 5])

    def test_actions_and_first_following_trajectory_are_saved(self):
        action = lambda values: SimpleNamespace(output_action=values, output_pixel=None, output_trajectory=None)
        self.server.agent.step.side_effect = [
            self.trajectory(0), self.trajectory(1), action([0]), action([2]), self.trajectory(4),
        ]
        with patch.object(self.server, 'annotate_image', wraps=self.server.annotate_image) as draw:
            responses = [self.post(i) for i in range(5)]
        self.assertEqual([call.args[0] for call in draw.call_args_list], [0, 2, 3, 4])
        self.assertEqual(responses[2]['instruction'], self.server.args.instruction)

    def test_episode_reset_saves_first_plan_again(self):
        self.server.agent.step.side_effect = [self.trajectory(i) for i in range(3)]
        with patch.object(self.server, 'annotate_image', wraps=self.server.annotate_image) as draw:
            self.post(0)
            self.post(1)
            self.post(2, {'reset': True})
        self.assertEqual([call.args[0] for call in draw.call_args_list], [0, 0])
        self.assertEqual(self.server.agent.reset.call_count, 2)
        first_dir, second_dir = [call.args[5] for call in draw.call_args_list]
        self.assertNotEqual(first_dir, second_dir)
        self.assertRegex(first_dir.name, r'^\d{6}_0$')
        self.assertRegex(second_dir.name, r'^\d{6}_1$')
        self.assertTrue((first_dir / 'rgb_0000_annotated.png').is_file())
        self.assertTrue((second_dir / 'rgb_0000_annotated.png').is_file())

    def test_manual_pixel_requests_always_saved(self):
        self.server.args.trajectory_vis_interval = 100
        self.server.agent.step_manual_pixel.side_effect = [self.trajectory(i, [120, 200]) for i in range(2)]
        with patch.object(self.server, 'annotate_image', wraps=self.server.annotate_image) as draw:
            for i in range(2):
                self.assertTrue(self.post(i, {'pixel': [200, 120]}, '/eval_manual_pixel')['visualization'])
        self.assertEqual([call.args[0] for call in draw.call_args_list], [0, 1])

    def test_interval_environment_default_and_cli_override(self):
        with patch.dict(os.environ, {'INTERNVLA_TRAJECTORY_VIS_INTERVAL': '5'}):
            with patch.object(sys, 'argv', ['server', '--instruction', 'test']):
                self.assertEqual(self.server.parse_args().trajectory_vis_interval, 5)
            with patch.object(sys, 'argv', ['server', '--instruction', 'test', '--trajectory-vis-interval', '2']):
                self.assertEqual(self.server.parse_args().trajectory_vis_interval, 2)

    def test_nonpositive_interval_rejected(self):
        for value in ('0', '-1'):
            with self.subTest(value=value), patch.object(sys, 'argv', [
                'server', '--instruction', 'test', '--trajectory-vis-interval', value,
            ]), patch('sys.stderr', io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.server.parse_args()
                self.assertEqual(error.exception.code, 2)

    def test_agent_reset_does_not_create_text_output(self):
        from internnav.agent import internvla_n1_agent_realworld as module
        original_cwd = Path.cwd()
        elsewhere = Path(self.temp.name) / 'elsewhere'
        elsewhere.mkdir()
        try:
            os.chdir(elsewhere)
            with patch('builtins.open', side_effect=AssertionError('Unexpected text file write')):
                agent = object.__new__(module.InternVLAN1AsyncAgent)
                agent.reset()
            self.assertEqual(agent.llm_output, '')
            self.assertFalse(hasattr(agent, 'save_dir'))
            self.assertEqual(list(elsewhere.iterdir()), [])
        finally:
            os.chdir(original_cwd)

    def test_last_meter_visualizations_default_to_output2(self):
        from the_last_nav.docking_config import build_parser
        output = Path(build_parser().parse_args([]).visualization_output_dir)
        self.assertTrue(output.is_absolute())
        self.assertEqual(output.parts[-2:], ('output2', 'approach_visualizations'))


if __name__ == '__main__':
    unittest.main()
