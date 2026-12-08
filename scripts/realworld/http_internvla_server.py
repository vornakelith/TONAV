import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'third_party/diffusion-policy'))

from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent
from the_last_nav.output_paths import create_run_directory


app = Flask(__name__)
agent = None
args = None
frame_idx = 0
output_dir = None
trajectory_updates_since_save = 0
trajectory_visualization_saved = False


def reset_visualization_cadence():
    global trajectory_updates_since_save, trajectory_visualization_saved
    trajectory_updates_since_save = 0
    trajectory_visualization_saved = False


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return value


def load_agent(model_args):
    """Load and warm up the model in the same way as test_model.py."""
    print(f"Loading model: {model_args.model_path} on {model_args.device}")
    model_agent = InternVLAN1AsyncAgent(model_args)
    model_agent.reset()
    model_agent.step(
        np.zeros((480, 640, 3), dtype=np.uint8),
        np.zeros((480, 640), dtype=np.float32),
        np.eye(4),
        "hello",
        intrinsic=model_args.camera_intrinsic,
    )
    model_agent.reset()
    print("Model loaded successfully")
    return model_agent


def annotate_image(index, image, label, trajectory, pixel_goal, save_dir):
    """Draw inference text, local trajectory and pixel goal, then save the RGB image."""
    canvas = Image.fromarray(image).convert('RGB')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    text = f"Frame: {index}  Output: {label}"
    box = draw.textbbox((0, 0), text, font=font)
    draw.rectangle((8, 8, box[2] + 20, box[3] + 20), fill='black')
    draw.text((14, 14), text, fill='white', font=font)

    if trajectory:
        traj = np.asarray(trajectory, dtype=np.float32)
        size = min(200, canvas.width, canvas.height)
        left, top = canvas.width - size, 0
        origin = np.array([left + size / 2, top + size - 15], dtype=np.float32)
        scale = (size * 0.42) / max(float(np.max(np.abs(traj[:, :2]))), 1e-6)
        points = [(origin[0] - y * scale, origin[1] - x * scale) for x, y in traj[:, :2]]

        draw.rectangle((left, top, canvas.width - 1, size - 1), fill='#b0b0b0', outline='white')
        draw.line(points, fill='blue', width=3)
        for point, color in ((points[0], 'green'), (points[-1], 'red')):
            x, y = point
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        end_x, end_y = points[-1]
        draw.text((end_x + 6, end_y - 10), 'END', fill='red', font=font)
        ox, oy = origin
        draw.line((ox - 5, oy, ox + 5, oy), fill='white', width=2)
        draw.line((ox, oy - 5, ox, oy + 5), fill='white', width=2)

    if pixel_goal is not None:
        y, x = map(int, pixel_goal)
        x = int(np.clip(x, 0, canvas.width - 1))
        y = int(np.clip(y, 0, canvas.height - 1))
        radius = 10
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline='yellow', width=4)
        draw.line((x - 14, y, x + 14, y), fill='yellow', width=3)
        draw.line((x, y - 14, x, y + 14), fill='yellow', width=3)
        draw.text((x + 14, y - 14), 'GOAL', fill='yellow', font=font)

    save_path = save_dir / f"rgb_{index:04d}_annotated.png"
    canvas.save(save_path)
    return save_path


def read_request():
    image = np.asarray(Image.open(request.files['image'].stream).convert('RGB'))
    depth = np.asarray(Image.open(request.files['depth'].stream).convert('I'), dtype=np.float32) / 10000.0
    data = json.loads(request.form['json'])
    return image, depth, data


def save_planning_visualization(image, label, trajectory, pixel_goal, output_action=None, force=False):
    """Sample S1 replans while always recording new goals and discrete actions."""
    global trajectory_updates_since_save, trajectory_visualization_saved
    has_trajectory = bool(trajectory)
    updates = trajectory_updates_since_save + 1 if has_trajectory else 0
    should_save = force or pixel_goal is not None or output_action is not None
    if has_trajectory:
        should_save = should_save or not trajectory_visualization_saved or (
            updates >= args.trajectory_vis_interval
        )
    if not should_save:
        trajectory_updates_since_save = updates
        return None

    path = annotate_image(frame_idx, image, label, trajectory, pixel_goal, output_dir)
    trajectory_updates_since_save = 0
    trajectory_visualization_saved = has_trajectory
    return path


@app.route('/eval_dual', methods=['POST'])
def eval_dual():
    global frame_idx, output_dir
    start = time.time()
    image, depth, data = read_request()

    if data.get('reset', False) or output_dir is None:
        frame_idx = 0
        output_dir = create_run_directory(PROJECT_ROOT / 'output2' / 'runs')
        reset_visualization_cadence()
        agent.reset()

    instruction = data.get('instruction', args.instruction)
    look_down = bool(data.get('look_down', False))
    with torch.no_grad():
        result = agent.step(
            image,
            depth,
            np.eye(4),
            instruction,
            intrinsic=args.camera_intrinsic,
            look_down=look_down,
        )
        if result.output_action == [5] and not look_down:
            result = agent.step(
                image, depth, np.eye(4), instruction, intrinsic=args.camera_intrinsic, look_down=True
            )

    response = {}
    trajectory = None
    if result.output_action is not None:
        response['discrete_action'] = result.output_action
        if result.output_action == [0]:
            response['instruction'] = instruction
        label = f"action {result.output_action}"
    else:
        trajectory = result.output_trajectory.tolist()
        response['trajectory'] = trajectory
        label = 'trajectory (new S2 goal)' if result.output_pixel is not None else 'trajectory (S1 replan)'
        if result.output_pixel is not None:
            response['pixel_goal'] = result.output_pixel

    vis_path = save_planning_visualization(
        image, label, trajectory, result.output_pixel, result.output_action
    )
    print(f"frame {frame_idx}: {time.time() - start:.3f}s, output={response}, vis={vis_path}")
    frame_idx += 1
    return jsonify(response)


@app.route('/eval_manual_pixel', methods=['POST'])
def eval_manual_pixel():
    """Replace S2's coordinate with a manual (x, y), then run latent + S1."""
    global frame_idx, output_dir
    image, depth, data = read_request()
    pixel = data.get('pixel')
    if not isinstance(pixel, list) or len(pixel) != 2:
        return jsonify({'error': 'json.pixel must be [x, y]'}), 400
    if output_dir is None:
        output_dir = create_run_directory(PROJECT_ROOT / 'output2' / 'runs')
        reset_visualization_cadence()
    instruction = data.get('instruction', args.instruction)
    with torch.no_grad():
        result = agent.step_manual_pixel(image, depth, instruction, pixel)
    trajectory = result.output_trajectory.tolist()
    vis_path = save_planning_visualization(
        image, 'manual pixel -> S1 trajectory', trajectory, result.output_pixel, force=True
    )
    response = {
        'pixel_goal': result.output_pixel,
        'trajectory': trajectory,
        'visualization': str(vis_path),
    }
    print(f'frame {frame_idx}: manual pixel={pixel}, vis={vis_path}')
    frame_idx += 1
    return jsonify(response)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--device',
        default='auto',
        help='Model device. Use "auto" to distribute the model across visible GPUs.',
    )
    parser.add_argument('--model_path', default=str(PROJECT_ROOT / 'checkpoints/InternVLA-N1-DualVLN'))
    parser.add_argument('--resize_w', type=int, default=384)
    parser.add_argument('--resize_h', type=int, default=384)
    parser.add_argument('--num_history', type=int, default=8)
    parser.add_argument('--plan_step_gap', type=int, default=4)
    parser.add_argument(
        '--trajectory-vis-interval',
        type=positive_int,
        default=os.environ.get('INTERNVLA_TRAJECTORY_VIS_INTERVAL', '3'),
        help='Save every N S1 trajectory updates; new S2 goals and discrete actions are always saved.',
    )
    parser.add_argument('--camera_fx', type=float, default=608.72)
    parser.add_argument('--camera_fy', type=float, default=608.72)
    parser.add_argument('--camera_cx', type=float, default=329.76)
    parser.add_argument('--camera_cy', type=float, default=252.42)
    parser.add_argument(
        '--instruction',
        default=None,
        help='Direct instruction; overrides --instruction-file.',
    )
    parser.add_argument(
        '--instruction-file',
        default=str(PROJECT_ROOT / 'internnav_instructions.txt'),
        help='Text file generated by qwen_api_generate.py.',
    )
    parser.add_argument('--port', type=int, default=5801)
    parsed = parser.parse_args()
    if parsed.instruction is None:
        instruction_path = Path(parsed.instruction_file).expanduser().resolve()
        if not instruction_path.is_file():
            parser.error(f'instruction file not found: {instruction_path}')
        parsed.instruction = ' '.join(
            instruction_path.read_text(encoding='utf-8').split()
        )
        if parsed.instruction in {'', 'TARGET_NOT_VISIBLE', 'ROUTE_UNCLEAR'}:
            parser.error(
                f'instruction file has no executable route: {parsed.instruction or "empty"}'
            )
        print(f'Loaded instruction from {instruction_path}: {parsed.instruction}')
    parsed.camera_intrinsic = np.array(
        [
            [parsed.camera_fx, 0.0, parsed.camera_cx, 0.0],
            [0.0, parsed.camera_fy, parsed.camera_cy, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    return parsed


if __name__ == '__main__':
    args = parse_args()
    agent = load_agent(args)
    app.run(host='0.0.0.0', port=args.port)
