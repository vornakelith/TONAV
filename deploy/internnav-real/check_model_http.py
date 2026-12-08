"""Real-image HTTP and S1 trajectory checks; never instantiate robot control."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path('/workspace/InternNav')
SCENE = ROOT / 'assets/realworld_sample_data1'
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, default=SCENE / 'scene5.jpg')
    parser.add_argument('--instruction')
    args = parser.parse_args()
    examples = json.loads((SCENE / 'instructions.json').read_text(encoding='utf-8'))
    instruction = args.instruction or examples.get(args.image.name, {}).get('instruction')
    if not instruction:
        parser.error('Custom images require explicit --instruction')

    spec = importlib.util.spec_from_file_location('internnav_http_check', ROOT / 'scripts/realworld/http_internvla_server.py')
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    sys.argv = [sys.argv[0], '--device', 'cuda:0', '--instruction', instruction]
    server.args = server.parse_args()
    server.agent = server.load_agent(server.args)
    for name, parameter in server.agent.model.named_parameters():
        if not torch.isfinite(parameter).all().item():
            raise RuntimeError(f'Non-finite checkpoint parameter: {name}')
    client = server.app.test_client()
    image = Image.open(args.image).convert('RGB')

    def request(route, payload):
        rgb = io.BytesIO()
        image.save(rgb, format='JPEG')
        rgb.seek(0)
        depth = io.BytesIO()
        Image.fromarray(np.zeros((image.height, image.width), dtype=np.uint16)).save(depth, format='PNG')
        depth.seek(0)
        response = client.post(route, data={'image': (rgb, 'rgb.jpg'), 'depth': (depth, 'depth.png'),
                                          'json': json.dumps(payload)})
        assert response.status_code == 200, response.get_data(as_text=True)
        result = response.get_json()
        valid = bool(result.get('discrete_action')) or bool(result.get('trajectory'))
        assert valid, f'No executable model output: {result}'
        if result.get('trajectory'):
            assert np.isfinite(np.asarray(result['trajectory'])).all()
        return result

    torch.cuda.reset_peak_memory_stats()
    normal = request('/eval_dual', {'reset': True, 'instruction': instruction})
    first_peak = torch.cuda.max_memory_reserved() / 1024**3
    print('HTTP real-image output:', json.dumps(normal), flush=True)
    manual = request('/eval_manual_pixel', {'instruction': instruction, 'pixel': [320, 240]})
    assert manual.get('trajectory')
    print('S1 finite trajectory points:', len(manual['trajectory']), flush=True)
    server.agent.reset()
    for _ in range(8):
        rgb = np.array(image)
        server.agent.step_no_infer(rgb, np.zeros(rgb.shape[:2], dtype=np.float32), np.eye(4))
    torch.cuda.reset_peak_memory_stats()
    history = request('/eval_dual', {'instruction': instruction})
    report = {'example_image': args.image.name, 'normal': normal,
              'manual_trajectory_points': len(manual['trajectory']),
              'history_output': history, 'first_reserved_GiB': round(first_peak, 3),
              'history_reserved_GiB': round(torch.cuda.max_memory_reserved() / 1024**3, 3),
              'history_allocated_GiB': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
              'robot_motion_sent': False}
    destination = ROOT / 'output2/internnav-validation/http-check.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2))
    print('HTTP and eight-history-frame model checks passed:', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
