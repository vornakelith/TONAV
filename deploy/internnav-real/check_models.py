"""Sequential GPU model checks on a real image, without ROS/hardware control."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/workspace/InternNav')
SCENE = ROOT / 'assets/realworld_sample_data1'
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part', choices=('dino', 'sam2', 'internvla'))
    parser.add_argument('--image', type=Path, default=SCENE / 'scene5.jpg')
    parser.add_argument('--instruction')
    parser.add_argument('--target')
    args = parser.parse_args()
    examples = json.loads((SCENE / 'instructions.json').read_text(encoding='utf-8'))
    example = examples.get(args.image.name, {})
    if args.instruction is None:
        args.instruction = example.get('instruction')
    if args.target is None:
        args.target = example.get('target')
    if not args.instruction or not args.target:
        parser.error('Custom images require explicit --instruction and --target')

    if args.part is None:
        environment = os.environ.copy()
        environment.pop('PYTHONPATH', None)
        for part in ('dino', 'sam2', 'internvla'):
            interpreter = '/opt/conda/envs/' + ('sam2' if part == 'sam2' else 'internvla') + '/bin/python'
            subprocess.run([
                interpreter, __file__, '--part', part, '--image', str(args.image),
                '--instruction', args.instruction, '--target', args.target,
            ], env=environment, check=True)
        print('All model checks passed; no robot commands were sent.')
        return
    import numpy as np
    import torch
    from PIL import Image
    assert torch.cuda.is_available()
    rgb = np.asarray(Image.open(args.image).convert('RGB'))
    torch.cuda.reset_peak_memory_stats()
    if args.part == 'dino':
        from the_last_nav.dino_detection import GroundingDinoDetector
        detector = GroundingDinoDetector('IDEA-Research/grounding-dino-tiny', 'cuda:0', args.target)
        result = detector.detect(Image.fromarray(rgb))
        print('DINO result:', result)
    elif args.part == 'sam2':
        from the_last_nav.tracking import _SAM2Model
        tracker = _SAM2Model(str(ROOT / 'third_party/sam2/checkpoints/sam2.1_hiera_small.pt'),
                            'configs/sam2.1/sam2.1_hiera_s.yaml', 'cuda:0', 0.15, 0.20, 0.10)
        h, w = rgb.shape[:2]
        result = tracker.initialize(rgb[:, :, ::-1].copy(), [w * .25, h * .25, w * .5, h * .5])
        tracker.update(rgb[:, :, ::-1].copy())
        print('SAM2 checkpoint and video propagation passed; mask present:', result is not None)
    else:
        from internnav.agent.internvla_n1_agent_realworld import InternVLAN1AsyncAgent
        args.device = 'cuda:0'
        args.model_path = str(ROOT / 'checkpoints/InternVLA-N1-DualVLN')
        args.resize_w = args.resize_h = 384
        args.num_history = 8
        args.plan_step_gap = 4
        agent = InternVLAN1AsyncAgent(args)
        for name, parameter in agent.model.named_parameters():
            if not torch.isfinite(parameter).all().item():
                raise RuntimeError(f'Non-finite checkpoint parameter: {name}')
        torch.cuda.reset_peak_memory_stats()
        agent.reset()
        with torch.inference_mode():
            result = agent.step(rgb, np.zeros(rgb.shape[:2], dtype=np.float32), np.eye(4),
                                args.instruction, intrinsic=np.eye(4))
        print('InternVLA action:', result.output_action)
        print('InternVLA trajectory:', result.output_trajectory)
        if not result.output_action and result.output_trajectory is None:
            raise RuntimeError('InternVLA returned neither a valid action nor a trajectory')
    torch.cuda.synchronize()
    print(json.dumps({'part': args.part, 'peak_allocated_GiB': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                      'peak_reserved_GiB': round(torch.cuda.max_memory_reserved() / 1024**3, 3)}), flush=True)


if __name__ == '__main__':
    main()
