"""Dependency/GPU checks only: never create a control node or publish motion."""
import importlib.util
import json
import os
import subprocess
import sys

import cv2
import casadi
import numpy
import pyrealsense2 as rs
import rclpy
from unitree_api.msg import Request, RequestHeader
from unitree_go.msg import SportModeState

print(json.dumps({'python': sys.version, 'opencv': cv2.__version__,
                  'numpy': numpy.__version__, 'casadi': casadi.__version__,
                  'realsense_devices': len(rs.context().query_devices())}), flush=True)
assert 'GUI:                           NONE' not in cv2.getBuildInformation()
environment = os.environ.copy()
environment.pop('PYTHONPATH', None)
for name in ('internvla', 'sam2'):
    subprocess.run([f'/opt/conda/envs/{name}/bin/python', '-c',
        "import torch, torchvision; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); "
        "import importlib.util; "
        "assert all(importlib.util.find_spec(x) is None for x in ('habitat', 'habitat_sim', 'isaacsim', 'mujoco'))"],
        env=environment, check=True)
print('Environment check passed; no robot commands were sent.')
