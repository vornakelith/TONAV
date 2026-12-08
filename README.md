# TONAV

**Task-Oriented Navigation and Action-Velocity Chunk Learning for Articulated Object Quadrupedal Mobile Manipulation**

TONAV 是基于 InternNav / InternVLA-N1 的任务导向四足移动导航实现。系统从场景图像和任务文本生成导航指令，由 InternVLA-N1 完成粗导航；收到 STOP 后释放 InternVLA 资源，再使用 Grounding DINO、SAM2 和三维 Kalman 滤波完成目标跟踪与最后一米接近。

## 1. 执行流程

```text
场景图像 + 任务文本
  → Qwen/Doubao 指令生成（可选 PP-CoT）
  → InternVLA-N1 System 2 / System 1
  → Go2 粗导航与 STOP
  → 释放 InternVLA 模型资源
  → Grounding DINO 目标检测
  → SAM2 异步分割与跟踪
  → 里程计补偿的三维 Kalman
  → ALIGN / APPROACH / READY / FAULT
```

默认指令位于 `internnav_instructions.txt`。实机接口使用 Unitree `SportModeState` 和 `/api/sport/request`，控制参数与相机内参需要按设备校准。

## 2. 目录与职责

| 路径 | 内容 |
|---|---|
| `internnav/` | InternNav 核心模型、Agent、数据集、训练与评测 |
| `the_last_nav/` | STOP 交接、DINO、SAM2、Kalman 和最后一米控制 |
| `scripts/realworld/` | InternVLA HTTP 服务、Go2 客户端与 MPC/PID |
| `scripts/instruction_generation/` | Qwen/Doubao、PP-CoT 和无 PP-CoT 指令生成 |
| `scripts/train/`、`scripts/eval/` | 官方训练、评测和数据转换入口 |
| `deploy/internnav-real/` | 实机 Docker 镜像、权重下载和模型检查 |
| `deploy/instruction-generation/` | 指令生成启动器与依赖清单 |
| `assets/realworld_sample_data1/` | 5 张自有场景图片及对应指令 |
| `third_party/` | 固定版本的 LongCLIP、Diffusion Policy、SAM2 源码 |
| `tests/` | 项目单元测试 |

## 3. 环境与外部依赖

- 源码包支持 Python **3.10～3.12**；实机镜像使用 Python 3.10。
- 宿主建议 Ubuntu 22.04，需 Docker CE、Buildx、Compose、NVIDIA Container Toolkit 和支持 CUDA 的 NVIDIA GPU。
- 实机还需要 Unitree Go2、RealSense/USB RGB-D 相机、ROS2/Unitree 消息和正确标定的相机内参。
- Unitree 消息参考 `unitreerobotics/unitree_ros2`，基线 commit：`668d1ec5a05d1c38d3306bdca7d59f2ba3581a88`。
- InternVLA、Grounding DINO 和 SAM2 权重、数据集、Hugging Face 缓存均不随 Git 仓库发布。
- 训练/仿真还需自行准备 InternData-N1、Habitat 或 Isaac Sim；它们不属于实机最小镜像。

## 4. 安装与模型准备

```bash
cd /path/to/TONAV_release

# 安装并配置 Docker/NVIDIA 工具；会修改宿主 Docker 配置，需要管理员权限
sudo bash deploy/internnav-real/install-host.sh

# unitree_go 和 unitree_api 消息源码所在目录
export UNITREE_SOURCE=/path/to/unitree_ros2/cyclonedds_ws/src/unitree
sudo -E bash deploy/internnav-real/build.sh
```

下载固定 revision 的 InternVLA 权重：

```bash
python deploy/internnav-real/download_verified_weights.py
```

SAM2、DINO 的固定版本和下载命令见 [部署文档](deploy/internnav-real/README.md)。模型检查前，确认权重位于 `checkpoints/`，SAM2 权重位于 `third_party/sam2/checkpoints/`。

## 5. 常用命令

以下命令均从项目根目录执行。

### 无机器人检查

```bash
# 检查环境，不需要模型权重
sudo bash deploy/internnav-real/run.sh check

# 顺序检查 DINO、SAM2、InternVLA，不发布运动命令
sudo bash deploy/internnav-real/run.sh check-models
```

默认检查 `scene5.jpg` 及其微波炉指令，也可指定其他示例：

```bash
sudo bash deploy/internnav-real/run.sh \
  /opt/conda/envs/internvla/bin/python /opt/deploy/check_models.py \
  --image /workspace/InternNav/assets/realworld_sample_data1/scene4.jpg
```

### 最后一米与完整流程

```bash
# 单独最后一米：识别稳定后按 SPACE 授权；会驱动机器人
sudo --preserve-env=DISPLAY,XAUTHORITY bash deploy/internnav-real/run.sh \
  approach --target-hint 'brown cabinet' --execute

# 完整流程，只计算导航与接近规划，不发布运动命令
sudo --preserve-env=DISPLAY,XAUTHORITY bash deploy/internnav-real/run.sh full --dry-run

# 粗导航 → STOP → 释放 InternVLA → 最后一米接近；会驱动机器人
sudo --preserve-env=DISPLAY,XAUTHORITY bash deploy/internnav-real/run.sh full --execute

# 仅粗导航，STOP 后释放模型资源并结束；会驱动机器人
sudo --preserve-env=DISPLAY,XAUTHORITY bash deploy/internnav-real/run.sh nav --execute
```

`--execute` 必须显式提供。HTTP client 默认 dry-run；直接调用 `the_last_nav/run_all.sh` 或 `run_internnav.sh` 时，也必须显式选择 `--dry-run` 或 `--execute`。

### 指令生成

先在独立虚拟环境安装依赖，再设置 `DASHSCOPE_API_KEY` 或 `ARK_API_KEY`，不要提交真实密钥：

```bash
python3 -m venv .venv
.venv/bin/pip install -r deploy/instruction-generation/requirements.txt
export PYTHON_BIN="$PWD/.venv/bin/python"
```

```bash
# PP-CoT：先感知，再规划
bash deploy/instruction-generation/run.sh \
  --image assets/realworld_sample_data1/scene5.jpg \
  --instruction "Navigate to the microwave and stop in front of it." \
  --thinking --timeout 300

# 无 PP-CoT：单次直接生成
bash deploy/instruction-generation/run_no_pp_cot.sh \
  --image assets/realworld_sample_data1/scene5.jpg \
  --instruction "Navigate to the microwave and stop in front of it." \
  --thinking --timeout 300
```

可用 `PYTHON_BIN` 指定 Python 解释器。

### 自然语言任务示例

用户可以直接用日常语言向机器人布置任务，不需要输入程序代码。例如：

| 场景图片 | 给用户的生活化任务 |
|---|---|
| `sence1.jpg` | “请前往白色柜子，并在柜前安全停下。” |
| `scene2222.jpg` | “请找到台灯，来到台灯附近后停下。” |
| `scene3333.jpg` | “请找到马桶盖，并在马桶前停下。” |
| `scene4.jpg` | “请找到桌上的笔记本电脑，并在附近停下。” |
| `scene5.jpg` | “请前往白色柜子上的微波炉，到达后停下。” |

为便于阅读，表格使用中文表述；本次模型测试实际使用的英文指令逐字保存在 `assets/realworld_sample_data1/instructions.json`。复现实测时请使用 JSON 中对应图片的英文指令。

这些是独立静态场景，已移除 EXIF 元数据，不构成真实连续轨迹。零深度、手动中心像素或重复历史图片仅用于接口/显存检查，不代表目标识别或导航任务成功。

### 训练与评测

```bash
bash scripts/train/qwenvl_train/train_dual_system.sh
python scripts/eval/eval.py --config scripts/eval/configs/h1_internvla_n1_async_cfg.py
```

这些入口需要相应数据、权重和仿真环境；请同时参考 `docs/` 与上游 InternNav 文档。

## 6. 输出

运行结果不进入 Git，默认写入：

- `output2/runs/`：导航轨迹与目标标注图；
- `output2/approach_visualizations/`：DINO、SAM2、Kalman 和 READY 图像；
- `output2/internnav-validation/`：模型检查报告；
- `output2/logs/`、`output2/ros_logs/`：评测与 ROS 日志。

## 7. 许可证

TONAV 的 InternNav 衍生代码采用 [MIT LICENSE](LICENSE)。第三方源码版本见 `third_party/sources.json`，归属与许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型权重和数据集遵循各自上游许可。
