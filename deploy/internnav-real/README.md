# TONAV 实机容器

仅包含 InternVLA、Grounding DINO、SAM2、ROS2 Humble、Unitree 消息和相机依赖。
没有 StreamVLN、Habitat、Isaac Sim、Gazebo 或 MuJoCo。

## 安装

以下命令从 InternNav 根目录执行。宿主机需要管理员认证，密码只在本机终端输入。

```bash
sudo bash deploy/internnav-real/install-host.sh
sudo bash deploy/internnav-real/build.sh
sudo bash deploy/internnav-real/run.sh check
sudo bash deploy/internnav-real/run.sh check-models
```

`install-host.sh` 安装 Docker CE、Buildx、Compose 和 NVIDIA Container Toolkit，
配置并重启 Docker。它不更换 NVIDIA 驱动，不修改机器人网卡，不添加 docker 用户组。
已有 Docker daemon 配置在更新前备份。

`build.sh` 只从相邻的 `unitree_ros2/cyclonedds_ws/src/unitree` 复制消息源码，在
容器内用系统 Python 3.10 编译；不复用宿主机 Foxy 的编译结果。参考上游为
`https://github.com/unitreerobotics/unitree_ros2`，本次记录的消息源码基线 commit 为
`668d1ec5a05d1c38d3306bdca7d59f2ba3581a88`；`unitree_go` 和 `unitree_api` 的内容
保持该版本，宿主机其他 Unitree 定制文件不随本仓库发布。源码目录可以用
`UNITREE_SOURCE` 覆盖。镜像构建依赖网络；模型推理默认离线。构建通过 host 网络和 Docker 预定义代理参数使用调用者的代理，不把代理写入模型镜像。宿主机安装时可用 `INTERNNAV_PROXY_CONFIG` 指向权限为 0600 的代理 JSON；安装器同时为 Docker 配置下载代理。

`check` 只检查依赖、GPU 和可枚举的 RealSense 设备，不发布 ROS 控制指令。
`check-models` 使用现有真实照片，分别启动 DINO、SAM2 视频预测和 InternVLA，
前一个进程完全退出后再启动下一个，记录各自显存峰值。SAM2 使用照片中心区域
作为测试提示；InternVLA 的深度占位仅适用于当前 nextdit_async RGB 模型分支，
不代表最后一米可以使用虚假深度。这些检查不证明目标识别准确率或真机任务成功率。

模型运行依赖以下目录。**这些权重和缓存不随 Git 源码发布，需要在本地另行下载：**

- `checkpoints/InternVLA-N1-DualVLN/`：保留原始下载，不覆盖。
- `checkpoints/InternVLA-N1-DualVLN-verified/`：原始前三个分片出现非有限参数且与官方哈希不符，重新取得官方文件并全部校验后，`run.sh` 自动将本目录挂载到容器内的标准模型路径。可用 `INTERNVLA_CHECKPOINT_DIR` 显式覆盖来源。
- `checkpoints/huggingface/`：DINO 缓存，修复脚本验证已有 blob 哈希后创建缺失软链接。
- `third_party/sam2/checkpoints/sam2.1_hiera_small.pt`
- `assets/realworld_sample_data1/scene5.jpg`：默认模型验证输入；`instructions.json` 保存五组图片、指令和检测目标。

准备 SAM2 和 DINO 模型文件（不会由 Git 仓库自带）：

```bash
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt \
  -o third_party/sam2/checkpoints/sam2.1_hiera_small.pt
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='IDEA-Research/grounding-dino-tiny',
    revision='a2bb814dd30d776dcf7e30523b00659f4f141c71',
    cache_dir='checkpoints/huggingface/hub',
)
PY
```

`repair_dino_cache.py` 只校验并修复已有缓存的软链接，不负责首次下载；`build.sh`
在没有 DINO 缓存时会跳过该修复步骤。执行 `check-models` 前必须完成上述模型准备。

容器代码和权重只读，`output2/` 单独挂载可写。轨迹图片、ROS 日志和评估结果都存入其子目录。两套模型环境完整包
版本清单保存在镜像 `/opt/deploy/internvla-installed.txt` 和 `sam2-installed.txt`。

## 真机接入

模型服务可以单独启动，不发布运动命令：

```bash
sudo bash deploy/internnav-real/run.sh server
```

检查接近算法但不允许运动（需要真实 RGB-D、Unitree 里程计、显示窗口）：

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash deploy/internnav-real/run.sh approach --target-hint 'brown cabinet'
```

`run.sh` 映射现有 `/dev/video*` 和 USB，总线规则支持 USB 热插拔；补充 video、
plugdev 组权限。若宿主机 udev 没有授予相机权限，先按 RealSense SDK 配置宿主机
设备规则。宿主机当前未检测到 `/dev/video*`，接入相机后需重新检查。
显示使用当前 DISPLAY 和 XAUTHORITY，不执行 `xhost +`。

使用 host 网络，`UNITREE_INTERFACE` 默认 `eno1`，需确保该网卡连接机器人且有
正确 IPv4 地址。容器不自动更改主机网络。相机内参、距离阈值应按实际任务校准。

完整流程会驱动机器人，只有人工准备好设备和场地后才运行：

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash deploy/internnav-real/run.sh full --execute
```

仅运行 InternNav 实机导航，模型输出 STOP 后结束并释放模型资源，不启动最后一米：

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash deploy/internnav-real/run.sh nav --execute
```

`nav --dry-run` 可只计算导航、不发布运动命令，同样不启动最后一米。

全流程不下发运动命令、只输出推理和规划结果：

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash deploy/internnav-real/run.sh full --dry-run
```

此模式仍需真实相机和里程计；导航阶段禁止发送运动命令，模型输出 STOP 后进入
同样禁止运动的最后一米阶段。相机原地不动时不一定自然触发 STOP，不会强制伪造
任务完成。输出仍保存在 `output2/`。新入口通过源码挂载生效，无需重建镜像。

单独最后一米实机靠近（识别稳定后按 SPACE 授权运动）：

```bash
sudo --preserve-env=DISPLAY,XAUTHORITY bash deploy/internnav-real/run.sh approach --target-hint 'brown cabinet' --execute
```

完整流程沿用 `run_all.sh`：导航客户端收到 STOP 后退出，停止 InternVLA 服务，
释放相机、RAM 和显存，然后启动 DINO/SAM2 接近任务。该链当前含自动授权参数，
不作为安装阶段的自动验证。完整流程使用 `internnav_instructions.txt` 中的指令。

导航轨迹图片保存在 `output2/runs/<运行时间>/rgb_XXXX_annotated.png`。新 System 2
目标和离散动作立即保存，同一目标下的 System 1 局部重规划默认每 3 次保存一张。
每张图片使用本次输入画面和本次轨迹；旧目标帧的像素坐标不会重画到后续画面上。
可用环境变量调整间隔，`1` 表示每次局部轨迹更新都保存，例如：

```bash
sudo env INTERNVLA_TRAJECTORY_VIS_INTERVAL=1 bash deploy/internnav-real/run.sh server
```

该环境变量也适用于 `full --execute`。单独启动服务端时，可直接传入
`server --trajectory-vis-interval 3`；保存间隔不影响模型推理和客户端 MPC 更新。
服务端源码通过目录挂载生效，修改后重新启动服务端即可，无需重新构建镜像。

`compose.yaml` 提供不含相机映射的基础依赖/GPU检查入口；真机设备接入使用
`run.sh`，避免设备未插入时 Compose 因固定 `/dev/videoN` 映射失败。

## 当前验证边界

脚本语法、按需编码器导入、DINO blob 哈希和 snapshot 软链接可以在宿主机检查。
镜像构建、GPU 模型加载与真机接入必须在 Docker 安装完成后分别验证。

## 权重与版本核验

实机环境固定使用 **Diffusers 0.31.0**，PyTorch 为 2.6.0/cu124；不要与训练/仿真 extras 的版本混用。

补齐官方权重（不会覆盖原文件，支持分段并行续传和完整 SHA256 校验）：

```bash
python -u deploy/internnav-real/download_verified_weights.py
```

InternVLA 下载脚本在源码中固定 revision 为 `a698a9e898b4001621a319e1bc89f02ec715cc86`，并在下载目录生成带文件大小和哈希的 `download-manifest.json`。默认仅在全部文件验证后写入 `.verified.json`，启动器才自动使用新权重；未完成的下载可以续传。

离线验证真实图片 HTTP 接口、S1 轨迹和八帧历史输入（无 ROS 运动调用）：

```bash
sudo bash deploy/internnav-real/run.sh /opt/conda/envs/internvla/bin/python /workspace/InternNav/deploy/internnav-real/check_model_http.py
```

今后的测试结果保存在本地 `output2/internnav-validation/`；该目录及其他运行输出不包含在发布源码中。

## 原开发环境的历史验证记录（2026-11-21）

- Docker/NVIDIA GPU 访问、ROS/Unitree 消息导入：通过；RealSense 枚举为 0 台。
- DINO 真实照片检测、SAM2 视频传播、跨 Conda worker 异步交接：通过。
- CasADi/IPOPT MPC 求解、PID 计算与 STOP 目标提取：通过，无运动发布。
- 官方分片全量哈希校验、所有模型参数有限值检查：通过。
- HTTP 真实图片输出有效离散动作，S1 手动像素接口生成 33 点有限轨迹：通过。
- 八帧真实历史图片加当前帧的模型推理：通过，无 OOM；本次 PyTorch 预留峰值约 18.4 GiB。
- 未执行相机实流、实际里程计或底盘运动闭环；这些需要真实设备接入后单独验收。

以上仅是原开发环境的历史记录，本次发布未重新执行这些测试。历史 JSON、图片和显存报告不随源码提供；需要在本地重新生成，不能将这些记录解释为真实场景导航成功率。

## 当前评估输出目录

从本次修改起，新评估文件统一写入项目根目录的 `output2/`：

- `runs/`：导航轨迹与动作图片，每次运行目录使用 `月日小时_序号`，如 `112122_0/`。
- `approach_visualizations/`：DINO、SAM2、Kalman 和 READY 结果，运行目录同样使用 `月日小时_序号`；tracking 和 aam_stages 默认间隔 10 帧/次更新且至少 2 秒保存一次，首次结果立即保存。
- `internnav-validation/`：新测试报告。
- `ros_logs/`：Docker 中的 ROS 日志。
- `logs/`、`sample_episodes/`、`results/`：通用评估日志、视频、episode 和指标记录。

发布仓库不包含旧 `output/`、`test_data/` 或历史 `logs/`；这些目录在本地运行时按需生成。
模型文本自动保存已关闭，不再创建 `test_data/` 或写入 `llm_output_*.txt`；
终端仍显示模型输出，轨迹图片和最后一米可视化继续保存。
独立离线图片测试的可视化保存到 `output2/runs/offline_model/`。
`run.sh` 会创建可写目录；直接使用 Compose 前先执行 `mkdir -p output2`。
修改挂载后需退出旧容器，重新运行启动命令。
