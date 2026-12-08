# 最后一米视觉导航

本目录只保留一条正式执行链：

```text
InternNav STOP
    │
    ▼
client 写入 STOP handoff 并退出
    │
    ▼
run_all.sh 关闭并等待 InternVLA server 完全退出
    │
    ▼
connect_sys.py 提取目标 ──► execute.py
                                │
             ┌──────────────────┼──────────────────┐
             ▼                  ▼                  ▼
     dino_detection.py      tracking.py      target_kalman.py
       初始目标检测          SAM2 时序传播       目标状态预测
             └──────────────────┼──────────────────┘
                                ▼
                           docking.py
                      状态机、门控和控制规划
                                ▼
                      low_level_control.py
                 RealSense、Unitree 里程计和速度发布
```

## 模块职责

| 文件 | 唯一职责 |
|---|---|
| `connect_sys.py` | 监听 `/internnav/status`，解析 STOP 指令目标，启动/停止 `execute.py` |
| `execute.py` | 唯一正式入口，只组装各模块，不实现算法 |
| `dino_detection.py` | Grounding DINO 检测与跨 Conda worker 通信 |
| `tracking.py` | `SAM2VideoPredictor` 非阻塞时序传播和 mask 记忆 |
| `target_kalman.py` | 结合 Unitree 里程计的三维 Kalman 预测 |
| `visualization.py` | DINO、SAM2 和 Kalman 结果绘制及限频保存 |
| `docking.py` | 检测接入、跟踪门控、靠近状态机和安全逻辑 |
| `low_level_control.py` | RealSense、里程计订阅和 Unitree 速度发布 |
| `docking_config.py` | 参数定义、默认值和校验 |
| `run_all.sh` | 串行运行 InternVLA 与最后一米任务，并在 STOP 时释放前一阶段资源 |

## 正式画面

自动任务启动后的可视化顺序如下：

1. DINO 返回后，立即冻结并显示蓝色初始检测框、类别和置信度。
2. SAM2 加载期间保留这张 DINO 结果，便于确认检测对象。
3. 进入跟踪后，绿色框表示 SAM2 延迟测量。
4. 黄色框和箭头表示 Kalman + Unitree 里程计预测的当前目标位置。
5. 顶部显示 SAM2 推理时间、Kalman 补偿像素和底盘状态。

相机启动后默认持续取流预热 `2 s`，再把最新帧送入 DINO，以避免自动曝光尚未
稳定时检测暗帧。可用 `--camera-warmup-time` 调整，设为 `0` 可关闭。

若目标是最上层抽屉，应使用明确的 `top drawer of the brown cabinet`。该目标短语
会触发位置感知选择：DINO 分别检测任务指定颜色的柜体与抽屉候选，再在该柜体
内部选择纵向位置最靠上的抽屉用于初始化 SAM2。若没有可信的抽屉候选，系统会
报告未检测到并重试，不会退化为跟踪整个柜体，也不使用固定比例裁剪。

## 可视化保存

每次运行最后一米模块都会在
`output2/approach_visualizations/<月日小时>_<序号>/` 下创建四类目录，
例如 `112122_0/`。每个输出根目录的序号从 0 开始递增，已有记录不会被覆盖：

- `dino/`：DINO 每次选中目标后立即保存带类别、置信度和检测框的图像。
- `aam_stages/cycle_XXXXXX/`：一次异步 SAM2 更新对应一组严格同步的论文图，包含
  历史采集帧上的 SAM2 mask、当前帧上的控制频率 Kalman 预测，以及同一当前帧上的
  延迟补偿校正前/后框；同时生成 `aam_three_stage_triptych.png` 三联图。
- `tracking/`：保存当前帧上的 Kalman 预测，不再把历史 SAM2 mask 错画在当前帧上。
- `ready/`：到达目标距离并完成对齐后，保存一次带深度和对齐误差的 READY 终点图。

`tracking` 首帧立即保存，之后至少间隔 10 个有效跟踪帧、2 秒才保存下一张；
`aam_stages` 首次更新立即保存，之后至少间隔 10 次有效 SAM2 更新、2 秒才保存下一组。
DINO 检测图和 READY 终点图不受这两个间隔限制。一次三阶段更新中的
第一张来自真实采集时刻 $t_k$，后两张来自观测返回时刻 $t$ 的同一当前帧。

可通过以下参数修改行为：

```text
--visualization-output-dir PATH
--visualization-save-interval 2.0
--visualization-frame-interval 10
--no-save-visualizations
```

## 环境

```bash
source /opt/ros/foxy/setup.bash
export UNITREE_SETUP=/path/to/unitree_ros2/setup.sh
source "$UNITREE_SETUP"
cd /path/to/TONAV_release
```

SAM2 在独立的 `sam2` Conda worker 中运行，ROS 主程序继续使用
`/usr/bin/python3`：

```bash
conda run -n sam2 python -c \
  "import torch, sam2; print(torch.__version__, torch.version.cuda, sam2.__file__)"
```

`run_all.sh` 默认只暴露物理 GPU 0。InternVLA 服务端使用 Hugging Face
`device_map="auto"` 自动分配模型；DINO 和 SAM2 也使用自动 CUDA 设备选择。可通过
`VISIBLE_GPU_IDS`、`INTERNVLA_DEVICE`、`DINO_DEVICE` 和
`SAM2_DEVICE` 环境变量覆盖默认值。

## 1. 集成测试：完整算法但底盘不运动

这是现在推荐的测试方式。它会实际运行 DINO、SAM2、Kalman、里程计和控制规划，
只是没有 `--execute`，因此不会发布非零速度：

```bash
CUDA_VISIBLE_DEVICES=1 /usr/bin/python3 the_last_nav/execute.py \
  --realsense \
  --target-hint "brown cabinet" \
  --dino-device cuda:0 \
  --sam2-device cuda:0
```

检查蓝色 DINO 框、绿色 SAM2 框、黄色 Kalman 框、深度和 `Plan` 方向。

## 2. 最后一米真机测试

加入 `--execute` 后允许运动，但仍需人工确认：

```bash
CUDA_VISIBLE_DEVICES=1 /usr/bin/python3 the_last_nav/execute.py \
  --realsense \
  --target-hint "brown cabinet" \
  --dino-device cuda:0 \
  --sam2-device cuda:0 \
  --execute
```

等待 `Tracking: 5/5` 后按一次 `SPACE`。这次授权会持续到任务完成；瞬时坏帧会
进入 `SAFETY PAUSE` 并停车，重新稳定 5 帧后自动继续，不需要重复按空格。

## 3. 测试 connect_sys 对接

以下命令只启动 STOP bridge。`--` 后的参数会原样传给 `execute.py`，
`--target-hint` 由 STOP 指令自动提取，不需要手写：

```bash
CUDA_VISIBLE_DEVICES=1 /usr/bin/python3 the_last_nav/connect_sys.py \
  --stop-topic /internnav/status \
  -- \
  --realsense \
  --dino-device cuda:0 \
  --sam2-device cuda:0
```

这是安全对接测试，因为没有 `--execute`。确认 STOP 能正确启动最后一米任务后，
真机版本在转发参数中增加：

```text
--execute
```

如果希望 STOP 后自动解锁，再增加 `--auto-arm`；首次真机测试不建议使用。

## 4. 最终完整任务

无参数运行会打印用法并退出，必须显式选择模式。仅做算法与可视化检查：

```bash
bash the_last_nav/run_all.sh --dry-run
```

确认设备、场地和人工急停条件后，才显式允许真机运动：

```bash
bash the_last_nav/run_all.sh --execute
```

它会启动：

1. InternVLA server；
2. InternNav 真机 client；
3. STOP 后先关闭 client，并等待 server 完全退出以释放 RAM/显存；
4. `connect_sys.py` 从 handoff 提取目标，再启动 `execute.py`。

`--execute` 会向最后一米阶段同时传入 `--execute --auto-arm`，即自动授权运动，
不应作为首次接入或安装阶段的默认验证命令。

## 四种命令的区别

| 命令 | DINO/SAM2/Kalman | Unitree 里程计 | 发布非零速度 | 目标来源 |
|---|---:|---:|---:|---|
| `execute.py` 不加 `--execute` | 是 | 是 | 否 | 手写 `--target-hint` |
| `execute.py --execute` | 是 | 是 | 按一次空格后是 | 手写 `--target-hint` |
| `connect_sys.py -- ...` | STOP 后启动 | 是 | 由转发参数决定 | STOP 指令自动提取 |
| `run_all.sh --dry-run` | 完整链 | 是 | 否 | InternNav 指令 |
| `run_all.sh --execute` | 完整链 | 是 | 自动授权 | InternNav 指令 |

## 按键

- `SPACE`：授权/取消底盘运动。
- `R`：停止并重新运行 DINO。
- `C`：清除可恢复故障。
- `Q` 或 `Esc`：停车并退出。

## 安全行为

- 没有 `--execute` 时绝不发布非零速度。
- DINO、深度和跟踪未稳定前禁止运动。
- 错误 mask、Kalman 拒绝或预测超时立即停车。
- 瞬时拒绝保留操作员授权，稳定后自动继续。
- 连续丢失达到阈值后释放 SAM2，并重新运行 DINO。
- 近障碍、无效深度、进入 `FAULT/READY` 或退出时清除运动授权。
- 默认停止距离 `0.52 m`，硬停止距离 `0.20 m`。
