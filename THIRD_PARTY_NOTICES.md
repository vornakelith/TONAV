# Third-party notices

TONAV 基于 [InternNav](https://github.com/InternRobotics/InternNav)（MIT，见根 `LICENSE`）。第三方源码保留原版权和许可证，精确版本见 `third_party/sources.json`。

| 路径/组件 | 上游与许可证 |
|---|---|
| `internnav/model/basemodel/LongCLIP/` | Long-CLIP，Apache-2.0，见目录内 `LICENSE` |
| LongCLIP 中 OpenAI CLIP 衍生代码 | MIT，见 `licenses/OpenAI-CLIP-MIT.txt` |
| `third_party/diffusion-policy/` | Diffusion Policy，MIT，见目录内 `LICENSE` |
| `internnav/model/encoder/diffusion_policy/` | 同一 Diffusion Policy 源码，MIT，见目录内 `LICENSE` |
| `third_party/sam2/` | SAM2，Apache-2.0；`LICENSE_cctorch` 为 BSD-3-Clause |
| `internnav/model/encoder/depth_anything/` | Depth Anything V2 / DINOv2，Apache-2.0，保留源码头 |
| `internnav/model/basemodel/internvla_n1/nextdit*` | Alpha-VLLM / Hugging Face，Apache-2.0，保留源码头 |
| `internnav/agent/utils/tensor_dict.py` | Facebook，MIT，见 `licenses/Facebook-MIT.txt` |
| `internnav/model/utils/save.py` | Microsoft，MIT，见 `licenses/Microsoft-MIT.txt` |
| `internnav/trainer/base.py` | NVIDIA，Apache-2.0，保留源码头 |
| `internnav/trainer/internvla_n1_trainer.py` | FastChat / Stanford Alpaca 衍生代码，Apache-2.0 |

通用 Apache-2.0 文本位于 `licenses/Apache-2.0.txt`。SAM2 的少量文档链接指向固定上游提交，以便查看未随附的 demo、notebook 和训练资源。

模型权重、数据集和场景图片不因本源码仓库的 MIT 许可证而改变其原有许可。
