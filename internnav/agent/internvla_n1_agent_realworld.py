import copy
import importlib.util
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).parent.parent.parent))

from collections import OrderedDict

from PIL import Image
from transformers import AutoProcessor

from internnav.model.basemodel.internvla_n1.internvla_n1 import InternVLAN1ForCausalLM
from internnav.model.utils.vln_utils import S2Output, split_and_clean, traj_to_actions

DEFAULT_IMAGE_TOKEN = "<image>"


def get_attn_implementation():
    if importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


class InternVLAN1AsyncAgent:
    def __init__(self, args):
        self.auto_device_map = str(args.device).lower() == "auto"
        self.device = torch.device("cuda:0" if self.auto_device_map else args.device)
        print(f"args.model_path{args.model_path}")
        device_map = "auto" if self.auto_device_map else {"": self.device}
        self.model = InternVLAN1ForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=get_attn_implementation(),
            device_map=device_map,
        )
        self.model.eval()
        if self.auto_device_map:
            self.device = self._infer_input_device()
            print(f"auto device_map: {getattr(self.model, 'hf_device_map', None)}")
            print(f"input device: {self.device}")
        else:
            self.model.to(self.device)
        self._report_s2_backbone(model_path=args.model_path)
        self._report_s1_rgb_encoder(model_path=args.model_path)

        self.processor = AutoProcessor.from_pretrained(args.model_path)
        self.processor.tokenizer.padding_side = 'left'

        self.resize_w = args.resize_w
        self.resize_h = args.resize_h
        self.num_history = args.num_history
        self.PLAN_STEP_GAP = args.plan_step_gap

        prompt = "You are an autonomous navigation assistant. Your task is to <instruction>. Where should you go next to stay on track? Please output the next waypoint's coordinates in the image. Please output STOP when you have successfully completed the task."
        answer = ""
        self.conversation = [{"from": "human", "value": prompt}, {"from": "gpt", "value": answer}]
        self.conjunctions = [
            'you can see ',
            'in front of you is ',
            'there is ',
            'you can spot ',
            'you are toward the ',
            'ahead of you is ',
            'in your sight is ',
        ]

        self.actions2idx = OrderedDict(
            {
                'STOP': [0],
                "↑": [1],
                "←": [2],
                "→": [3],
                "↓": [5],
            }
        )

        self.rgb_list = []
        self.depth_list = []
        self.pose_list = []
        self.episode_idx = 0
        self.conversation_history = []
        self.llm_output = ""
        self.past_key_values = None
        self.last_s2_idx = -100

        # output
        self.output_action = None
        self.output_latent = None
        self.output_pixel = None
        self.pixel_goal_rgb = None
        self.pixel_goal_depth = None

    def _report_s2_backbone(self, model_path):
        """Verify that the S2 Qwen visual/language checkpoint is materialized."""
        visual_params = list(self.model.visual.parameters())
        language_params = list(self.model.get_model().layers.parameters())
        if not visual_params or any(param.is_meta for param in visual_params):
            raise RuntimeError('S2 visual backbone is not materialized after checkpoint loading')
        if not language_params or any(param.is_meta for param in language_params):
            raise RuntimeError('S2 language backbone is not materialized after checkpoint loading')
        index_path = Path(model_path) / 'model.safetensors.index.json'
        visual_tensors = language_tensors = 0
        has_lm_head = False
        if index_path.is_file():
            with open(index_path, 'r', encoding='utf-8') as file:
                weight_map = json.load(file).get('weight_map', {})
            visual_tensors = sum(key.startswith('visual.') for key in weight_map)
            language_tensors = sum(key.startswith('model.layers.') for key in weight_map)
            has_lm_head = 'lm_head.weight' in weight_map
        print(
            '[S2 checkpoint] Qwen visual/language backbones are active; '
            f'visual={visual_tensors} tensors, language={language_tensors} tensors, '
            f'lm_head={has_lm_head}, source={model_path}',
            flush=True,
        )

    def _report_s1_rgb_encoder(self, model_path):
        """Report that the async S1 RGB encoder was restored from the joint checkpoint."""
        if 'nextdit' not in self.model.get_system1_type() or 'async' not in self.model.get_system1_type():
            return
        rgb_model = self.model.get_model().rgb_model
        params = list(rgb_model.parameters())
        if not params or any(param.is_meta for param in params):
            raise RuntimeError('S1 rgb_model is not materialized after checkpoint loading')
        index_path = Path(model_path) / 'model.safetensors.index.json'
        checkpoint_tensors = 0
        if index_path.is_file():
            with open(index_path, 'r', encoding='utf-8') as file:
                weight_map = json.load(file).get('weight_map', {})
            checkpoint_tensors = sum(key.startswith('model.rgb_model.') for key in weight_map)
        param_count = sum(param.numel() for param in params)
        print(
            '[S1 encoder] Depth-Anything-V2 ViT-S backbone is active; '
            f'{param_count:,} parameters, {checkpoint_tensors} tensors restored from {model_path}',
            flush=True,
        )

    def _infer_input_device(self):
        try:
            return next(self.model.get_input_embeddings().parameters()).device
        except StopIteration:
            return next(self.model.parameters()).device

    def reset(self):
        self.rgb_list = []
        self.depth_list = []
        self.pose_list = []
        self.episode_idx = 0
        self.conversation_history = []
        self.llm_output = ""
        self.past_key_values = None

        self.output_action = None
        self.output_latent = None
        self.output_pixel = None
        self.pixel_goal_rgb = None
        self.pixel_goal_depth = None

    def parse_actions(self, output):
        action_patterns = '|'.join(re.escape(action) for action in self.actions2idx)
        regex = re.compile(action_patterns)
        matches = regex.findall(output)
        actions = [self.actions2idx[match] for match in matches]
        actions = itertools.chain.from_iterable(actions)
        return list(actions)

    def step_no_infer(self, rgb, depth, pose):
        image = Image.fromarray(rgb).convert('RGB')
        image = image.resize((self.resize_w, self.resize_h))
        self.rgb_list.append(image)
        self.episode_idx += 1

    def trajectory_tovw(self, trajectory, kp=1.0):
        subgoal = trajectory[-1]
        linear_vel, angular_vel = kp * np.linalg.norm(subgoal[:2]), kp * subgoal[2]
        linear_vel = np.clip(linear_vel, 0, 0.5)
        angular_vel = np.clip(angular_vel, -0.5, 0.5)
        return linear_vel, angular_vel

    def step(self, rgb, depth, pose, instruction, intrinsic, look_down=False):
        dual_sys_output = S2Output()
        no_output_flag = self.output_action is None and self.output_latent is None
        if (self.episode_idx - self.last_s2_idx > self.PLAN_STEP_GAP) or look_down or no_output_flag:
            self.output_action, self.output_latent, self.output_pixel = self.step_s2(
                rgb, depth, pose, instruction, intrinsic, look_down
            )
            self.last_s2_idx = self.episode_idx
            dual_sys_output.output_pixel = self.output_pixel
            self.pixel_goal_rgb = copy.deepcopy(rgb)
            self.pixel_goal_depth = copy.deepcopy(depth)
        else:
            self.step_no_infer(rgb, depth, pose)

        if self.output_action is not None:
            dual_sys_output.output_action = copy.deepcopy(self.output_action)
            self.output_action = None
        elif self.output_latent is not None:
            processed_pixel_rgb = np.array(Image.fromarray(self.pixel_goal_rgb).resize((224, 224))) / 255
            processed_pixel_depth = np.array(Image.fromarray(self.pixel_goal_depth).resize((224, 224)))
            processed_rgb = np.array(Image.fromarray(rgb).resize((224, 224))) / 255
            processed_depth = np.array(Image.fromarray(depth).resize((224, 224)))
            rgbs = (
                torch.stack([torch.from_numpy(processed_pixel_rgb), torch.from_numpy(processed_rgb)])
                .unsqueeze(0)
                .to(self.device)
            )
            depths = (
                torch.stack([torch.from_numpy(processed_pixel_depth), torch.from_numpy(processed_depth)])
                .unsqueeze(0)
                .unsqueeze(-1)
                .to(self.device)
            )
            trajectories = self.step_s1(self.output_latent, rgbs, depths)

            dual_sys_output.output_trajectory = traj_to_actions(trajectories, use_discrate_action=False)

        return dual_sys_output

    def step_s2(self, rgb, depth, pose, instruction, intrinsic, look_down=False):
        image = Image.fromarray(rgb).convert('RGB')
        if not look_down:
            image = image.resize((self.resize_w, self.resize_h))
            self.rgb_list.append(image)
        if not look_down:
            self.conversation_history = []
            self.past_key_values = None

            sources = copy.deepcopy(self.conversation)
            sources[0]["value"] = sources[0]["value"].replace('<instruction>.', instruction)
            cur_images = self.rgb_list[-1:]
            if self.episode_idx == 0:
                history_id = []
            else:
                history_id = np.unique(np.linspace(0, self.episode_idx - 1, self.num_history, dtype=np.int32)).tolist()
                placeholder = (DEFAULT_IMAGE_TOKEN + '\n') * len(history_id)
                sources[0]["value"] += f' These are your historical observations: {placeholder}.'

            history_id = sorted(history_id)
            self.input_images = [self.rgb_list[i] for i in history_id] + cur_images
            input_img_id = 0
            self.episode_idx += 1
        else:
            self.input_images.append(image)
            input_img_id = -1
            assert self.llm_output != "", "Last llm_output should not be empty when look down"
            sources = [{"from": "human", "value": ""}, {"from": "gpt", "value": ""}]
            self.conversation_history.append(
                {'role': 'assistant', 'content': [{'type': 'text', 'text': self.llm_output}]}
            )

        prompt = self.conjunctions[0] + DEFAULT_IMAGE_TOKEN
        sources[0]["value"] += f" {prompt}."
        prompt_instruction = copy.deepcopy(sources[0]["value"])
        parts = split_and_clean(prompt_instruction)

        content = []
        for i in range(len(parts)):
            if parts[i] == "<image>":
                content.append({"type": "image", "image": self.input_images[input_img_id]})
                input_img_id += 1
            else:
                content.append({"type": "text", "text": parts[i]})

        self.conversation_history.append({'role': 'user', 'content': content})

        text = self.processor.apply_chat_template(self.conversation_history, tokenize=False, add_generation_prompt=True)

        inputs = self.processor(text=[text], images=self.input_images, return_tensors="pt").to(self.device)
        image_sizes = [f'{item.width}x{item.height}' for item in self.input_images]
        print(
            f'[S2 input] mode={"look_down" if look_down else "forward"} '
            f'images={len(self.input_images)} sizes={image_sizes} '
            f'pixel_values={tuple(inputs.pixel_values.shape)} '
            f'grid_thw={inputs.image_grid_thw.detach().cpu().tolist()} '
            f'tokens={inputs.input_ids.shape[1]}',
            flush=True,
        )
        t0 = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                # use_cache=True,
                # past_key_values=self.past_key_values,
                return_dict_in_generate=True,
                # raw_input_ids=copy.deepcopy(inputs.input_ids),
            )
        output_ids = outputs.sequences

        t1 = time.time()
        self.llm_output = self.processor.tokenizer.decode(
            output_ids[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        )
        self.last_output_ids = copy.deepcopy(output_ids[0])
        self.past_key_values = copy.deepcopy(outputs.past_key_values)
        print(f"output {self.episode_idx}  {self.llm_output} cost: {t1 - t0}s")
        if bool(re.search(r'\d', self.llm_output)):
            coord = [int(c) for c in re.findall(r'\d+', self.llm_output)]
            if len(coord) < 2:
                raise ValueError(f'S2 produced an incomplete coordinate: {self.llm_output!r}')
            x, y = coord[0], coord[1]
            in_bounds = 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]
            print(
                f'[S2 pixel] text_xy=({x}, {y}) original_image={rgb.shape[1]}x{rgb.shape[0]} '
                f'in_bounds={in_bounds}',
                flush=True,
            )
            pixel_goal = [int(coord[1]), int(coord[0])]
            image_grid_thw = torch.cat([thw.unsqueeze(0) for thw in inputs.image_grid_thw], dim=0)
            pixel_values = inputs.pixel_values
            t0 = time.time()
            with torch.no_grad():
                traj_latents = self.model.generate_latents(output_ids, pixel_values, image_grid_thw)
                return None, traj_latents, pixel_goal

        else:
            action_seq = self.parse_actions(self.llm_output)
            return action_seq, None, None

    def step_s1(self, latent, rgb, depth):
        with torch.no_grad():
            all_trajs = self.model.generate_traj(latent, rgb, depth)
        return all_trajs

    def step_manual_pixel(self, rgb, depth, instruction, pixel_xy):
        """Run the normal goal-latent and S1 path with a user-supplied S2 pixel.

        ``pixel_xy`` follows the textual S2 convention (x, y).  The coordinate
        is part of the assistant token sequence passed to ``generate_latents``;
        it is not deprojected geometrically or used only for visualization.
        """
        x, y = (int(pixel_xy[0]), int(pixel_xy[1]))
        image = Image.fromarray(rgb).convert('RGB').resize((self.resize_w, self.resize_h))

        sources = copy.deepcopy(self.conversation)
        sources[0]["value"] = sources[0]["value"].replace('<instruction>.', instruction)
        sources[0]["value"] += f" {self.conjunctions[0]}{DEFAULT_IMAGE_TOKEN}."
        parts = split_and_clean(sources[0]["value"])
        user_content = []
        for part in parts:
            if part == DEFAULT_IMAGE_TOKEN:
                user_content.append({"type": "image", "image": image})
            else:
                user_content.append({"type": "text", "text": part})

        # This is equivalent to S2 having generated the selected coordinate.
        messages = [
            {'role': 'user', 'content': user_content},
            {'role': 'assistant', 'content': [{'type': 'text', 'text': f'{x} {y}'}]},
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = self.processor(text=[text], images=[image], return_tensors='pt').to(self.device)
        image_grid_thw = torch.cat([thw.unsqueeze(0) for thw in inputs.image_grid_thw], dim=0)
        with torch.no_grad():
            latent = self.model.generate_latents(inputs.input_ids, inputs.pixel_values, image_grid_thw)

        processed_rgb = np.array(Image.fromarray(rgb).resize((224, 224))) / 255
        processed_depth = np.array(Image.fromarray(depth).resize((224, 224)))
        rgbs = torch.stack(
            [torch.from_numpy(processed_rgb), torch.from_numpy(processed_rgb)]
        ).unsqueeze(0).to(self.device)
        depths = torch.stack(
            [torch.from_numpy(processed_depth), torch.from_numpy(processed_depth)]
        ).unsqueeze(0).unsqueeze(-1).to(self.device)
        trajectories = self.step_s1(latent, rgbs, depths)

        output = S2Output()
        output.output_pixel = [y, x]
        output.output_latent = latent
        output.output_trajectory = traj_to_actions(trajectories, use_discrate_action=False)
        return output
