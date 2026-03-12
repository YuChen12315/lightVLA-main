from lightvla.common.utils.utils import init_logging
from lightvla.common.datasets.compute_stats import aggregate_stats
from lightvla.common.datasets.lerobot_dataset import LeRobotDataset
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from lightvla.utils.joint_traj_planning import jtraj
from termcolor import colored
import logging
from PIL import Image
import torch
from torch import Tensor
from pathlib import Path
from transformers import AutoTokenizer
import pickle
from lightvla.utils.image_utils import rgb_to_depth_meters, filter_depth_tensor
from lightvla.common.datasets.utils import dataset_to_policy_features
from lightvla.common.datasets.transforms import ImageTransforms
from lightvla.datasets.factory import fetch_datasets
from lightvla.configs.types import FeatureType
from collections import defaultdict
from lightvla.datasets.factory import Normalize
from lightvla.common.datasets.transforms import ImageTransformsConfig
import copy
from torchvision.transforms.functional import InterpolationMode
from torchvision.transforms.functional import to_pil_image
from typing import Union, List
import torchvision.transforms as T

from lightvla.common.constants import IMG_CONTEXT_TOKEN, IMG_START_TOKEN, IMG_END_TOKEN, IMAGENET_MEAN, IMAGENET_STD


# === Image Transformations ===
def build_transform(image_size: tuple = (448, 448)):
    return T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def custom_collate_fn(batch: list[dict[str, Tensor]]) -> dict[str, list | Tensor]:
    LIST_KEYS = {"prompt", "observation.images"}
    custom_batch = {}

    for key in batch[0].keys():
        values = [item[key] for item in batch]
        if key in LIST_KEYS:
            custom_batch[key] = values
        else:
            custom_batch[key] = torch.stack(values, dim=0)

    return custom_batch


def load_data(repo_ids: list[str], 
              root: str | Path | None = None, 
              policy_cfg: LightVLAConfig | None = None,
              pre_save_norm: list | None = None, 
              is_train_data: bool = True,
             ):
    if is_train_data:
        root = f'{root}/train'
    else:
        root = f'{root}/val'

    datasets = fetch_datasets(repo_ids=repo_ids, root=root, policy_cfg=policy_cfg)
    
    first_ds_meta = datasets[0].meta
    if first_ds_meta is not None:
        features = dataset_to_policy_features(first_ds_meta.features)
    else:
        raise ValueError("first_ds_meta does not exist.")
    
    policy_cfg.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    policy_cfg.input_features = {key: ft for key, ft in features.items() if key not in policy_cfg.output_features}

    vla_dataset = Lerobot2VLADataset(datasets=datasets,
                                       is_train_data=is_train_data,
                                       pre_save_norm=pre_save_norm,
                                       root=root,
                                       policy_cfg=policy_cfg
                                       )

    return vla_dataset


class Lerobot2VLADataset(torch.utils.data.Dataset):
    def __init__(self, 
                 datasets: list[LeRobotDataset],
                 is_train_data: bool = True,
                 pre_save_norm: list | None = None,
                 root: str | Path | None = None,
                 policy_cfg: LightVLAConfig | None = None
                 ):
        """
        datasets: the datasets list of all tasks, the item type is LeRobotDataset

        task_stats: the stats of state, action, etc.

        task2ep2fr_indices: task_to_episode_to_frame indices

        root: the root directory for storing datasets, e.g. "/media/ps/robot_data/project-dexhand/dataset"

        policy_cfg: policy config, containing use_depth, use_touch flags etc.

        """
        
        super().__init__()
        self._datasets: list[LeRobotDataset] = datasets
        self.policy_cfg = policy_cfg
        self.is_train_data = is_train_data
        self.pre_save_norm = pre_save_norm
        if is_train_data is None:
            raise ValueError('plase specify whether is_train_data is True in get_norm_stats function')
        self.root = root
        self.prob_cur_task = policy_cfg.prob_cur_task  # the probability of selecting the current task
        self.interpolation_num = policy_cfg.interpolation_num
        self.chunk_size = policy_cfg.chunk_size # the action chunk size
        self.use_touch = policy_cfg.use_touch # whether to use the touch infos
        self.use_rename_task = policy_cfg.use_rename_task
        self.obs_touch_steps = policy_cfg.obs_touch_steps

        self.target_image_size = policy_cfg.target_image_size 
        self.original_image_size = policy_cfg.original_image_size
        self.target_aspect_ratio = self._get_target_aspect_ratio(target_image_size=self.target_image_size)
        

        # TODO, processing the depth maps
        self.use_depth = policy_cfg.use_depth # whether to use depth maps, TODO
        if self.use_depth:
            self.min_depth = 0.25
            self.max_depth = 2.

        self.touch_delta_indices = policy_cfg.touch_delta_indices
        
        self.task_pool, self.task_index_to_task = self._get_task_pool(self._datasets)
        logging.info(f'task pool: {self.task_pool}')

        self.home_pos_stats = self.get_home_pos_stats(datasets, self.task_index_to_task)
        logging.info(f'the home position stats are calculated')
        self.total_task_frames = sum([ds.num_frames for ds in datasets])
        self.total_task_episodes = sum([ds.num_episodes for ds in datasets])

        # Tokenizer for language instructions
        self.tokenizer = AutoTokenizer.from_pretrained(policy_cfg.internvl_path, trust_remote_code=True, use_fast=False)
        self.num_image_token = policy_cfg.num_image_token
        self.max_text_length = policy_cfg.max_text_length # InternVL3_5 supports up to 1024 tokens
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

        self.image_transforms = (ImageTransforms(ImageTransformsConfig()) if policy_cfg.use_image_transforms else None) 
        self.tile_transform = build_transform(self.target_image_size)
        self.use_custem_imagenet_stats = policy_cfg.use_custem_imagenet_stats
        self.max_dim_mapping = policy_cfg.max_dim_mapping
        self.max_views = self.max_dim_mapping.pop('observation.images', 3)

        self.embodiment_groups = defaultdict(list)
        for ds in self._datasets:
            embodiment_type = ds.repo_id.split('/')[0]
            self.embodiment_groups[embodiment_type].append(ds)
        self.robot_to_embodiment_id = {key: i for i, key in enumerate(self.embodiment_groups.keys())}

        self.emb_task_stats_tensor, self.emb_task2ep2fr_indices, self.normalize_in_out = self._load_norm_stats(norm_stats_path=policy_cfg.norm_stats_path)
        self.action_stats = self.pad_action_stats(self.emb_task_stats_tensor, norm_type='min_max')


    def __len__(self):
        return self.total_task_frames
    
    def __getitem__(self, idx):
        embodiment_type, task_idx, global_ep_idx, local_ep_idx, frame_id_per_ds, frame_id_per_ep = self.emb_task2ep2fr_indices[idx]
        cur_dataset = self.embodiment_groups[embodiment_type][task_idx]
        cur_frame_data = cur_dataset[frame_id_per_ds]
        task_description = cur_frame_data['task']
        if self.use_rename_task:
            task_description = self.rename_task_name(task_description)
        episode_length = cur_dataset.meta.episodes[local_ep_idx]['length']

        chunk_actions = cur_frame_data['action']
        action_is_pad = cur_frame_data['action_is_pad']
        action_is_pad = self.reconstruct_is_pad(action_is_pad)

        frame_puppet_state = cur_frame_data['observation.puppet_state'] # (30, )
        frame_arm_state = cur_frame_data['observation.arm_state'] # (14, )
        frame_hand_state = cur_frame_data['observation.hand_state'] # (12, )
        frame_waist_state = torch.tensor([cur_frame_data['observation.waist_state']]) # (1, )
        frame_chassis_state = cur_frame_data['observation.chassis_state'] # (3, )
        if self.use_touch:
            seq_touch_states = self.get_seq_touch_states(cur_dataset, frame_id_per_ds, local_ep_idx) # (seq_touch_len, 52)

        # Initialize condition information with default values
        # binary_label = (batch['frame_index'] >= (batch['length'] - 25)).float().unsqueeze(1)
        episode_end_index = int(episode_length - episode_length * 0.09)
        embodiment_id = self.robot_to_embodiment_id[embodiment_type]
        cond_info = {
            'prompt': task_description,  # Current task description
            'task_end_label': torch.tensor(frame_id_per_ep >= episode_end_index).float(),
            'embodiment_id': torch.tensor(embodiment_id, dtype=torch.long)
        }
        
        rgb_data = []
        depth_data = []

        image_keys = cur_dataset.meta.camera_keys
        for key in image_keys:
            if '_depth' not in key:
                rgb_img = cur_frame_data[key] # (3, 512, 512)
                if self.image_transforms is not None:
                    rgb_img = self.image_transforms(rgb_img)
                rgb_data.append(rgb_img)
            elif '_depth' in key and self.use_depth: 
                rgb_depth = cur_frame_data[key] # (3, 512, 512)
                depth_m = rgb_to_depth_meters(rgb_depth) # (512, 512), unit: m
                filted_depth_m = filter_depth_tensor(depth_m, self.max_depth, self.min_depth) # (512, 512)
                depth_map = filted_depth_m.unsqueeze(0).repeat(3, 1, 1) # (3, 512, 512)
                depth_data.append(depth_map)

        images = rgb_data + depth_data 
        num_real_views = len(images)
        images_mask = torch.zeros(self.max_views, dtype=torch.bool)
        images_mask[:num_real_views] = True 

        while len(images) < self.max_views:
           
            if len(images) == 0:
                dummy_image = torch.zeros((3,) + self.original_image_size)
                logging.info("Warning: Image list is empty, using zero tensor for padding")
            else:
                dummy_image = torch.zeros_like(images[0]) 
            images.append(dummy_image)

        image_data = torch.stack(images, dim=0)  # (v, c, h, w) 

        image_data, image_num_tiles = self._preprocess_images(image_tensors=image_data)


        obs_action_dict = {
            key: tensor
            for key, tensor in zip(
                ['action', 'observation.puppet_state', 'observation.arm_state', # (chunk_size, 30), (30), (14)
                'observation.hand_state', 'observation.waist_state',  # (12), (1)
                'observation.chassis_state'], # (3)
                [chunk_actions, frame_puppet_state, frame_arm_state, frame_hand_state, 
                 frame_waist_state, frame_chassis_state] 
            )
        }
        if self.use_touch:
            obs_action_dict.update({'observation.touch_state': seq_touch_states}) # (seq_touch_len, 52)

        # nomalize the input and output
        obs_action_dict = self.normalize_in_out.forward(item=obs_action_dict, embodiment_id=embodiment_id)

        frame_arm_waist_state_normalized = torch.cat([obs_action_dict['observation.arm_state'], obs_action_dict['observation.waist_state']], dim=-1)
        obs_action_dict['observation.arm_waist_state'] = frame_arm_waist_state_normalized

        # padding the state and action of different embodiments into the same dimension
        for key, max_dim in self.max_dim_mapping.items():
            if 'touch' in key and (not self.use_touch):
                continue  # skip padding tactile when touch is disabled
            padded_tensor, padded_tensor_mask = self._pad_tensor(
                obs_action_dict[key], max_dim
            )
            obs_action_dict[key] = padded_tensor.to(dtype=torch.bfloat16)
            obs_action_dict[f'{key}_mask'] = padded_tensor_mask
        
        action_is_pad = action_is_pad.unsqueeze(1).expand_as(obs_action_dict['action']).float() # note
        
        multimodal_prompt = self._build_multimodal_prompt(image_num_tiles=image_num_tiles, text_prompt=cond_info['prompt'])
        model_inputs = self.tokenizer(multimodal_prompt, return_tensors="pt", padding='max_length',
                                    truncation=True, max_length=self.max_text_length)
        prompt_token_ids = model_inputs["input_ids"] # [1, 1024]
        prompt_attention_mask = model_inputs["attention_mask"] # [1, 1024]
        prompt_attention_mask = self.update_prompt_attention_mask(prompt_attention_mask, prompt_token_ids,
                                                                  image_num_tiles, images_mask) # [1, 1024]
     

        task_meta_data = {k: v for k, v in zip(
                ['prompt', 'task_end_label', 'embodiment_id'],
                [cond_info['prompt'], cond_info['task_end_label'], cond_info['embodiment_id']]
            )}
         
        record_dict = {
            'observation.images': image_data,  # ( v, c, h, w)
            'observation.images_mask': images_mask,
            'action_is_pad': action_is_pad, # (chunk_size, 30)
            'prompt_token_ids': prompt_token_ids, # (1, token_dim)
            'prompt_attention_mask': prompt_attention_mask, # (1, token_dim)
            **obs_action_dict,
            **task_meta_data
        }

        return record_dict
    
    def _build_multimodal_prompt(
        self,
        image_num_tiles: Tensor,
        text_prompt: str
    ) -> str:

        prompt = ''
        for i in range(len(image_num_tiles)):
            prompt += f"Image-{i+1}: <image>\n"
        prompt += text_prompt.strip()

        for tile_count in image_num_tiles:
            token_count = self.num_image_token * tile_count
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * token_count + IMG_END_TOKEN
            prompt = prompt.replace("<image>", image_tokens, 1)

        return prompt
    
    def update_prompt_attention_mask(self, prompt_attention_mask: Tensor, prompt_token_ids: Tensor,
                                     image_num_tiles: Tensor, images_mask: Tensor
                                     ):
        
        img_token_ids_mask = (prompt_token_ids == self.img_context_token_id) # [1, 1024]
        img_token_locations = torch.where(img_token_ids_mask)[1] # [768]

        token_idx = 0
        for i, valid in enumerate(images_mask):
            num_tiles_for_this_image = image_num_tiles[i]  
            num_tokens_for_this_image = num_tiles_for_this_image * self.num_image_token 

            if not valid:
                start_idx = img_token_locations[token_idx]
                end_idx = start_idx + num_tokens_for_this_image
                prompt_attention_mask[0, start_idx:end_idx] = 0

            token_idx += num_tokens_for_this_image

        return prompt_attention_mask

    def _stack_padded_stats(self, emb_norm_stats, stat_key: str, feature_key: str = "action"):
        max_dim = self.max_dim_mapping[feature_key]
        return torch.stack([
            self._pad_tensor(emb_norm_stats[i][feature_key][stat_key], max_dim)[0]
            for i in range(len(emb_norm_stats))
        ], dim=0)

    def pad_action_stats(self, emb_task_stats_tensor: dict[str, dict[str, dict[str, torch.Tensor]]], norm_type='min_max'):
        emb_norm_stats = copy.deepcopy(emb_task_stats_tensor)
        if norm_type == 'min_max':
            action_min = self._stack_padded_stats(emb_norm_stats, "min")
            action_max = self._stack_padded_stats(emb_norm_stats, "max")
            action_stats = {'action_min': action_min, 'action_max': action_max}
        elif norm_type == 'mean_std':
            action_mean = self._stack_padded_stats(emb_norm_stats, "mean")
            action_std = self._stack_padded_stats(emb_norm_stats, "std")
            action_stats = {'action_mean': action_mean, 'action_std': action_std}

        return action_stats
    
    def _pad_tensor(
        self, 
        source_tensor: torch.Tensor, 
        max_dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:

        source_dim = source_tensor.shape[-1]
        
        if source_tensor.dim() > 1:
            padded_shape = (*source_tensor.shape[:-1], max_dim)
        else:
            padded_shape = (max_dim,)

        padded_tensor = torch.zeros(padded_shape, dtype=source_tensor.dtype, device=source_tensor.device)
        mask = torch.zeros(padded_shape, device=source_tensor.device)

        data_slice = (..., slice(0, source_dim))
        
        padded_tensor[data_slice] = source_tensor
        mask[data_slice] = True
            
        return padded_tensor, mask
    
    def _load_norm_stats(self, norm_stats_path: Path | str, is_save_norm: bool = True):
        emb_task2ep2fr_indices = self._get_emb_task_ep2fr_indices(self.embodiment_groups)
        if self.pre_save_norm is not None:
            if self.is_train_data:
                with open(self.pre_save_norm[0], 'rb') as file:
                    emb_task_stats = pickle.load(file)
            else:
                with open(self.pre_save_norm[1], 'rb') as file:
                    emb_task_stats = pickle.load(file)
            return emb_task_stats, emb_task2ep2fr_indices
        
        emb_task_stats = {}
        
        # emb_task_stats['emb_task2ep2fr_indices'] = emb_task2ep2fr_indices
        for embodiment_type, datasets in self.embodiment_groups.items():
            for ds in datasets:
                ds_task_stats = aggregate_stats([ds.meta.stats for ds in datasets]) # numpy
            embodiment_id =  self.robot_to_embodiment_id[embodiment_type]
            emb_task_stats[embodiment_id] = ds_task_stats
        
        merged_feature = {**self.policy_cfg.input_features, **self.policy_cfg.output_features}
        normalize_in_out = Normalize(features=merged_feature, norm_map=self.policy_cfg.normalization_mapping, stats=emb_task_stats)
        emb_task_stats_tensor = normalize_in_out.stats_buffers

        if is_save_norm:
            if self.is_train_data:
                filename = 'task_norm_stats_train.pkl'
            else:
                filename = 'task_norm_stats_val.pkl'
            norm_stats_file = Path(norm_stats_path)/f'{filename}'
            if norm_stats_file.exists():
                    norm_stats_file.unlink(missing_ok=True)
            norm_stats_file.parent.mkdir(exist_ok=True, parents=True)
            logging.info(colored(f"Task norm stats saved to: {str(norm_stats_file)}", "blue", attrs=["bold"]))
            with open(norm_stats_file, 'wb') as file:  
                pickle.dump(emb_task_stats, file)

        return emb_task_stats_tensor, emb_task2ep2fr_indices, normalize_in_out

    def _get_emb_task_ep2fr_indices(self, embodiment_groups: dict[str, list[LeRobotDataset]]):
        
        emb_task2ep2fr_indices = []
        for embodiment_type, datasets in embodiment_groups.items():
            global_episode_offset = 0  
            for task_idx, ds in enumerate(datasets):
                episodes_stats = ds.meta.episodes.values() # list of episodes stats

                frame_id_per_ds_start = 0
                # Generate indices for all frames in current task's episodes
                for stats in episodes_stats:
                    global_episode_index = global_episode_offset + stats['episode_index']
                    local_episode_index = stats['episode_index']
                    episode_len = stats['length']
                    emb_task2ep2fr_indices.extend(
                        [embodiment_type, task_idx, global_episode_index, local_episode_index, frame_id_per_ds_start + frame_id_per_ep,  frame_id_per_ep] 
                        for frame_id_per_ep in range(episode_len)
                )
                    frame_id_per_ds_start += episode_len
                # Update counters
                episode_count = len(episodes_stats)
                global_episode_offset += episode_count

        """
        for one task2ep2fr_indices: [ [emb_type0, task_id0, global_episode_index0, local_episode_index0, frame_id_per_ds0, frame_id_per_ep0], ..., [..., frame_id1]  ]
        """
        return emb_task2ep2fr_indices
    
    def get_seq_touch_states(self, dataset: LeRobotDataset, frame_id_per_ds: int, local_ep_idx: int):
        ep_start = dataset.episode_data_index["from"][local_ep_idx]
        ep_end = dataset.episode_data_index["to"][local_ep_idx]

        key = 'observation.touch_state'
        seq_indices_in_ds = {
            key: [max(ep_start.item(), min(ep_end.item() - 1, frame_id_per_ds + delta)) for delta in self.touch_delta_indices]
            }
        seq_touch_states = dataset._query_hf_dataset(seq_indices_in_ds)
        return seq_touch_states

    def reconstruct_is_pad(self, action_is_pad: Tensor):
        # keep the first n=5 repeating last-action padding
        all_result = torch.where(action_is_pad)[0]
        if all_result.shape[0] > 1:
            if all_result[0] + 1 == all_result[1]:
                start_ending_index = 5
                if all_result[0] + start_ending_index <= action_is_pad.shape[0]-1:
                    action_is_pad[all_result[0] : all_result[0]+start_ending_index] = False   
        is_pad = torch.where(action_is_pad, torch.tensor(0.), torch.tensor(1.)) # (chunk_size)

        return is_pad
    
    def _get_task_to_frame_index(self, datasets: list[LeRobotDataset]) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
        from itertools import accumulate

        task_indices = defaultdict(dict)
        for ds in datasets:
            episode_dicts = ds.meta.episodes
            task_to_lengths = defaultdict(list)
            for ep_dict in episode_dicts.values():
                task_name = ep_dict["tasks"][0]
                task_to_lengths[task_name].append(ep_dict["length"])

            task_name = ds.repo_id.split('/')[-1]
            for subtask_name, lengths in task_to_lengths.items():
                cumulative = list(accumulate(lengths))
                task_indices[task_name][subtask_name] = {
                    "from": torch.LongTensor([0] + cumulative[:-1]),
                    "to": torch.LongTensor(cumulative),
                }
        
        return task_indices
        
    def get_home_pos_stats(self, datasets: list[LeRobotDataset], task_index_to_task: dict) -> dict:
        stats_home_state = defaultdict(dict)
        task2frame_index = self._get_task_to_frame_index(datasets)
        for idx, task in task_index_to_task.items():
            subtask2frame_index = task2frame_index[task]
            for subtask, _index_dict in subtask2frame_index.items():
                task_home_state = self.get_task_home_state(datasets[idx], _index_dict)
                stats_home_state[task][subtask] = task_home_state

        return dict(stats_home_state)

    def get_task_home_state(self, dataset: LeRobotDataset, _index_dict: dict):
        ep_from = _index_dict['from'].tolist()
        arm_states = torch.stack([dataset.hf_dataset[first]['observation.arm_state'] for first in ep_from], dim=0) # (n, 14)
        hand_states = torch.stack([dataset.hf_dataset[first]['observation.hand_state'] for first in ep_from], dim=0) # (n, 12)
        
        puppet_states = torch.cat([arm_states, hand_states], dim=-1) # (n, 26)
        
        return torch.mean(puppet_states, dim=0) # (26, )
    
    # get the task names from datasets
    def _get_task_pool(self, datasets: list[LeRobotDataset]) -> dict[str, dict]:
        subtask_pool = defaultdict(dict)
        task_index_to_task = {}
        for idx, ds in enumerate(datasets):
            embodiment_type,task_name = ds.repo_id.split('/')
            subtask_pool[embodiment_type][task_name] = ds.meta.tasks # subtasks
            task_index_to_task[idx] = task_name
        return dict(subtask_pool), task_index_to_task
    
    # === Aspect Ratio Handling ===
    def _find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height, image_size):
        best_ratio_diff = float('inf')
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_ar = ratio[0] / ratio[1]
            diff = abs(aspect_ratio - target_ar)
            if diff < best_ratio_diff:
                best_ratio_diff = diff
                best_ratio = ratio
            elif diff == best_ratio_diff and area > 0.5 * image_size[0] * image_size[1] * ratio[0] * ratio[1]:
                best_ratio = ratio
        return best_ratio

    def _get_target_aspect_ratio(self, target_image_size: tuple = (448, 448), # (w, h))
                                 min_num=1, max_num=1,
                                 ): 
        orig_height, orig_width = self.original_image_size
        aspect_ratio = orig_width / orig_height

        # === 2. 计算目标分块比例 ===
        target_ratios = set(
            (i, j) for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if i * j <= max_num and i * j >= min_num
        )
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
        target_aspect_ratio = self._find_closest_aspect_ratio(
            aspect_ratio, target_ratios, orig_width, orig_height, target_image_size
        )

        return target_aspect_ratio

    def _dynamic_preprocess(self, image, target_aspect_ratio, image_size=(448, 448), use_thumbnail=False):
        image_side_length = image_size[0]
        target_width = image_side_length * target_aspect_ratio[0]
        target_height = image_side_length * target_aspect_ratio[1]
        blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
        resized_img = image.resize((target_width, target_height))
        processed_images = []
        for i in range(blocks):
            box = (
                (i % (target_width // image_side_length)) * image_side_length,
                (i // (target_width // image_side_length)) * image_side_length,
                ((i % (target_width // image_side_length)) + 1) * image_side_length,
                ((i // (target_width // image_side_length)) + 1) * image_side_length
            )
            split_img = resized_img.crop(box)
            processed_images.append(split_img)
        assert len(processed_images) == blocks
        if use_thumbnail and len(processed_images) != 1:
            thumbnail_img = image.resize(image_size)
            processed_images.append(thumbnail_img)
        return processed_images
    
    def _preprocess_images(
        self,
        image_tensors: List[Union[Image.Image, torch.Tensor]]
    ) -> tuple[torch.Tensor, List[int]]:

        pixel_values_list = []
        for i, image in enumerate(image_tensors):
            if isinstance(image, torch.Tensor):
                image = to_pil_image(image)
            tiles = self._dynamic_preprocess(image, target_aspect_ratio=self.target_aspect_ratio, image_size=self.target_image_size)
            tile_tensors = torch.stack([self.tile_transform(t) for t in tiles])  # (T_i, 3, 448, 448)
            pixel_values_list.append(tile_tensors)

        pixel_values = torch.cat(pixel_values_list, dim=0)
        num_tiles_list = [pv.shape[0] for pv in pixel_values_list]
        image_num_tiles = torch.tensor(num_tiles_list, dtype=torch.long)
        
        return pixel_values, image_num_tiles
    


    
    
    def rename_task_name(self, task: str) -> str:
        if 'blue' in task:
            return 'open and go through blue door'
        elif 'green' in task:
            return 'open and go through green door'
        elif 'red' in task:
            return 'open and go through red door'
        elif 'white' in task:
            return 'open and go through white door'
        elif 'sliding' in task:
            return 'open sliding door'
        else:
            raise ValueError('Error door name')
    

if __name__ == "__main__":
    init_logging()
    repo_ids = ['Gary/open_blue_door']
    root = "/media/project-dexhand/dataset/ManiDoor_lerobot_live_stable"
    policy_cfg = LightVLAConfig(use_depth=False)
    logging.info("Loading and processing dataset...")
    train_dataset = load_data(repo_ids=repo_ids, root=root, policy_cfg=policy_cfg, pre_save_norm=None, is_train_data=True)
    
    train_dataset[6]

    












