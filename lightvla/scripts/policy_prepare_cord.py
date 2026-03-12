from pathlib import Path
import torch
import cv2
import numpy as np
import pickle
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from transformers import  AutoTokenizer
from lightvla.policies.lightvla.policy_lightvla_cord import LightVLAPolicy
import queue
from lightvla.datasets.factory import Normalize
import threading
from typing import Union, List
from PIL import Image
import pickle
from torch import Tensor
from collections import deque
import time
from lightvla.utils.image_utils import filter_depth_numpy
from lightvla.common.utils.utils import init_logging
from lightvla.common.utils.utils import auto_select_torch_device
from torchvision.transforms.functional import InterpolationMode
import torchvision.transforms as T
from lightvla.common.constants import IMG_CONTEXT_TOKEN, IMG_START_TOKEN, IMG_END_TOKEN, IMAGENET_MEAN, IMAGENET_STD
    

# === Image Transformations ===
def build_transform(image_size: tuple = (448, 448)):
    return T.Compose([
        T.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

class ImageDisplayer:
    def __init__(self, window_name="Camera Grid", max_queue=1):
        self.q = queue.Queue(maxsize=max_queue)
        self.running = True
        self.window_name = window_name
        self.thread = threading.Thread(target=self._display_loop)
        self.thread.daemon = True  # 保证主程序退出时自动关闭
        self.thread.start()

    def display(self, image):
        if image is None:
            print(f"Warning: Received None image for display.")
            return
        if not self.q.empty():
            try:
                self.q.get_nowait()  # 丢掉旧帧
            except queue.Empty:
                pass
        self.q.put(image)

    def _display_loop(self):
        while self.running:
            try:
                image = self.q.get(timeout=0.5)
                if image is not None:
                    print(f"Displaying image")
                    cv2.imshow(self.window_name, image)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        self.running = False
            except queue.Empty:
                continue
        cv2.destroyAllWindows()

    def stop(self):
        self.running = False
        self.thread.join()
    
class LightVLANetInference:
    def __init__(self, eval_cfg: LightVLAConfig, embodiment_id: int = 0):
        self.pretrained_name_or_path = eval_cfg.pretrained_name_or_path
        self.eval_cfg = eval_cfg
        eval_cfg.is_eval = True # hack
        eval_cfg.use_ema = False

        self.embodiment_id = embodiment_id
        self.use_depth = eval_cfg.use_depth
        if self.use_depth:
            self.min_depth = 0.25
            self.max_depth = 2.
        # Initialize Florence Model and tokenizer
        self.do_compile = eval_cfg.do_compile
        self.tokenizer = AutoTokenizer.from_pretrained(eval_cfg.internvl_path, trust_remote_code=True, use_fast=False)
        self.num_image_token = eval_cfg.num_image_token
        self.max_text_length = eval_cfg.max_text_length # InternVL3_5 supports up to 1024 tokens
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

        self.temporal_ensemble_coeff = eval_cfg.temporal_ensemble_coeff
        if self.temporal_ensemble_coeff is not None:
            self.temporal_ensembler_online = ACTTemporalEnsembler(eval_cfg.temporal_ensemble_coeff, eval_cfg.chunk_aggregation)
        

        self.max_episode_len = 20000
        self.chunk_aggregation = int(eval_cfg.chunk_aggregation)

        # for actions
        self.chunk_size = eval_cfg.chunk_size
        self.action_dim = eval_cfg.action_dim
        
        action_chunk_device = torch.device('cpu')
        self.all_time_actions = torch.zeros(
                [
                    self.max_episode_len,
                    self.max_episode_len + self.chunk_size,
                    self.action_dim
                ]
            ).to(action_chunk_device)
        
        # for obs, loss, and etc.
        self.obs_joint_state_dim = eval_cfg.obs_joint_state_dim

        self.original_image_size = eval_cfg.original_image_size
        self.target_image_size = eval_cfg.target_image_size
        self.tile_transform = build_transform(self.target_image_size)

        self.max_dim_mapping = eval_cfg.max_dim_mapping
        self.max_state_dim = self.max_dim_mapping.pop('observation.puppet_state', 30)
        self.max_views = self.max_dim_mapping.pop('observation.images', 1)


        # Initialize device
        self.device = auto_select_torch_device()

        # for diffusion policy
        self.policy = LightVLAPolicy(policy_cfg=eval_cfg)
        print('Policy and checkpoint initialized.')

        self.policy = self.load_snapshot(self.policy)
        print('Checkpoint loaded.')

        # for conditions and contact

        self.task_cur = ''
        self.task_end_label = torch.tensor([0.], dtype=torch.float32)

        self.cnt = 0

        self.reset()

        self.emb_task_stats, self.normalize_in_out = self._load_norm_stats_to_device(self.device)
        self.norm_stats = self.emb_task_stats[self.embodiment_id]

        # self.action_mask = torch.ones((eval_cfg.chunk_size, eval_cfg.action_dim), dtype=torch.bool).to(self.device)

    def _load_norm_stats_to_device(self, device: str):
        with open(self.eval_cfg.pre_save_norm_train, "rb") as file: 
            emb_task_stats_train = pickle.load(file)
        merged_feature = {**self.eval_cfg.input_features, **self.eval_cfg.output_features}
        normalize_in_out = Normalize(features=merged_feature, norm_map=self.eval_cfg.normalization_mapping, stats=emb_task_stats_train, device=device)
        emb_task_stats_tensor = normalize_in_out.stats_buffers

        return emb_task_stats_tensor, normalize_in_out

    def reset(self):
        """This should be called whenever the environment is reset."""
        if self.temporal_ensemble_coeff is not None:
            self.temporal_ensembler_online.reset()
        else:
            self._action_queue = deque([], maxlen=self.eval_cfg.n_action_steps)
        # self._action_queue = deque([], maxlen=int(self.chunk_aggregation*0.5)) # TODO


    def load_snapshot(self, policy: LightVLAPolicy):
        policy.load_pretrained_with_torch(self.pretrained_name_or_path)
        policy.net.to(self.device).eval()
        if self.eval_cfg.use_ema:
            policy.ema_net.to(self.device).eval()

        return policy
    
    def denormalize_action(self, action, norm_type='min_max') -> Tensor:
        if norm_type == 'min_max':
            action_min = self.norm_stats['action']['min']
            action_max = self.norm_stats['action']['max']
            action = (action + 1.) / 2.
            action = action * (action_max - action_min) + action_min
            return action # (100, 30)
        else:
            return action# (100, 30)
    
    def prepare_inference_obs(self, obs: dict, is_use_mask: bool):
        inference_data = {}
        # rgb
        bgr_raw = obs['images']['head']  
        bgr_img = cv2.imdecode(bgr_raw, cv2.IMREAD_COLOR)  # bgr, (h, w, 3), (480, 640, 3)
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)  # BGR -> RGB
        rgb_img = cv2.resize(rgb_img, dsize=self.target_image_size)  # (512, 512, 3)
        rgb_img = np.array(rgb_img, dtype=np.float32) / 255.0   # normalize image
        # depth
        depth_data = []
        if self.use_depth:
            depth_raw = obs['depths']['head'] 
            depth_16bit_mm = cv2.imdecode(depth_raw, cv2.IMREAD_UNCHANGED) # （h, w), (480, 640), unit: mm
            depth_16bit_m = cv2.resize(depth_16bit_mm, dsize=self.target_image_size) / 1000.  # (512, 512), mm -> m
            filted_depth_m = filter_depth_numpy(depth_16bit_m, self.max_depth, self.min_depth)
            depth_map = np.repeat(filted_depth_m[..., np.newaxis], 3, axis=2) # (512, 512, 3)
            depth_data.append(depth_map)

        

        images = [rgb_img] + depth_data 
        num_real_views = len(images)
        images_mask = torch.zeros(self.max_views, dtype=torch.bool)
        images_mask[:num_real_views] = True 

        while len(images) < self.max_views:
           
            if len(images) == 0:
                raise ValueError("Error: Image list is empty, using zero tensor for padding")
            else:
                dummy_image = np.zeros_like(images[0]) 
            images.append(dummy_image)

        image_data = np.stack(images, axis=0) 
        image_data = torch.from_numpy(image_data).float().permute(0, 3, 1, 2)

        image_num_tiles = torch.ones(image_data.shape[0], dtype=torch.long)
        # image_data = torch.stack([self.tile_transform(img) for img in image_data])  # (T_i, v, 448, 448)

        # proprioception
        arm_state = np.concatenate([obs['arm_joints']['left'], obs['arm_joints']['right']], axis=-1)
        arm_state = torch.from_numpy(arm_state).float()

        hand_state = np.concatenate([obs['hand_joints']['left'], obs['hand_joints']['right']], axis=-1)
        hand_state = torch.from_numpy(hand_state).float()

        waist_state = np.array(obs['waist_joints'][:1], dtype=np.float32)
        waist_state = torch.from_numpy(waist_state).float()

        chassis_state = np.array(obs['chassis_state']['chassis_twist'], dtype=np.float32)
        chassis_state = torch.from_numpy(chassis_state[[0, 1, -1]]).float()

        puppet_state = torch.cat([arm_state, hand_state, waist_state, chassis_state], dim=-1) # (30,)

        # obtain the task token
        multimodal_prompt = self._build_multimodal_prompt(image_num_tiles=image_num_tiles, text_prompt=self.task_cur)
        model_inputs = self.tokenizer(multimodal_prompt, return_tensors="pt", padding='max_length',
                                    truncation=True, max_length=self.max_text_length)
        prompt_token_ids: Tensor = model_inputs["input_ids"] # [1, 1024]
        prompt_attention_mask = model_inputs["attention_mask"] # [1, 1024]
        prompt_attention_mask = self.update_prompt_attention_mask(prompt_attention_mask, prompt_token_ids,
                                                                  image_num_tiles, images_mask) # [1, 1024]
        
        obs_dict = {
            key: tensor.unsqueeze(0).unsqueeze(0).to(self.device)
            for key, tensor in zip(
                ['observation.puppet_state', 'observation.arm_state', # (b, 1, 30), (b, 1, 14)
                'observation.hand_state', 'observation.waist_state',  # (b, 1, 12), (b, 1, 1)
                'observation.chassis_state'], # (b, 1, 3)
                [puppet_state, arm_state, hand_state, 
                 waist_state, chassis_state] 
            )
        }

        obs_dict = self.normalize_in_out.forward(item=obs_dict, embodiment_id=self.embodiment_id)

        arm_waist_state_normalized = torch.cat([obs_dict['observation.arm_state'], obs_dict['observation.waist_state']], dim=-1)
        obs_dict['observation.arm_waist_state'] = arm_waist_state_normalized

        
        # obs_key_list = list(obs_dict.keys())
        # for key in obs_key_list:
        #     padded_tensor, padded_tensor_mask = self._pad_tensor(obs_dict[key], self.max_state_dim)
        #     obs_dict[key] = padded_tensor
        #     obs_dict[f'{key}_mask'] = padded_tensor_mask

        inference_data = {
            'observation.images': image_data.unsqueeze(0).to(self.device), # (b, v, c, h, w)
            'observation.images_mask': images_mask.unsqueeze(0).to(self.device), # (1)
            **obs_dict,
            # 'action_mask': self.action_mask.unsqueeze(0), # (b, chunk_size, 30)
            'task_cur': self.task_cur,
            'prompt_token_ids': prompt_token_ids.unsqueeze(0).to(self.device), # (b, 1, token_dim)
            'prompt_attention_mask': prompt_attention_mask.unsqueeze(0).to(self.device), # (b, 1, token_dim)
        }

        self.cnt += 1

        return inference_data
    
    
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
    
    def temporal_ensembler_offline(self, step, pred_action, reset=False) -> Tensor:
        if reset:
            assert step == 0, 'Reset action chunking but step is not equal to 0'
            self.all_time_actions[...] = 0.
            
        pred_action = pred_action[:, :self.chunk_aggregation, :].to(self.all_time_actions.device)

        self.all_time_actions[[step], step : step + self.chunk_aggregation] = pred_action[-1:]
        actions_for_curr_step = self.all_time_actions[:, step].to(self.all_time_actions.device)
        actions_populated = torch.any(actions_for_curr_step != 0., axis=1)
        actions_for_curr_step = actions_for_curr_step[actions_populated]
        k = self.temporal_ensemble_coeff
        exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
        exp_weights = exp_weights / exp_weights.sum()
        exp_weights = torch.from_numpy(exp_weights).to(self.all_time_actions.device).unsqueeze(dim=1)#.to(self.device)

        pred_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True) # (1, 30)

        return pred_action
    
    
    def infer(self, obs=None, is_use_mask=False) -> Tensor:
        if obs is None:
            raise ValueError('obs must be provided!')

        start_data = time.perf_counter()
        input_data = self.prepare_inference_obs(obs, is_use_mask)
        end_data = time.perf_counter()
        print('data freq: ', 1 / (end_data - start_data))
        pred_action, pred_cond = self.policy.infer(input_data)
        end_infer = time.perf_counter()
        # print('pure infer freq: ', 1 / (end_infer - end_data))
        if self.temporal_ensemble_coeff is not None:
            actions_unnorm = self.denormalize_action(pred_action, norm_type='min_max')

            end_unnorm = time.perf_counter()
            # print('unnorm freq: ', 1 / (end_unnorm - end_infer))
            return actions_unnorm, pred_cond

        # Action queue logic for n_action_steps > 1. When the action_queue is depleted, populate it by
        # querying the policy.
        if len(self._action_queue) == 0:
            pred_action = pred_action[:, : self.eval_cfg.n_action_steps]
            # TODO(rcadene): make _forward return output dictionary?
            pred_action_umnorm = self.policy.unnormalize_outputs({'action': pred_action})['action']

            # `self.model.forward` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
            # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
            self._action_queue.extend(pred_action_umnorm.transpose(0, 1))
        return self._action_queue.popleft(), pred_cond

class ACTTemporalEnsembler:
    def __init__(self, temporal_ensemble_coeff: float, chunk_aggregation: int) -> None:
        """Temporal ensembling as described in Algorithm 2 of https://arxiv.org/abs/2304.13705.

        The weights are calculated as wᵢ = exp(-temporal_ensemble_coeff * i) where w₀ is the oldest action.
        They are then normalized to sum to 1 by dividing by Σwᵢ. Here's some intuition around how the
        coefficient works:
            - Setting it to 0 uniformly weighs all actions.
            - Setting it positive gives more weight to older actions.
            - Setting it negative gives more weight to newer actions.
        NOTE: The default value for `temporal_ensemble_coeff` used by the original ACT work is 0.01. This
        results in older actions being weighed more highly than newer actions (the experiments documented in
        https://github.com/huggingface/lerobot/pull/319 hint at why highly weighing new actions might be
        detrimental: doing so aggressively may diminish the benefits of action chunking).

        Here we use an online method for computing the average rather than caching a history of actions in
        order to compute the average offline. For a simple 1D sequence it looks something like:

        ```
        import torch

        seq = torch.linspace(8, 8.5, 100)
        print(seq)

        m = 0.01
        exp_weights = torch.exp(-m * torch.arange(len(seq)))
        print(exp_weights)

        # Calculate offline
        avg = (exp_weights * seq).sum() / exp_weights.sum()
        print("offline", avg)

        # Calculate online
        for i, item in enumerate(seq):
            if i == 0:
                avg = item
                continue
            avg *= exp_weights[:i].sum()
            avg += item * exp_weights[i]
            avg /= exp_weights[:i+1].sum()
        print("online", avg)
        ```
        """
        self.chunk_aggregation = chunk_aggregation  # Use about 70% of the chunk size for ensembling.
        self.ensemble_weights = torch.exp(-temporal_ensemble_coeff * torch.arange(self.chunk_aggregation ))
        self.ensemble_weights_cumsum = torch.cumsum(self.ensemble_weights, dim=0)
        self.reset()

    def reset(self):
        """Resets the online computation variables."""
        self.ensembled_actions = None
        # (chunk_size,) count of how many actions are in the ensemble for each time step in the sequence.
        self.ensembled_actions_count = None

    def update(self, actions: Tensor) -> Tensor:
        """
        Takes a (batch, chunk_size, action_dim) sequence of actions, update the temporal ensemble for all
        time steps, and pop/return the next batch of actions in the sequence.
        """
        self.ensemble_weights = self.ensemble_weights.to(device=actions.device)
        self.ensemble_weights_cumsum = self.ensemble_weights_cumsum.to(device=actions.device)
        if self.ensembled_actions is None:
            # Initializes `self._ensembled_action` to the sequence of actions predicted during the first
            # time step of the episode.
            self.ensembled_actions = actions.clone()[:, :self.chunk_aggregation, :]
            # Note: The last dimension is unsqueeze to make sure we can broadcast properly for tensor
            # operations later.
            self.ensembled_actions_count = torch.ones(
                (self.chunk_aggregation, 1), dtype=torch.long, device=self.ensembled_actions.device
            )
        else:
            # self.ensembled_actions will have shape (batch_size, chunk_size - 1, action_dim). Compute
            # the online update for those entries.
            self.ensembled_actions *= self.ensemble_weights_cumsum[self.ensembled_actions_count - 1]
            self.ensembled_actions += actions[:, :self.chunk_aggregation-1] * self.ensemble_weights[self.ensembled_actions_count]
            self.ensembled_actions /= self.ensemble_weights_cumsum[self.ensembled_actions_count]
            self.ensembled_actions_count = torch.clamp(self.ensembled_actions_count + 1, max=self.chunk_aggregation)
            # The last action, which has no prior online average, needs to get concatenated onto the end.
            self.ensembled_actions = torch.cat([self.ensembled_actions, actions[:, self.chunk_aggregation-1:self.chunk_aggregation]], dim=1)
            self.ensembled_actions_count = torch.cat(
                [self.ensembled_actions_count, torch.ones_like(self.ensembled_actions_count[-1:])]
            )
        # "Consume" the first action.
        action, self.ensembled_actions, self.ensembled_actions_count = (
            self.ensembled_actions[:, 0],
            self.ensembled_actions[:, 1:],
            self.ensembled_actions_count[1:],
        )
        return action 
    
if __name__=="__main__":
    init_logging()
    pretrained_name_or_path = Path('/home/eai/lightVLA_gary/outputs/train/new/step_43000')

    config: LightVLAConfig = LightVLAConfig.from_pretrained(pretrained_name_or_path)
    config.pretrained_name_or_path = pretrained_name_or_path
    config.internvl_path = '/home/eai/lightVLA_gary/project-dexhand/InternVL3_5-1B'
    config.pre_save_norm_train = "/home/eai/lightVLA_gary/project-dexhand/b_door_task_norms/task_norm_stats_train.pkl"
    demo = LightVLANetInference(config)
        


