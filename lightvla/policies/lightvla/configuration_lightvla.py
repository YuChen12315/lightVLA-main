#!/usr/bin/env python

# Copyright 2024 Tony Z. Zhao and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass, field

from lightvla.common.optim.optimizers import AdamWConfig
from lightvla.configs.policies import PreTrainedConfig
from lightvla.configs.types import NormalizationMode
from pathlib import Path
from lightvla.common.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
import draccus
import os
import datetime as dt
from torch import Tensor
from typing import Optional
from lightvla.policies.lightvla.backbone_2d import Backbone2DConfig

CONFIG_NAME = "config.json"

@PreTrainedConfig.register_subclass("lightvla_new")

@dataclass
class ActionLossConfig:
    loss_func: str = 'mse_loss'
    type: str = 'flow'
    weight: float = 1.
    shape: tuple | None = (100, 30)

@dataclass
class ActionHeadConfig:
    action_model_type: str = 'DiT-B'
    hidden_size: int = 1024
    add_pos_embed: bool = True
    max_seq_len: int = 1024
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    num_target_vision_tokens: int = 32 

DIT_CONFIG_MAP = {
    "DiT-B": {
        "input_embedding_dim": 768,
        "attention_head_dim": 64,
        "num_attention_heads": 12,
    },
    "DiT-L": {
        "input_embedding_dim": 1536,
        "attention_head_dim": 48,
        "num_attention_heads": 32,
    },
}

@dataclass
class DiTConfig:
    cross_attention_dim: int = 1024
    dropout: float = 0.2
    final_dropout: bool = True
    interleave_self_attention: bool = True
    norm_type: str = 'ada_norm'
    num_layers: int = 16
    output_dim:int = 1024
    positional_embeddings: Optional[str] = None
    input_embedding_dim: int = 768
    attention_head_dim: int = 64
    num_attention_heads: int = 12




@dataclass
class LightVLAConfig(PreTrainedConfig):
    """Configuration class for the LightVLA policy.

    The parameters you will most likely need to change are the ones which depend on the environment / sensors.
    Those are: `input_shapes` and 'output_shapes`.

    """
    #  internvl, dataset misc
    max_dim_mapping: dict[str, int] = field(
        default_factory=lambda: {
            "observation.images": 1,
            'observation.puppet_state': 30,
            'action': 30,
            'observation.touch_state': 52,
        }
    )



    return_cls_only: bool = False
    num_categories: int = 1
    flowmatching_num_layers: int = 8
    flowmatching_num_heads: int = 8

    # finetuning
    is_finetune_vlm: bool =  False
    is_finetune_action_head: bool = True

    type: str = 'lightvla'
    # for image
    original_image_size: tuple = (512, 512) # (w, h)
    target_image_size: tuple = (384, 384) # (w, h)
    # Input / output structure.
    use_depth: bool = False
    use_touch: bool = False
    use_rename_task: bool = False
    n_obs_steps: int = 1
    chunk_size: int = 50
    chunk_aggregation: int = None
    action_dim: int = 30
    n_action_steps: int = 1
    repeated_diffusion_steps: int = 8
    
    action_hidden_dim: int = 1024
    arm_dim: int = 14
    hand_dim: int = 12
    waist_dim: int = 1
    tactile_dim: int = 52
    obs_touch_steps: int = 10

    interpolation_num: int = 30 # the number of the interpolation points
    prob_cur_task: float = 0.7 # the probability of selecting the current task

    condition_dim: int = 1
    condition_embed_decode_dim: int = 1
    task_percent_embed_decode_dim: int = 2  # puppet + action
    situation_num: int = 3
    obs_joint_state_dim: int = 30
    obs_joint_state_hidden_dim: int = 1024
    token_length: int = 20
    token_dim: int = 1024 
    num_image_token: int = 256
    max_text_length: int = 1024 # InternVL3_5 supports up to 1024 tokens

    use_image_transforms: bool = False
    use_custem_imagenet_stats: bool = False

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "ARM_STATE": NormalizationMode.MIN_MAX,
            "HAND_STATE": NormalizationMode.MIN_MAX,
            "CHASSIS_STATE": NormalizationMode.MIN_MAX,
            "WAIST_STATE": NormalizationMode.MIN_MAX,
            "PUPPET_STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
            "TACTILE": NormalizationMode.IDENTITY
        }
    )

    # Architecture.
    # Florence network and vision backbone.
    norm_stats_path: str | Path = "/media/project-dexhand/dataset/ManiDoor_h5/tianyi25_brain/blue_door_task_norms"
    internvl_path: str | Path = '/media/project-dexhand/dataset/InternVL3_5-1B'
    pre_save_norm_train: str | Path = 'task_norm_stats_train.pkl'
    pre_save_norm_val: str | Path = 'task_norm_stats_val.pkl'
    pretrained_name_or_path: str | Path | None = None
    freeze_vision_model: bool = True
    do_compile: bool = True
    do_profile: bool = False
    use_ema: bool = True
    is_eval: bool = False
    ema_interval: int = 2
    # diffusion config
    num_inference_timesteps: int = 4
    num_timestep_buckets: int = 1000
    
    #backbone2d
    backbone_2d_config: Backbone2DConfig = field(default_factory=Backbone2DConfig)
    
    
    # Cord Transformer layers.
    pre_norm: bool = True
    cord_dropout: float = 0.1
    dim_model: int = 64
    n_heads: int = 4
    dim_feedforward: int = 1024
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 1
    n_decoder_layers: int = 1
    use_waist: bool = True

    # Cord AE
    is_cord_decoder: bool = True
    fc_proj_dim: int = 128
    decoder_input_dim: int = 64
    decoder_layer_dims: list = field(default_factory=lambda: [64, 32])
    decoder_activation: str = 'elu'

    # Inference.
    # Note: the value used in ACT when temporal ensembling is enabled is 0.01.
    temporal_ensemble_coeff: float | None = 0.01

    # Training and loss computation.
    action_loss_config: ActionLossConfig = field(default_factory=ActionLossConfig)
    action_head_config: ActionHeadConfig = field(default_factory=ActionHeadConfig)

    dit_config: DiTConfig = field(default_factory=DiTConfig)


    # optimizer
    optimizer_lr: float = 1e-5
    cord_optimizer_lr: float = 5e-4
    optimizer_weight_decay: float = 1e-3
    optimizer_fused: bool = True
    grad_clip_norm: float = 1.0
    # scheduler for epoch
    scheduler_warmup_steps: int = 1000 

    def __post_init__(self):
        super().__post_init__()
        self.action_loss_config.shape = (self.chunk_size, self.action_dim)
        if self.chunk_size is not None:
            self.chunk_aggregation = self.chunk_size

        action_model_type = self.action_head_config.action_model_type
        if action_model_type not in DIT_CONFIG_MAP:
            raise ValueError(f"Unsupported action_model_type: `{action_model_type}`")

        config_vals = DIT_CONFIG_MAP[action_model_type]
        self.dit_config.input_embedding_dim = config_vals["input_embedding_dim"]
        self.dit_config.attention_head_dim = config_vals["attention_head_dim"]
        self.dit_config.num_attention_heads = config_vals["num_attention_heads"]
        self.dit_config.cross_attention_dim = self.action_head_config.hidden_size



        if self.is_finetune_vlm == self.is_finetune_action_head == False:
            raise ValueError(
                f"The values of 'is_finetune_vlm' and 'is_finetune_action_head' cannot both be false. \
                Got `is_finetune_vlm={self.is_finetune_vlm}` and is_finetune_action_head={self.is_finetune_action_head}"
            )

        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise NotImplementedError(
                "`n_action_steps` must be 1 when using temporal ensembling. This is "
                "because the policy needs to be queried every step to compute the ensembled action."
            )
        if self.chunk_size < 1:
            raise ValueError(
                f"The chunk size must be greater than 0. Got `chunk_size={self.chunk_size}`"
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got `nobs_steps={self.n_obs_steps}`"
            )
        
        if self.chunk_aggregation > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the chunk_aggregation. Got "
                f"`chunk_aggregation={self.chunk_aggregation}`, and `chunk_size={self.chunk_size}`."
            )
        
    def _save_config_pretrained(self, save_directory: Path) -> None:
        with open(save_directory / CONFIG_NAME, "w") as f, draccus.config_type("json"):
            draccus.dump(self, f, indent=4)

    @classmethod
    def get_config_from_pretrained(cls, pretrained_name_or_path: str | Path, **policy_kwargs):
        model_id = str(pretrained_name_or_path)
        config_file: str | None = None
        if Path(model_id).is_dir():
            if CONFIG_NAME in os.listdir(model_id):
                config_file = os.path.join(model_id, CONFIG_NAME)
            else:
                raise FileNotFoundError(f"{CONFIG_NAME} not found in {Path(model_id).resolve()}")
        else:
            raise FileNotFoundError(f"{model_id} is not a dir") 
        
        # HACK: this is very ugly, ideally we'd like to be able to do that natively with draccus
        # something like --policy.path (in addition to --policy.type)
        cli_overrides = policy_kwargs.pop("cli_overrides", [])
        return draccus.parse(cls, config_file, args=cli_overrides)
        
    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
            fused=self.optimizer_fused,
            grad_clip_norm=self.grad_clip_norm
        )
    
    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=self.scheduler_warmup_steps
        )

    def validate_features(self) -> None:
        if not self.image_features and not self.env_state_feature:
            raise ValueError("You must provide at least one image or the environment state among the inputs.")

    @property
    def observation_delta_indices(self) -> None:
        return None
    
    @property
    def touch_delta_indices(self) -> list:
        return list(range(1 - self.obs_touch_steps, 1))

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
    


