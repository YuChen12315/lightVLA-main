import torch
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from torch import nn
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from torch import Tensor
import math
import gc

from typing import Optional
from lightvla.common.constants import IMG_CONTEXT_TOKEN
from lightvla.policies.lightvla.backbone_2d import Backbone2D
from lightvla.common.datasets.preprocess import DataPreprocessor
from lightvla.policies.lightvla.internvl3.projector import FusedMLPProjector


class InternVL3_5Net_3d(nn.Module):
    def __init__(self, policy_cfg: LightVLAConfig):
        super().__init__()
        self._device = policy_cfg.device
        self.image_size = policy_cfg.target_image_size
        self.max_text_length = policy_cfg.max_text_length  # InternVL3_5 supports up to 1024 tokens
        self.return_cls_only = policy_cfg.return_cls_only
        self.train_vision_model = not policy_cfg.freeze_vision_model
        self.tokenizer = AutoTokenizer.from_pretrained(policy_cfg.internvl_path, trust_remote_code=True, use_fast=False)
        self.model = AutoModel.from_pretrained(
            policy_cfg.internvl_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            use_flash_attn=True,
            low_cpu_mem_usage=True,
            _fast_init=False,
        ).to(self._device) 

        token_dim = self.model.language_model.model.embed_tokens.embedding_dim # 1024
        assert token_dim == policy_cfg.token_dim, 'Error: token dim'

        self.num_image_token = self.model.num_image_token # 256
        assert self.num_image_token == policy_cfg.num_image_token, 'Error: num_image_token'

        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

        if hasattr(self.model.language_model, 'model'):
            layers = self.model.language_model.model.layers
        else:
            layers = self.model.language_model.layers
        layers = layers[:14]

        if hasattr(self.model.language_model, 'model'):
            self.model.language_model.model.layers = torch.nn.ModuleList(layers)
        else:
            self.model.language_model.layers = torch.nn.ModuleList(layers)
        self.model.language_model.lm_head = torch.nn.Identity()
        
        if hasattr(self.model, "vision_model"):
            if hasattr(self.model.vision_model, "encoder"):
                self.model.vision_model.encoder.gradient_checkpointing = False
            if policy_cfg.freeze_vision_model:
                for param in self.model.vision_model.parameters():
                    param.requires_grad = False

        self.pre_processor = DataPreprocessor(self.image_size, None)
    
    def get_vl_embeddings(
        self,
        batch: dict[str, Tensor],
        return_cls_only: bool = False,
    ):
        rgb_images = batch["observation.images"]
        B, V, C, H, W = rgb_images.shape
        rgb_images = rgb_images.view(B*V, C, H, W)
        prompt_token_ids = batch["prompt_token_ids"].squeeze(1)
        prompt_attention_mask = batch['prompt_attention_mask'].squeeze(1)
        fused_embeds = self.model.extract_feature(rgb_images)  # [B*V, 256, 1024]

        inputs_embeds = self._prepare_and_fuse_embeddings(fused_embeds, prompt_token_ids)

        outputs = self.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=prompt_attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        fused_hidden = outputs.hidden_states[-1].to(dtype=torch.bfloat16)
        fused_hidden = fused_hidden[:, 0, :] if return_cls_only else fused_hidden
        
        
        return fused_hidden
    
    def get_pcd_embeddings(
        self, 
        batch: dict[str, Tensor]
    ):
        pass

        
    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        fused_hidden = self.get_vl_embeddings(batch, return_cls_only=self.return_cls_only) # [b, 1024, token_dim=1024]
        return fused_hidden
    
    def _prepare_and_fuse_embeddings(
        self,
        fused_embeds: Tensor,  # [B*V, num_patches, 1024]
        prompt_token_ids: Tensor, # [B, 1024]
    ) -> tuple[Tensor, Tensor]:
        
        print("fused_embeds", fused_embeds.shape)
        print("prompt_token_ids", prompt_token_ids.shape)
        
        input_embeds = self.model.language_model.get_input_embeddings()(prompt_token_ids).clone()  # [B, 1024, 1024]
        # 替换所有的 <IMG_CONTEXT> token embedding
        B_V, N, D = input_embeds.shape
        input_embeds = input_embeds.reshape(B_V * N, D)
        fused_embeds_flat = fused_embeds.view(-1, D)  # [B*V*num_patches, D]
        prompt_token_ids = prompt_token_ids.reshape(B_V * N)
        selected_img_token = (prompt_token_ids == self.img_context_token_id)    # [B*N,]
        
        num_img_tokens = selected_img_token.sum().item()  # 实际需要的IMG_CONTEXT token数
        num_features = fused_embeds_flat.shape[0]  # 提取的特征数
        
        print(f"[DEBUG] num_img_tokens={num_img_tokens}, num_features={num_features}, ratio={num_features/num_img_tokens:.2f}", flush=True)
        
        # 处理维度不匹配：截断或填充
        if num_features > num_img_tokens:
            # 特征太多，截断到需要的大小
            print(f"[WARNING] Truncating {num_features} features to {num_img_tokens} tokens", flush=True)
            fused_embeds_flat = fused_embeds_flat[:num_img_tokens]
        elif num_features < num_img_tokens:
            # 特征太少，重复使用最后一个特征填充
            print(f"[WARNING] Padding {num_features} features to {num_img_tokens} tokens", flush=True)
            pad_size = num_img_tokens - num_features
            fused_embeds_flat = torch.cat([
                fused_embeds_flat,
                fused_embeds_flat[-1:].repeat(pad_size, 1)
            ], dim=0)
        
        input_embeds[selected_img_token] = fused_embeds_flat
        input_embeds = input_embeds.reshape(B_V, N, D)

        return input_embeds