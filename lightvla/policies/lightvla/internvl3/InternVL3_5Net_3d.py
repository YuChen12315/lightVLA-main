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

        original_config = {
            'num_image_token': self.model.num_image_token,
            'token_dim': self.model.language_model.model.embed_tokens.embedding_dim,
            'img_context_token_id': self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        }
        
        #  删除旧的视觉编码器
        if hasattr(self.model, "vision_model"):
            print(f"Removing old vision model: {type(self.model.vision_model).__name__}")
            # 彻底删除
            delattr(self.model, "vision_model")
            # 清理内存
            gc.collect()
            torch.cuda.empty_cache()
            # 标记为已删除
            self.model.vision_model = None
            
            print("Old vision model removed successfully")
              
        self.model.visionbackbone = Backbone2D.init(policy_cfg.backbone_2d_config)
        self.projector = FusedMLPProjector(self.model.visionbackbone.image_feature_dim, original_config["token_dim"])
        self.pre_processor = DataPreprocessor(self.model.image_size, self.model.visionbackbone.image_transform)

    def get_proj_feat_2d(self, images: torch.FloatTensor, depths: Optional[torch.Tensor] = None, transformed_pc: Optional[torch.Tensor] = None) -> torch.FloatTensor:
        with torch.set_grad_enabled(self.train_backbone_2d):
            feat_2d = self.model.visionbackbone(images, depths=depths, transformed_pc=transformed_pc)
        proj_feat_2d = self.projector(feat_2d)
        return proj_feat_2d
    
    def get_vl_embeddings(
        self,
        batch: dict[str, Tensor],
        return_cls_only: bool = False,
    ):
        rgb_images = batch["observation.images"]
        depth_images = batch["observation.depth"]
        transformed_pc = None
        B, V, C, H, W = rgb_images.shape
        rgb_images = rgb_images.view(B*V, C, H, W)
        prompt_token_ids = batch["prompt_token_ids"].squeeze(1)
        prompt_attention_mask = batch['prompt_attention_mask'].squeeze(1)

        raw_data = {"images": rgb_images, 
                    "depth": depth_images}
        rgb_images, depth_images, transformed_pc = self.pre_processor.transform(raw_data)
        fused_embeds = self.get_proj_feat_2d(rgb_images, depth_images, transformed_pc)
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
    
    
    
    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        fused_hidden = self.get_vl_embeddings(batch, return_cls_only=self.return_cls_only) # [b, 1024, token_dim=1024]
        return fused_hidden
    
    
    def _prepare_and_fuse_embeddings(
        self,
        fused_embeds: Tensor,  # [B*V, 256, 1024]
        prompt_token_ids: Tensor, # [B, 1024]
    ) -> tuple[Tensor, Tensor]:
        
        input_embeds = self.model.language_model.get_input_embeddings()(prompt_token_ids).clone()  # [B, 1024, 1024]
        # 替换所有的 <IMG_CONTEXT> token embedding
        B_V, N, D = input_embeds.shape
        input_embeds = input_embeds.reshape(B_V * N, D)
        fused_embeds_flat = fused_embeds.view(-1, D)  # [B*V*256, D]
        prompt_token_ids = prompt_token_ids.reshape(B_V * N)
        selected_img_token = (prompt_token_ids == self.img_context_token_id)    # [B, 1024]
        
        input_embeds[selected_img_token] = input_embeds[selected_img_token] * 0.0 + fused_embeds_flat 
        input_embeds = input_embeds.reshape(B_V, N, D)

        return input_embeds