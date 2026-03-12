from torch import nn
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig

from lightvla.policies.lightvla.cord_net.cordTransformer import Transformer
from torch import Tensor
import torch
import torch.nn.functional as F
from lightvla.utils.utils import create_sinusoidal_pos_embedding, get_activation_nn

class Cord_AE(nn.Module):
    def __init__(self, config: LightVLAConfig, use_waist: bool):
        super().__init__()
        self.config = config
        self.use_waist = use_waist

        # ========== Encoder Projections ==========
        if use_waist:
            self.arm_input_proj = nn.Linear(
                config.arm_state_feature.shape[0] + config.waist_state_feature.shape[0],
                config.dim_model
            )
        else:
            self.arm_input_proj = nn.Linear(
                config.arm_state_feature.shape[0],
                config.dim_model
            )

        self.hand_input_proj = nn.Linear(
            config.hand_state_feature.shape[0],
            config.dim_model
        )

        
        # ========== Transformer Attention ==========
        self.attn_hand = Transformer(config)
        self.attn_arm = Transformer(config)

        self.obs_attention = nn.Linear(config.token_dim, 1)
        self.fc_obs_proj = nn.Linear(config.token_dim, config.dim_model)

        # ========== Sinusoidal Positional Embedding ==========
        self.register_buffer("hand_encoder_pos_enc", create_sinusoidal_pos_embedding(1, config.dim_model).unsqueeze(0))
        self.register_buffer("hand_decoder_pos_enc", create_sinusoidal_pos_embedding(1, config.dim_model).unsqueeze(0))
        self.register_buffer("arm_encoder_pos_enc", create_sinusoidal_pos_embedding(1, config.dim_model).unsqueeze(0))
        self.register_buffer("arm_decoder_pos_enc", create_sinusoidal_pos_embedding(1, config.dim_model).unsqueeze(0))

        # ========== Decoder ==========
        def build_decoder(output_dim):
            dims = config.decoder_layer_dims
            layers = [nn.Linear(config.decoder_input_dim, dims[0]), get_activation_nn(config.decoder_activation)]
            for i in range(len(dims)):
                if i == len(dims) - 1:
                    layers.append(nn.Linear(dims[i], output_dim))
                else:
                    layers.append(nn.Linear(dims[i], dims[i+1]))
                    layers.append(get_activation_nn(config.decoder_activation))
            return nn.Sequential(*layers)

        if use_waist:
            self.arm_decoder = build_decoder(config.arm_dim + config.waist_dim)
        else:
            self.arm_decoder = build_decoder(config.arm_dim)
        self.hand_decoder = build_decoder(config.hand_dim)

    def forward(self, batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # ========== Encode ==========
        hand_proj = self.hand_input_proj(batch['observation.hand_state']) # (b, 1, 12) -> (b, 1, 64)
        if self.use_waist:
            arm_proj = self.arm_input_proj(batch['observation.arm_waist_state']) # (b, 1, 15) -> (b, 1, 64)
        else:
            arm_proj = self.arm_input_proj(batch['observation.arm_state']) # (b, 1, 14) -> (b, 1, 64)

        # ======= incorporating vlm-embed with weight pooling=========
        fused_hidden = batch['fused_hidden'] # [b, s, 768]
        # obs_agg = torch.mean(fused_hidden, dim=1, keepdim=True)
        attn_weights = torch.softmax(self.obs_attention(fused_hidden), dim=1)  # [B, s, 1]
        obs_agg = (fused_hidden * attn_weights).sum(dim=1, keepdim=True)  # [b, 768]
        
        obs_embedding = self.fc_obs_proj(obs_agg.detach())  # (b, 1, 64)

        # ========== Attention ==========
        hand_encoder_pos_enc = self.hand_encoder_pos_enc.detach().permute(1, 0, 2)
        hand_decoder_pos_enc = self.hand_decoder_pos_enc.detach().permute(1, 0, 2)

        attn_hand_output = self.attn_hand(
            src=hand_proj.permute(1, 0, 2), # (1, b, 64)
            tgt=arm_proj.permute(1, 0, 2) + obs_embedding.permute(1, 0, 2), # (1, b, 64)
            src_pos_embed=hand_encoder_pos_enc,
            tgt_encoder_pos_embed=None,
            tgt_decoder_pos_embed=hand_decoder_pos_enc
        )
        hand_embedding = attn_hand_output["src_embedding"].permute(1, 0, 2) # (b, 1, 64)

        arm_encoder_pos_enc = self.arm_encoder_pos_enc.detach().permute(1, 0, 2)
        arm_decoder_pos_enc = self.arm_decoder_pos_enc.detach().permute(1, 0, 2)
        attn_arm_output = self.attn_arm(
            src=arm_proj.permute(1, 0, 2),
            tgt=hand_proj.permute(1, 0, 2) + obs_embedding.permute(1, 0, 2),
            src_pos_embed=arm_encoder_pos_enc,
            tgt_encoder_pos_embed=None,
            tgt_decoder_pos_embed=arm_decoder_pos_enc
        )
        arm_embedding = attn_arm_output["src_embedding"].permute(1, 0, 2) # (b, 1, 64)

        # ========== Combine Embedding ==========
        pred_hand_embedding = hand_embedding + hand_proj
        pred_arm_embedding = arm_embedding + arm_proj

        recon_arm = self.arm_decoder(hand_embedding) # (b, 1, 14)
        recon_hand = self.hand_decoder(arm_embedding) # (b, 1, 12)

        return recon_hand, recon_arm, pred_hand_embedding, pred_arm_embedding

    def compute_recon_loss(self, recon_hand, recon_arm, gt_hand, gt_arm):
        loss_hand = F.mse_loss(recon_hand, gt_hand, reduction='mean')
        loss_arm = F.mse_loss(recon_arm, gt_arm, reduction='mean')
        return loss_hand + loss_arm