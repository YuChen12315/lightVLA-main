import torch
import torch.nn.functional as F
from torch import nn


class FusedMLPProjector(nn.Module):
    def __init__(self, fused_vision_dim: int, llm_dim: int, target_num_tokens: int = 512) -> None:
        super().__init__()
        self.initial_projection_dim = fused_vision_dim * 4
        self.target_num_tokens = target_num_tokens  # 目标输出特征数
        self.llm_dim = llm_dim
        self.projector = nn.Sequential(
            nn.Linear(fused_vision_dim, self.initial_projection_dim, bias=True),
            nn.GELU(),
            nn.Linear(self.initial_projection_dim, llm_dim, bias=True),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim, bias=True),
        )

    def forward(self, fused_img_patches: torch.Tensor) -> torch.Tensor:
        # fused_img_patches shape: [B*V, N_patches, fused_vision_dim]
        batch_size, num_patches, _ = fused_img_patches.shape
        
        # 通过 projector 将特征投影到 llm_dim
        projected = self.projector(fused_img_patches)  # [B*V, N_patches, llm_dim]
        
        # 自适应 pooling 到固定的 target_num_tokens
        if num_patches != self.target_num_tokens:
            
            # Transpose 为 [B*V, llm_dim, N_patches] 以便使用 adaptive_avg_pool1d
            projected = projected.transpose(1, 2)
            
            # 进行自适应平均池化
            # adaptive_avg_pool1d(input, output_size) 会自动调整池化核大小
            projected = F.adaptive_avg_pool1d(projected, self.target_num_tokens)
            
            # Transpose 回 [B*V, target_num_tokens, llm_dim]
            projected = projected.transpose(1, 2)
        
        return projected  # [B*V, target_num_tokens, llm_dim]

