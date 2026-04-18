import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import torch.nn as nn
from accelerate import Accelerator
from lightvla.policies.lightvla.internvl3.InternVL3_5Net_3d import InternVL3_5Net_3d
from lightvla.policies.lightvla.action_head.flow_matching_base import FlowmatchingActionHead
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from torch import Tensor
from contextlib import nullcontext

class LightVLANet(nn.Module):
    def __init__(self, policy_cfg: LightVLAConfig):
        super().__init__() 
        self.policy_cfg = policy_cfg
        self._device = policy_cfg.device
        self.return_cls_only = policy_cfg.return_cls_only
        self.internvlNet = InternVL3_5Net_3d(policy_cfg=policy_cfg).to(self._device)
        self.action_head = FlowmatchingActionHead(policy_cfg).to(self._device)

        self.repeated_diffusion_steps = self.policy_cfg.repeated_diffusion_steps
    
    def forward(self, batch: dict[str, Tensor]):
        action_gt = batch['action']  
        puppet_state = batch["observation.puppet_state"]
        device = action_gt.device
        # Step 1: InternVL input format
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16) if self.policy_cfg.use_amp else nullcontext():
            fused_hidden = self.internvlNet.forward(batch)

        # Step 2: Action Expert Forward
        with torch.autocast(device_type=device.type, dtype=torch.float32):
            actions_gt_repeated = action_gt.repeat(self.repeated_diffusion_steps, 1, 1)
            fused_hidden_repeated = fused_hidden.repeat(self.repeated_diffusion_steps, 1, 1)
            puppet_state_repeated = puppet_state.repeat(self.repeated_diffusion_steps, 1, 1)

            pred_action, target_velocity, pred_cond = self.action_head.forward(fused_hidden_repeated, actions_gt_repeated, puppet_state_repeated)

        return pred_action, target_velocity, pred_cond
    
    def infer(self, batch:  dict[str, Tensor]) -> torch.Tensor:
        puppet_state = batch["observation.puppet_state"]
        # Step 1: InternVL input format
        with torch.autocast("cuda", dtype=torch.bfloat16) if self.policy_cfg.use_amp else nullcontext():
            fused_hidden = self.internvlNet.forward(batch)
        # Step 2: Action Expert Forward
        with torch.autocast("cuda", dtype=torch.float32):
            pred_action, pred_cond = self.action_head.predict_action(fused_hidden, puppet_state)

        return pred_action, pred_cond
    
    
    def _freeze_module(self, module: nn.Module, name: str):
        for p in module.parameters():
            p.requires_grad = False

    def set_finetune_flags(self, acc: Accelerator):
        if not self.policy_cfg.is_finetune_vlm:
            self._freeze_module(self.internvlNet, "VLM (InternVL3_5)")
        else:
            acc.print("Finetuning VLM (InternVL3_5)...")

        if not self.policy_cfg.is_finetune_action_head:
            self._freeze_module(self.action_head, "Action Head")
        else:
            acc.print("Finetuning Action Head...")
