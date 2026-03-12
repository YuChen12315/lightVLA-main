import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
import torch.nn as nn
from accelerate import Accelerator
from lightvla.policies.lightvla.internvl3.InternVL3_5Net_base import InternVL3_5Net
from lightvla.policies.lightvla.action_head.flow_matching_cord import FlowmatchingActionHead
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from lightvla.policies.lightvla.cord_net.cord_AE import Cord_AE
from torch import Tensor
from contextlib import nullcontext

class LightVLANet(nn.Module):
    def __init__(self, policy_cfg: LightVLAConfig):
        super().__init__() 
        self.policy_cfg = policy_cfg
        self._device = torch.device(policy_cfg.device)
        self.return_cls_only = policy_cfg.return_cls_only
        self.internvlNet = InternVL3_5Net(policy_cfg=policy_cfg).to(self._device)
        self.action_head = FlowmatchingActionHead(policy_cfg).to(self._device)
        self.cord_net = Cord_AE(policy_cfg, policy_cfg.use_waist).to(self._device)

        
    
    def forward(self, batch: dict[str, Tensor]):
        # Step 1: InternVL input format
        with torch.autocast(device_type=self._device.type, dtype=torch.bfloat16) if self.policy_cfg.use_amp else nullcontext():
            batch['fused_hidden'] = self.internvlNet.forward(batch)

        # Step 2: Action Expert Forward
        with torch.autocast(device_type=self._device.type, dtype=torch.float32):
            recon_hand, recon_arm, batch['pred_hand_embedding'], batch['pred_arm_embedding'] = self.cord_net.forward(batch)
            pred_action, target_velocity, pred_cond = self.action_head.forward(batch)
            pred_cond['recon_hand'] = recon_hand
            pred_cond['recon_arm'] = recon_arm

        return pred_action, target_velocity, pred_cond
    
    def infer(self, batch:  dict[str, Tensor]) -> torch.Tensor:
        # Step 1: InternVL input format
        with torch.autocast(device_type=self._device.type, dtype=torch.bfloat16) if self.policy_cfg.use_amp else nullcontext():
            batch['fused_hidden'] = self.internvlNet.forward(batch)
        # Step 2: Action Expert Forward
        with torch.autocast(device_type=self._device.type, dtype=torch.float32):
            recon_hand, recon_arm, batch['pred_hand_embedding'], batch['pred_arm_embedding'] = self.cord_net.forward(batch)
            pred_action, pred_cond = self.action_head.predict_action(batch)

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
