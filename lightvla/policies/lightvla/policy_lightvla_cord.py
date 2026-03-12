import copy
import torch
import os
from torch import Tensor
from diffusers.training_utils import EMAModel
from lightvla.policies.lightvla.model_lightvla_cord import LightVLANet
from lightvla.utils.utils import get_loss_fn
from accelerate import Accelerator
from pathlib import Path
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from lightvla.common.constants import TORCH_BIN_FILE, EMA_PTH_FILE, CHECKPOINTS_META_FILE
import logging
import json
from torch import nn

class LightVLAPolicy():
    def __init__(
            self,
            policy_cfg: LightVLAConfig,
        ):
        self.policy_cfg = policy_cfg
        net = LightVLANet(policy_cfg=policy_cfg)
        self.use_ema = policy_cfg.use_ema
        self.use_amp = policy_cfg.use_amp
        self.ema_interval = policy_cfg.ema_interval
        self.is_eval = policy_cfg.is_eval
        self.do_compile = policy_cfg.do_compile
        
        if self.do_compile and self.is_eval: # debug
            self.net = torch.compile(net)
        else:
            self.net = net

        self.ema = EMAModel(
            parameters=self.net.parameters(),
            power=0.9999)
        self.ema.to(device=policy_cfg.device)
        self.ema_net = copy.deepcopy(self.net)
        if policy_cfg.freeze_vision_model:
            for param in self.ema_net.internvlNet.model.vision_model.parameters():
                param.requires_grad = False
        
        self.num_inference_timesteps = policy_cfg.num_inference_timesteps
        self.repeated_diffusion_steps = self.policy_cfg.repeated_diffusion_steps

        self.loss_configs = policy_cfg.action_loss_config
        self.criterion_BCE = nn.BCEWithLogitsLoss()

        self.is_cord_decoder = policy_cfg.is_cord_decoder
        self.use_waist = policy_cfg.use_waist

    def get_optim_params(self) -> dict:
        decay, no_decay = [], []
        for n, p in self.net.named_parameters():
            if not p.requires_grad: 
                continue
            is_bias = n.endswith("bias") or ".bias" in n
            is_norm = (p.dim() == 1) or ("norm" in n.lower())
            # is_norm = any(kw in n for kw in [".norm.", ".bn.", ".ln.", "layer_norm", "batch_norm"])
            (no_decay if is_bias or is_norm else decay).append(p)

        return [{"params": decay, "weight_decay": self.policy_cfg.optimizer_weight_decay},
                {"params": no_decay, "weight_decay": 0.0}]

    def parameters(self):
        return self.net.parameters()
    

    def compute_loss(self, batch: dict[str, Tensor]):
        action_is_pad = batch['action_is_pad']
        action_is_pad_repeated = action_is_pad.repeat(self.repeated_diffusion_steps, 1, 1)
        task_end_label = batch['task_end_label']
        task_end_label_repeated = task_end_label.repeat(self.repeated_diffusion_steps)

        pred_action, target_velocity, pred_cond = self.net.forward(batch)
        if self.is_cord_decoder:
            recon_arm, recon_hand = pred_cond['recon_arm'], pred_cond['recon_hand']
            recon_arm_repeated = recon_arm.repeat(self.repeated_diffusion_steps, 1, 1)
            recon_hand_repeated = recon_hand.repeat(self.repeated_diffusion_steps, 1, 1)

        loss_func = get_loss_fn(self.loss_configs.loss_func)
        action_weight = self.loss_configs.weight

        action_loss = loss_func(pred_action, target_velocity, reduction="none") 
        action_loss = action_loss * action_is_pad_repeated
        action_loss = action_loss.mean()


        loss_task_percent_BCE = self.criterion_BCE(pred_cond['task_percent'].squeeze(), task_end_label_repeated)

        total_loss = action_loss * action_weight + 0.3 * loss_task_percent_BCE
        loss_tensor_dict = {'total_loss': total_loss,
                            'action_loss': action_loss,
                            'task_percent_loss': loss_task_percent_BCE}
        

        if self.is_cord_decoder:
            gt_hand_repeated = batch['observation.hand_state'].repeat(self.repeated_diffusion_steps, 1, 1) # (b, 1, 12)
            if self.use_waist:
                gt_arm_repeated = batch['observation.arm_waist_state'].repeat(self.repeated_diffusion_steps, 1, 1) # (b, 1, 14)
            else:
                gt_arm_repeated = batch['observation.arm_state'].repeat(self.repeated_diffusion_steps, 1, 1) # (b, 1, 14)

            # cord loss
            loss_hand = loss_func(recon_hand_repeated, gt_hand_repeated, reduction='mean')
            loss_arm = loss_func(recon_arm_repeated, gt_arm_repeated, reduction='mean')
            cord_loss =  loss_hand + loss_arm

            total_loss = action_loss * action_weight + 0.3 * loss_task_percent_BCE + 0.3 * cord_loss
        else:
            total_loss = action_loss * action_weight + 0.3 * loss_task_percent_BCE 

        loss_tensor_dict = {'total_loss': total_loss,
                            'action_loss': action_loss,
                            'task_percent_loss': loss_task_percent_BCE}
        if self.is_cord_decoder:
            loss_tensor_dict.update({'cord_loss': cord_loss})

        return total_loss, loss_tensor_dict
        
    def infer(self, batch:  dict[str, Tensor]) -> torch.Tensor:
        if self.policy_cfg.use_ema:
            pred_action, pred_cond = self.ema_net.infer(batch)
        else:
            pred_action, pred_cond = self.net.infer(batch)
    
        return pred_action, pred_cond
    
    def save_pretrained_with_deepspeed(self, acc: Accelerator, save_directory: str| Path, client_state: dict):
        save_directory = Path(save_directory)
        checkpoint_dir = save_directory.parent
        tag = save_directory.name

        # save main model
        self.net.save_checkpoint(checkpoint_dir, tag=tag, client_state=client_state)

        # save ema model
        if acc.is_main_process:
            if self.use_ema:
                ema_model_path = str(save_directory / EMA_PTH_FILE)
                self.ema.copy_to(self.ema_net.parameters())
                ema_unwrapped = acc.unwrap_model(self.ema_net)
                ema_state = ema_unwrapped._orig_mod if hasattr(ema_unwrapped, '_orig_mod') else ema_unwrapped
                acc.save(ema_state.state_dict(), ema_model_path)
                logging.info(f"Saved EMA weights to {ema_model_path}")

            if self.policy_cfg is not None:
                self.policy_cfg.save_pretrained(save_directory)

            checkpoint_meta_path = save_directory / CHECKPOINTS_META_FILE
            checkpoint_meta = {
                "type": "ds_model",
                "version": 0.0,
                "checkpoints": "mp_rank_00_model_states.pt",
                "ema_checkpoints": f"{EMA_PTH_FILE}",
                "note": f"Full model weights available in any mp_rank_XX file under ZeRO Stage 2. EMA weights in {EMA_PTH_FILE}."
            }
            with open(checkpoint_meta_path, "w") as f:
                json.dump(checkpoint_meta, f, indent=2)
            logging.info(f"[Rank {acc.process_index}] Saved checkpoint to {save_directory}")

    def load_pretrained_with_torch(self, pretrained_name_or_path: str | Path):
        model_id = str(pretrained_name_or_path)

        all_missing_keys = []
        all_unexpected_keys = []

        if os.path.isdir(model_id):
            logging.info("Loading weights from local directory")
            
            model_target = self.net._orig_mod if hasattr(self.net, '_orig_mod') else self.net
            ema_model_target = self.ema_net._orig_mod if hasattr(self.ema_net, '_orig_mod') else self.ema_net

            model_file = os.path.join(model_id, TORCH_BIN_FILE)
            model_ckpt = torch.load(model_file, map_location='cpu', weights_only=True)
            missing_keys, unexpected_keys = model_target.load_state_dict(model_ckpt)
            all_missing_keys.extend(missing_keys)
            all_unexpected_keys.extend(unexpected_keys)

            if self.use_ema:
                logging.info('using ema model')
                ema_model_file = os.path.join(model_id, EMA_PTH_FILE)
                ema_model_ckpt = torch.load(ema_model_file, map_location='cpu', weights_only=True)
                ema_missing_keys, ema_unexpected_keys = ema_model_target.load_state_dict(ema_model_ckpt)
                all_missing_keys.extend(ema_missing_keys)
                all_unexpected_keys.extend(ema_unexpected_keys)
                
            logging.info(
                f'load from {model_id}\n'
                f'missing: {all_missing_keys}\n'
                f'unexpected: {all_unexpected_keys}'
            )
        else:
            logging.info(model_id, 'does not exist. Initialize new checkpoint')

    def update_ema(self):
        self.ema.step(self.parameters())

    @property
    def device(self):
        return next(self.parameters()).device