from accelerate import Accelerator
from pathlib import Path
import logging
from deepspeed import DeepSpeedEngine
from lightvla.policies.lightvla.model_lightvla_base import LightVLANet
from lightvla.policies.lightvla.policy_lightvla_base import LightVLAPolicy
from lightvla.configs.train_pipeline_config import TrainPipelineConfig
from torch import Tensor
import shutil
import json
import os
from lightvla.common.constants import TORCH_BIN_FILE, CHECKPOINTS_DIR, EMA_PTH_FILE
from pathlib import Path
import torch

def load_pretrained_with_deepspeed(acc: Accelerator, policy: LightVLAPolicy, pretrained_name_or_path: str | Path, tag: str="step_best", 
                                    load_optimizer_states: bool = True, init_from_pretrained: bool = False):
    
    try:
        load_path, client_state = policy.net.load_checkpoint(
            pretrained_name_or_path,
            tag=tag,
            load_module_strict=True,
            load_optimizer_states=load_optimizer_states and not init_from_pretrained,
            load_lr_scheduler_states=load_optimizer_states and not init_from_pretrained
        )
        if policy.use_ema:
            ema_model_file = os.path.join(Path(pretrained_name_or_path)/tag, EMA_PTH_FILE)
            ema_model_ckpt = torch.load(ema_model_file, map_location='cpu', weights_only=True)
            ema_missing_keys, ema_unexpected_keys = policy.ema_net.load_state_dict(ema_model_ckpt)
        if acc.is_main_process:
            logging.info(f"Loaded DeepSpeed checkpoint from {pretrained_name_or_path}/{tag} (including optimizer states)")
        return client_state
        
    except Exception as e:
        if acc.is_main_process:
            logging.warning(f"World size mismatch detected: {str(e)}")
            logging.warning("Attempting to load only model weights (skipping optimizer states)...")
        try:
            load_path, client_state = policy.net.load_checkpoint(
                pretrained_name_or_path,
                tag=tag,
                load_module_strict=True,
                load_optimizer_states=False,
                load_lr_scheduler_states=False
            )
            if acc.is_main_process:
                logging.info(f"Loaded DeepSpeed checkpoint from {pretrained_name_or_path}/{tag} (model weights only)")
            return client_state
            
        except Exception as e2:
            if acc.is_main_process:
                logging.error(f"Failed to load checkpoint even without optimizer states: {str(e2)}")
            raise RuntimeError(f"Failed to load DeepSpeed checkpoint from {pretrained_name_or_path} with tag {tag}: {str(e2)}")


def save_pretrained_with_deepspeed(
        acc: Accelerator,
        output_dir: Path,
        step: int | str,
        epoch: int,
        train_cfg: TrainPipelineConfig,
        policy_engine: DeepSpeedEngine | LightVLANet,
        loss: float | Tensor,
        ):

    tag = f"step_{step}"
    stage_id = train_cfg.stage_id
    if stage_id not in [1, 2, 3]:
        raise ValueError(f'Error stage_id, got stageid == {stage_id}')
    checkpoint_dir = Path(output_dir) / f'stage_{stage_id}' / CHECKPOINTS_DIR
    
    pretrained_dir = checkpoint_dir / tag

    if acc.is_main_process and pretrained_dir.exists():
        logging.warning(f"Checkpoint directory {pretrained_dir} exists. Removing before overwrite.")
        shutil.rmtree(pretrained_dir)

    acc.wait_for_everyone()

    client_state = {
        "epoch": epoch,
        "step": step,
        "minimal_loss": loss if isinstance(loss, float) else loss.item(),
    } if acc.is_main_process else {} 

    policy_engine.save_checkpoint(checkpoint_dir, tag=tag, client_state=client_state)
    
    if acc.is_main_process:
        if train_cfg is not None:
            train_cfg.save_pretrained(pretrained_dir)
        if policy_engine.policy_cfg is not None:
            policy_engine.policy_cfg.save_pretrained(pretrained_dir)
                
        checkpoint_meta_path = pretrained_dir / "checkpoint_meta.json"
        checkpoint_meta = {
            "type": "ds_model",
            "version": 0.0,
            "checkpoints": "mp_rank_00_model_states.pt",
            "inference_checkpoint": "mp_rank_00_model_states.pt",  
            "note": "Full model weights available in any mp_rank_XX file under ZeRO Stage 2."
        }
        with open(checkpoint_meta_path, "w") as f:
            json.dump(checkpoint_meta, f, indent=2)
        logging.info(f"[Rank {acc.process_index}] Saved checkpoint to {pretrained_dir}")


def save_pretrained_with_deepspeed_v2(
        acc: Accelerator,
        output_dir: Path,
        step: int | str,
        epoch: int,
        train_cfg: TrainPipelineConfig,
        policy: LightVLAPolicy,
        loss: float | Tensor,
        ):
        tag = f"step_{step}"
        stage_id = train_cfg.stage_id
        if stage_id not in [1, 2, 3]:
            raise ValueError(f'Error stage_id, got stageid == {stage_id}')
        checkpoint_dir = Path(output_dir) / f'stage_{stage_id}' / CHECKPOINTS_DIR
        
        pretrained_dir = checkpoint_dir / tag

        if acc.is_main_process and pretrained_dir.exists():
            logging.warning(f"Checkpoint directory {pretrained_dir} exists. Removing before overwrite.")
            shutil.rmtree(pretrained_dir)
        acc.wait_for_everyone()
        client_state = {
            "epoch": epoch,
            "step": step,
            "minimal_loss": loss if isinstance(loss, float) else loss.item(),
        } if acc.is_main_process else {} 

        policy.save_pretrained_with_deepspeed(acc, save_directory=pretrained_dir, client_state=client_state)
        
        if acc.is_main_process:
            if train_cfg is not None:
                train_cfg.save_pretrained(pretrained_dir)
            

def load_pretrained_with_torch(pretrained_name_or_path: str | Path, policy: LightVLANet):
        model_id = str(pretrained_name_or_path)
        model_target = policy._orig_mod if hasattr(policy, '_orig_mod') else policy

        if os.path.isdir(model_id):
            logging.info("Loading weights from local directory")
            model_file = os.path.join(model_id, TORCH_BIN_FILE)
            ckpt = torch.load(model_file, map_location='cpu', weights_only=True)

            missing_keys, unexpected_keys = model_target.load_state_dict(ckpt)
                
            logging.info('load ', model_file, '\nmissing ', missing_keys, '\nunexpected ', unexpected_keys)
        else:
            logging.warning(model_file, 'does not exist. Initialize new checkpoint')