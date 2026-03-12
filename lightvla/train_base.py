import torch
from tqdm import tqdm
import torch.nn.functional as F
from accelerate import Accelerator, DistributedType
from lightvla.datasets.DataPrefetcher_lightvla import DataPrefetcher
from lightvla.policies.lightvla.policy_lightvla_base import LightVLAPolicy
from lightvla.configs.train_pipeline_config import TrainPipelineConfig
from pathlib import Path
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
import logging
from lightvla.common.utils.logging_utils import MetricsTracker
from contextlib import nullcontext
from typing import Any
from lightvla.common.utils.wandb_utils import WandBLogger
import time
from torch import Tensor
from lightvla.policies.lightvla.factory import save_pretrained_with_deepspeed_v2


def denormalize_action(action: Tensor, action_stats: dict, embodiment_ids: Tensor, norm_type='min_max') -> Tensor:
        if norm_type == 'min_max':
            action_min = action_stats['action_min'][embodiment_ids].unsqueeze(1).to(action.dtype)
            action_max = action_stats['action_max'][embodiment_ids].unsqueeze(1).to(action.dtype)
            action = (action + 1.) / 2.
            action = action * (action_max - action_min) + action_min
            return action # (100, 30)
        else:
            return action# (100, 30)

def validate_periodic_ckpt(
    val_prefetcher: DataPrefetcher,
    policy: LightVLAPolicy,
    acc: Accelerator,
    step: int,
    val_loss_dict: dict[str, Tensor],
    action_stats: dict[str, Tensor],
) -> dict:
    device = acc.device
    val_dataset_len = len(val_prefetcher.loader.dataset) # total val samples (global, same on all ranks)
    val_dataset_len_epochs = len(val_prefetcher.loader) #  number of val batches for this rank (local)

    val_total_loss, val_l1_total_loss = torch.tensor(0., device=device), torch.tensor(0., device=device)
    # val_min_loss, val_l1_min_loss = val_loss_dict['val_min_loss'], val_loss_dict['val_l1_min_loss']
    
    with tqdm(total=val_dataset_len_epochs * acc.num_processes, desc=f'Validation at Step {step}', disable=not acc.is_main_process, postfix={'avg_loss': 0.0}) as pbar:
        while True:
            val_batch, _ = val_prefetcher.next()
            if val_batch is None:
                break
            policy.net.eval()
            if policy.use_ema:
                policy.ema_net.eval()

            with torch.no_grad():
                total_loss, loss_tensor_dict = policy.compute_loss(val_batch)
                val_total_loss += total_loss

                # Calculate action L1 Loss
                action_gt = val_batch["action"]
                embodiment_ids = val_batch["embodiment_id"]
                action_gt = denormalize_action(action=action_gt, action_stats=action_stats, embodiment_ids=embodiment_ids)
                val_bs = action_gt.shape[0]

                val_pred_action, pred_cond = policy.infer(val_batch)
                val_pred_action = val_pred_action.view(action_gt.shape)
                val_pred_action = denormalize_action(action=val_pred_action, action_stats=action_stats, embodiment_ids=embodiment_ids)

                l1_loss = F.l1_loss(val_pred_action, action_gt, reduction='mean')
                val_l1_total_loss += l1_loss

            if acc.is_main_process:
                # Update the progress bar and the average loss
                pbar.update(acc.num_processes)
                pbar.set_postfix({'avg_l1_loss': (val_l1_total_loss.item() / pbar.n)})

    val_total_loss_reduced = acc.reduce(val_total_loss.sum(), reduction="sum")
    val_avg_loss = val_total_loss_reduced * val_bs / val_dataset_len

    val_l1_total_loss_reduced = acc.reduce(val_l1_total_loss.sum(), reduction="sum")
    val_avg_l1_loss = val_l1_total_loss_reduced * val_bs / val_dataset_len

    output_dict = {'val_noise_mse_loss': val_avg_loss,
                   'val_action_L1_loss': val_avg_l1_loss}


    gathered_output_dict = {
        key: acc.gather_for_metrics(output_dict[key]).mean().item()
        for key in output_dict
    }

    if acc.is_main_process:
        current_mse = gathered_output_dict['val_noise_mse_loss']
        current_l1 = gathered_output_dict['val_action_L1_loss']

        print(f'average val noise MSE loss: {current_mse:.5f}')
        if current_mse < val_loss_dict['val_min_loss']:
            val_loss_dict['val_min_loss'] = current_mse  

        print(f'average val action L1 loss: {current_l1:.5f}')
        if current_l1 < val_loss_dict['val_l1_min_loss']:
            val_loss_dict['val_l1_min_loss'] = current_l1

    return gathered_output_dict

def update_policy_batch(
        acc: Accelerator,
        train_tracker: MetricsTracker,
        batch_idx: int,
        train_batch: Any,
        policy: LightVLAPolicy,
        optimizer: Optimizer,
        grad_clip_norm: float,
) -> MetricsTracker:
    start_time = time.perf_counter()

    # per batch
    with acc.accumulate(policy.net):
        policy.net.train()

        
        total_loss, loss_tensor_dict = policy.compute_loss(batch=train_batch)
            
        # === Backward and optimizer step ===
        optimizer.zero_grad()

        acc.backward(total_loss)
        # === Clip grad norm ===
        if acc.sync_gradients:
            grad_norm_before = acc.clip_grad_norm_(policy.parameters(), grad_clip_norm)
        else:
            grad_norm_before = None
        
        optimizer.step()
        if policy.use_ema and batch_idx % policy.ema_interval == 0:
            policy.update_ema()

    if acc.sync_gradients:
        # Gather losses and grad_norm from all processes
        gathered_losses = {
            key: acc.gather_for_metrics(loss_tensor_dict[key]).mean().item()
            for key in loss_tensor_dict
        }
        gathered_grad_norm = acc.gather_for_metrics(grad_norm_before).mean().item() if grad_norm_before is not None else 0.0

        if acc.is_main_process:
            train_tracker.total_loss = gathered_losses['total_loss']
            train_tracker.action_loss = gathered_losses['action_loss']
            train_tracker.task_percent_loss = gathered_losses['task_percent_loss']
            if 'cord_loss' in gathered_losses:
                train_tracker.cord_loss = gathered_losses['cord_loss']
            train_tracker.grad_norm = gathered_grad_norm
            train_tracker.lr = optimizer.param_groups[0]["lr"]
            train_tracker.update_s = time.perf_counter() - start_time

    return train_tracker

def train(
    acc: Accelerator, 
    train_cfg: TrainPipelineConfig,
    train_prefetcher: DataPrefetcher,
    val_prefetcher: DataPrefetcher,
    policy: LightVLAPolicy, 
    optimizer: Optimizer, 
    lr_scheduler: LRScheduler,
    wandb_logger: WandBLogger | None,
    train_tracker: MetricsTracker,
    init_step: int,
    minimal_loss: float = float("inf")
):
    train_dataset_len = len(train_prefetcher.loader.dataset)
    action_stats=train_prefetcher.loader.dataset.action_stats

    for key in action_stats:
        action_stats[key] = action_stats[key].to(acc.device)
    
    # val and train data share same norm_stats calculated from train data

    val_metric = None
    val_loss_dict = {
        'val_min_loss': float('inf'),
        'val_l1_min_loss': float('inf')
    }

    step = init_step

    while step < train_cfg.num_training_steps:
        # validate the policy
        if step != init_step:
            acc.print('Start Validation')
            # acc.free_memory() # Conflict with Deepspeed

            val_metric = validate_periodic_ckpt(val_prefetcher=val_prefetcher,
                                                policy=policy,
                                                acc=acc,
                                                step=step,
                                                val_loss_dict=val_loss_dict,
                                                action_stats=action_stats,
                                                )


        batch_idx = 0 # local count in each epoch
        acc.print('Loading First Train Batch!')
        train_batch, train_tracker.dataloading_s = train_prefetcher.next()
        acc.print('Finished Loading First Batch, Start Training...')

        while train_batch is not None and step < train_cfg.num_training_steps:
            train_tracker = update_policy_batch(
                acc=acc,
                train_tracker=train_tracker,
                batch_idx=batch_idx,
                train_batch=train_batch,
                policy=policy,
                optimizer=optimizer,
                grad_clip_norm=train_cfg.optimizer.grad_clip_norm
            )
            
            batch_idx += 1
            step += 1
            train_tracker.step()
            is_log_step = train_cfg.log_freq > 0 and step % train_cfg.log_freq == 0
            
            epoch = train_tracker.epochs * acc.num_processes
            if is_log_step:
                if acc.is_main_process:
                    num_batch_trained = batch_idx * train_cfg.bs_per_gpu_train * acc.num_processes
                    text = '\nTrain Progress: {:.1f}%, Train Step: {:d}, Train Epoch: {:.2f} [{}/{} ({:.0f}%)]'.format(
                    100. * step / train_cfg.num_training_steps,
                    step,
                    epoch, 
                    num_batch_trained, 
                    train_dataset_len, 
                    100. * num_batch_trained / train_dataset_len, 
                )
                    logging.info(text + ' ' + str(train_tracker.acc__str__(acc.num_processes)))
                if wandb_logger:
                    wandb_log_dict = train_tracker.acc_to_dict(acc.num_processes)
                    if val_metric is not None:
                        wandb_log_dict.update(val_metric)
                    wandb_logger.log_dict(wandb_log_dict, step)
                train_tracker.reset_averages()

            # === Save best checkpoint ===
            total_loss = train_tracker.total_loss.val
            if acc.is_main_process:
                is_minimal = total_loss < minimal_loss
                if is_minimal:
                    minimal_loss = total_loss
                is_minimal_tensor = torch.tensor(int(is_minimal), device=acc.device)
            else:
                is_minimal_tensor = torch.tensor(0, device=acc.device)

            if acc.distributed_type != DistributedType.NO:
                torch.distributed.broadcast(is_minimal_tensor, src=0) #TODO
            
            if is_minimal_tensor.item() == 1 and step > 500:
                save_pretrained_with_deepspeed_v2(acc=acc, output_dir=train_cfg.output_dir, step='best', epoch=epoch,
                    train_cfg=train_cfg, policy=policy, loss=total_loss)
                if acc.is_main_process:
                    logging.info(f"Saved best checkpoint at step {step}")

            
            # save periodic checkpoint
            is_saving_step = step % train_cfg.save_freq == 0 or step == train_cfg.num_training_steps
            if is_saving_step:
                # === Save periodic epoch checkpoint ===
                save_pretrained_with_deepspeed_v2(acc=acc, output_dir=train_cfg.output_dir, step=step, epoch=epoch,
                train_cfg=train_cfg, policy=policy, loss=train_tracker.total_loss.val)

            train_batch, train_tracker.dataloading_s = train_prefetcher.next()

            lr_scheduler.step()
    