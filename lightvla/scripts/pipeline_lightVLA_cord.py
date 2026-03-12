import torch
import os, sys
from termcolor import colored
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import DeepSpeedPlugin
from accelerate.utils import DistributedDataParallelKwargs
from lightvla.datasets.DataPrefetcher_lightvla import DataPrefetcher
from lightvla.train_base import train
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from pprint import pformat
import argparse 
import logging
from lightvla.configs.train_pipeline_config import TrainPipelineConfig
from lightvla.common.optim.factory import make_optimizer, make_scheduler
from lightvla.common.utils.logging_utils import AverageMeter, MetricsTracker
from lightvla.datasets.lerobot_dataloader_new import Lerobot2VLADataset, load_data
from lightvla.utils.utils import init_hydra_config
from lightvla.common.utils.wandb_utils import WandBLogger
from lightvla.common.utils.random_utils import set_seed
import argparse
from pathlib import Path
from lightvla.policies.lightvla.policy_lightvla_cord import LightVLAPolicy
from lightvla.policies.lightvla.factory import load_pretrained_with_deepspeed
from lightvla.common.utils.train_utils import inspect_named_submodules
from lightvla.common.utils.utils import format_big_number, init_logging
import torch.distributed as dist


def prepare_dataloader(dataset: Lerobot2VLADataset, bs_per_gpu: int, workers_per_gpu: int) -> DataLoader:

    dataloader = DataLoader(
        dataset,
        sampler=None,
        batch_size=bs_per_gpu,
        shuffle=True,
        num_workers=workers_per_gpu,
        pin_memory=True,
        persistent_workers=False,
        drop_last=True
    )

    return dataloader


def lerobot_train(acc: Accelerator,
                  train_cfg: TrainPipelineConfig, 
                  train_dataset: Lerobot2VLADataset, 
                  val_dataset: Lerobot2VLADataset,
                  is_debug: bool = False):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    train_cfg.validate(acc) # get the pre_policy_cfg if provided

    if acc.is_main_process:
        logging.info(pformat(train_cfg.to_dict()))

    if acc.is_main_process:
        if train_cfg.wandb.enable and train_cfg.wandb.project:
            os.environ["WANDB_CACHE_DIR"] = train_cfg.wandb_cache_dir
            os.environ["WANDB_TEMP"] = train_cfg.wandb_temp
            wandb_logger = WandBLogger(train_cfg)
        else:
            wandb_logger = None
            logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))
    else:
        wandb_logger = None

    if is_debug:
        torch.autograd.set_detect_anomaly(True)

    if train_cfg.seed is not None:
        set_seed(train_cfg.seed)

    # create dataloader for offline training
    """
    The user must ensure that the dataloader's batch size 
    is equal to train_micro_batch_size_per_gpu × gradient_accumulation_step
    """
    train_loader = prepare_dataloader(dataset=train_dataset, bs_per_gpu=train_cfg.bs_per_gpu_train,
                                      workers_per_gpu=train_cfg.workers_per_gpu)

    val_loader = prepare_dataloader(dataset=val_dataset, bs_per_gpu=train_cfg.bs_per_gpu_val,
                                      workers_per_gpu=train_cfg.workers_per_gpu)


    epoch_len = len(train_loader)
    if acc.is_main_process:
        logging.info(colored(f"num_batches in each epoch: {epoch_len}", "blue", attrs=["bold"]))

    # === Model ===
    acc.print("Creating policy")
    policy_cfg = train_cfg.policy
    policy = LightVLAPolicy(policy_cfg=policy_cfg)
    policy.net.train()
    policy.net.set_finetune_flags(acc)
    if acc.is_main_process:
        inspect_named_submodules(acc=acc, module_dict={
            "vision_model": policy.net.internvlNet.model.vision_model,
            "language_model": policy.net.internvlNet.model.language_model,
            "action_head": policy.net.action_head
        })

    num_learnable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in policy.parameters())
    if acc.is_main_process:
        logging.info(colored(f"Output dir: {train_cfg.output_dir}", "blue", attrs=["bold"]))
        logging.info(f"{train_cfg.num_training_steps=}")
        logging.info(f"{train_dataset.total_task_frames=} ({format_big_number(train_dataset.total_task_frames)})")
        logging.info(f"{train_dataset.total_task_episodes=}")
        logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
        logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    
    if acc.is_main_process:
        logging.info("Creating optimizer")
    optimizer = make_optimizer(train_cfg, policy)

    if acc.is_main_process:
        logging.info("Initialized with Accelerator")
    policy.net, optimizer, train_loader, val_loader = acc.prepare(
        policy.net, 
        optimizer, 
        train_loader,
        val_loader,
        # device_placement=[True, True, True, False] # cannot be used in DeepSpeed
        )
    policy.ema_net.to(acc.device)
    

    minimal_loss = float('inf')
    if train_cfg.resume:
        resume_config_path = train_cfg.resume_config_path.rstrip('/')
        resume_dir, resume_tag = os.path.split(resume_config_path)

        client_state = load_pretrained_with_deepspeed(
                                                acc=acc,
                                                policy=policy,
                                                pretrained_name_or_path=resume_dir,
                                                tag=resume_tag,
                                                load_optimizer_states=True,
                                                init_from_pretrained=train_cfg.init_from_pretrained
                                            )
        minimal_loss = client_state.get("minimal_loss", float("inf"))
        epoch = client_state.get("epoch", 0)
        step = client_state.get("step", 0),
        if train_cfg.init_from_pretrained:
            epoch = 0 
            step = 0
            acc.print("Resuming pretraining from scratch, resetting epoch: 0, and step: 0")  
        else:
            acc.print((f"Resuming from {resume_dir}/{resume_tag}, epoch: {epoch}, step: {step}"))

    else:
        epoch = 0 # global training epoch counter
        step = 0 # global training step counter (across all epochs)
        acc.print("Starting fresh training")

    # Note: In DeepSpeed, the scheduler must be based on policy.optimizer
    if acc.is_main_process:
        logging.info("Creating scheduler")
    lr_scheduler = make_scheduler(train_cfg, optimizer, total_steps=train_cfg.num_training_steps, resume_step=step)
    

    acc.print('Data prefetching')
    train_prefetcher = DataPrefetcher(train_loader, acc.device)
    val_prefetcher = DataPrefetcher(val_loader, acc.device)    
    acc.print('Data prefetching completed')

    train_metrics = {
        "total_loss": AverageMeter("total_loss", ":.3f"),
        "action_loss": AverageMeter("action_loss", ":.3f"),
        "task_percent_loss": AverageMeter("task_percent_loss", ":.3f"),
        "cord_loss": AverageMeter("cord_loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }
    train_tracker = MetricsTracker(
        train_cfg.bs_per_gpu_train, train_dataset.total_task_frames, train_dataset.total_task_episodes, train_metrics, initial_step=step
    )

    if acc.is_main_process:
        logging.info(colored("🚀🚀🚀 Start offline training on a fixed dataset", "green", attrs=["bold"]))
        
    train(
        acc=acc,
        train_cfg=train_cfg,
        train_prefetcher=train_prefetcher,
        val_prefetcher=val_prefetcher,
        policy=policy,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        wandb_logger=wandb_logger,
        train_tracker=train_tracker,
        init_step=step, 
        minimal_loss=minimal_loss
    )

    if acc.is_main_process:
        logging.info(colored("End of training", "yellow", attrs=["bold"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_file",
        type=str,
        default="/media/project-dexhand/lightVLA_config/lightVLA_train_config_test.yaml", # TODO
        help="Root directory for a dataset stored locally (e.g. `--root data`).",
    )
    # train stage id
    parser.add_argument("--stage_id", type=int, default=1)

    # Finetuning
    parser.add_argument("--is_finetune_vlm", action="store_true")
    parser.add_argument("--is_finetune_action_head", action="store_true")
    # debug TODO
    # parser.add_argument("--is_finetune_vlm", type=bool, default=True)
    # parser.add_argument("--is_finetune_action_head", type=bool, default=True)

    # for resume training
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init_from_pretrained", action="store_true")
    # debug TODO
    # parser.add_argument("--resume", type=bool, default=True)
    # parser.add_argument("--init_from_pretrained", type=bool, default=True)

    args = parser.parse_args()
    parser_kwargs = vars(args)
    config_path = parser_kwargs.pop("config_file")
    cfg = init_hydra_config(config_path)


    # Check device is available
    acc_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    acc = Accelerator(
        # mixed_precision="no",
        gradient_accumulation_steps=1,
        kwargs_handlers=[acc_kwargs],
        deepspeed_plugin=DeepSpeedPlugin(hf_ds_config=cfg.hf_ds_config_file)
    )
    device = acc.device

    resume = parser_kwargs['resume']
    if resume: # resume the training
        resume_config_path = cfg.resume_config_path
        train_cfg = TrainPipelineConfig.from_pretrained(resume_config_path)
        stage_id = int(parser_kwargs['stage_id'])
        train_cfg.stage_id = stage_id
        if stage_id in [2, 3]:
            train_cfg.resume = resume
            train_cfg.resume_config_path = resume_config_path
            train_cfg.init_from_pretrained = parser_kwargs['init_from_pretrained']
            train_cfg.policy_cfg_path = cfg.policy_cfg_path
            train_cfg.num_training_steps = cfg.num_training_steps_s2
            train_cfg.policy.device = str(device) # important
            train_cfg.save_freq = cfg.save_freq
            train_cfg.log_freq = cfg.log_freq
            train_cfg.policy.freeze_vision_model = cfg.freeze_vision_model_s2
        else:
            raise ValueError(f'Error stage id, it shoud be 2, but got {stage_id}')

    else:
        policy_cfg = LightVLAConfig(norm_stats_path=cfg.norm_stats_path,
                                    internvl_path=cfg.internvl_path,
                                    chunk_size=cfg.chunk_size,
                                    use_rename_task=cfg.use_rename_task,
                                    use_depth=cfg.use_depth,
                                    use_custem_imagenet_stats=cfg.use_custem_imagenet_stats,
                                    use_image_transforms=cfg.use_image_transforms,
                                    is_finetune_vlm=parser_kwargs['is_finetune_vlm'],
                                    is_finetune_action_head=parser_kwargs['is_finetune_action_head'],
                                    device=str(device)
                                    )
        stage_id = int(parser_kwargs['stage_id'])
        if stage_id != 1:
            raise ValueError(f'Error stage id, it shoud be 1, but got {stage_id}')
        train_cfg = TrainPipelineConfig(stage_id=stage_id,
                                        policy=policy_cfg,
                                        wandb_enable=cfg.wandb_enable,
                                        save_freq=cfg.save_freq,
                                        output_dir = Path(cfg.output_dir),
                                        bs_per_gpu_train = cfg.bs_per_gpu_train,
                                        bs_per_gpu_val = cfg.bs_per_gpu_val,
                                        num_training_steps = cfg.num_training_steps_s1,
                                        log_freq = cfg.log_freq,
                                        job_name = cfg.job_name,
                                        resume=parser_kwargs['resume'],
                                        resume_config_path=cfg.resume_config_path,
                                        policy_cfg_path=cfg.policy_cfg_path)
        if acc.is_main_process and cfg.wandb_enable:
            train_cfg.wandb.disable_artifact = cfg.wandb_disable_artifact
            train_cfg.wandb_cache_dir = cfg.wandb_cache_dir
            train_cfg.wandb_temp = cfg.wandb_temp_dir

    logging.info(colored("Loading and train and val dataset...", "yellow", attrs=["bold"]))
    # pre_save_norm = [f'{policy_cfg.norm_stats_path}/{policy_cfg.pre_save_norm_train}', 
    #                  f'{policy_cfg.norm_stats_path}/{policy_cfg.pre_save_norm_val}']
    pre_save_norm = None

    kwargs = {}
    kwargs['repo_ids'] = cfg.repo_ids
    kwargs['root'] = cfg.root
    train_dataset = load_data(policy_cfg=train_cfg.policy, pre_save_norm=pre_save_norm, is_train_data=True, **kwargs)
    val_dataset = load_data(policy_cfg=train_cfg.policy, pre_save_norm=pre_save_norm, is_train_data=False, **kwargs)
    
    try:
        lerobot_train(acc=acc, train_cfg=train_cfg, train_dataset=train_dataset, val_dataset=val_dataset)
    except KeyboardInterrupt:
        print("Training interrupted by user.", file=sys.stderr)
        sys.exit(0)
    except Exception as e:
        print(f"Training failed with error: {e}", file=sys.stderr)
        raise
    finally:
        if torch.distributed.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    init_logging()
    main()
