# for switchVLA training
import datetime as dt
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Type, Optional

import draccus

from lightvla.common.optim import OptimizerConfig
from lightvla.common.optim.schedulers import LRSchedulerConfig, ConstantWithWarmupSchedulerConfig
from lightvla.common.utils.hub import HubMixin
from lightvla.configs import parser
from lightvla.configs.default import DatasetConfig, EvalConfig, WandBConfig
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from accelerate import Accelerator
from lightvla.common.constants import TRAIN_CONFIG_NAME




@dataclass
class TrainPipelineConfig(HubMixin):
    dataset: DatasetConfig | None = field(default_factory=lambda: DatasetConfig(repo_id='Gary/default'))
    # acc
    # gradient_accumulation_steps: int = 1
    stage_id: int = 1
    env: Optional[str] = None
    policy: LightVLAConfig | None = None
    # Set `dir` to where you would like to save all of the run outputs. If you run another training session
    # with the same value for `dir` its contents will be overwritten unless you set `resume` to true.
    output_dir: Path | str | None = Path("/media/doorVLA_model/outputs_251105/train")
    job_name: str | None = None
    # Set `resume` to true to resume a previous run. In order for this to work, you will need to make sure
    # `dir` is the directory of an existing run with at least one checkpoint in it.
    # Note that when resuming a run, the default behavior is to use the configuration from the checkpoint,
    # regardless of what's provided with the training command at the time of resumption.
    resume: bool = False
    resume_config_path: Path | str | None = None
    init_from_pretrained: bool = False
    policy_cfg_path: Path | str | None = None
    # `seed` is used for training (eg: model initialization, dataset shuffling)
    # AND for the evaluation environments.
    seed: int | None = 1000
    # Number of workers for the dataloader.
    bs_per_gpu_train: int = 50
    bs_per_gpu_val: int = 50
    workers_per_gpu: int = 8

    do_profile: bool = False

    num_training_steps: int = 6_000
    num_eval_ep: int = 6
    max_test_ep_len: int = 400

    eval_freq: int = 20_000
    log_freq: int = 50
    save_checkpoint: bool = True
    # Checkpoint is saved every `save_freq` training iterations and after the last training step.
    save_freq: int = 100
    use_policy_training_preset: bool = True
    optimizer: OptimizerConfig | None = None
    scheduler: LRSchedulerConfig | ConstantWithWarmupSchedulerConfig | None = None
    eval: EvalConfig = field(default_factory=lambda: EvalConfig(n_episodes=20, batch_size=20))
    # wandb setting
    wandb_enable: bool = False
    wandb: WandBConfig = field(default_factory=WandBConfig)
    wandb_cache_dir: str = "/media/wandb_cache"
    wandb_temp: str = "/media/wandb_cache/tmp"
    do_watch_parameters = False

    def __post_init__(self):
        self.checkpoint_path = None
        self.wandb.enable = self.wandb_enable

    def validate(self, acc: Accelerator):
        # HACK: We parse again the cli args here to get the pretrained paths if there was some.
        # policy_path = parser.get_path_arg("policy") # --policy.path
        if self.policy_cfg_path:
            # Only load the policy config
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = LightVLAConfig.from_pretrained(self.policy_cfg_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = self.policy_cfg_path
        elif self.resume:
            # The entire train config is already loaded, we just need to get the checkpoint dir
            # config_path = parser.parse_arg("config_path")
            if not self.resume_config_path:
                raise ValueError(
                    f"A config_path is expected when resuming a run. Please specify path to {TRAIN_CONFIG_NAME}"
                )

            if not Path(self.resume_config_path).resolve().exists():
                raise NotADirectoryError(
                    f"{self.resume_config_path=} is expected to be a local path. "
                    "Resuming from the hub is not supported for now."
                )
            if Path(self.resume_config_path).is_file():
                policy_path = Path(self.resume_config_path).parent
            else:
                policy_path = Path(self.resume_config_path)
            self.policy.pretrained_path = policy_path
            self.checkpoint_path = policy_path.parent

        if not self.job_name:
            if self.env is None:
                self.job_name = f"{self.policy.type}"
            else:
                self.job_name = f"{self.env.type}_{self.policy.type}"


        now = dt.datetime.now()
        minute_rounded = (now.minute + 5) // 10 * 10
        if minute_rounded == 60:
            now_adjusted = now.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
            train_dir = f"{now_adjusted:%Y-%m-%d}/{now_adjusted:%H-%M}_{self.job_name}"
        else:
            train_dir = f"{now:%Y-%m-%d}/{now:%H}-{minute_rounded:02d}_{self.job_name}"
        candidate_output_dir = Path(self.output_dir) / train_dir

        if acc.is_main_process:
            if not self.resume and self.output_dir.exists():
                raise FileExistsError(
                    f"Output directory {candidate_output_dir} already exists and resume is {self.resume}. "
                    f"Please change your output directory so that {candidate_output_dir} is not overwritten."
                )
            
        if not self.resume: #TODO
            self.output_dir = candidate_output_dir
        
        # if acc.is_main_process:
        #     if not self.resume and isinstance(self.output_dir, Path) and self.output_dir.is_dir(): 
        #         raise FileExistsError(
        #             f"Output directory {self.output_dir} already exists and resume is {self.resume}. "
        #             f"Please change your output directory so that {self.output_dir} is not overwritten."
        #         )
        #     else:
        #         now = dt.datetime.now()
        #         train_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{self.job_name}"
        #         self.output_dir = Path(self.output_dir) / train_dir

        if isinstance(self.dataset.repo_id, list):
            raise NotImplementedError("LeRobotMultiDataset is not currently implemented.")

        if not self.use_policy_training_preset and (self.optimizer is None or self.scheduler is None):
            raise ValueError("Optimizer and Scheduler must be set when the policy presets are not used.")
        elif self.use_policy_training_preset and not self.resume:
            self.optimizer = self.policy.get_optimizer_preset()
            self.scheduler = self.policy.get_scheduler_preset()

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """This enables the parser to load config from the policy using `--policy.path=local/dir`"""
        return ["policy"]

    def to_dict(self) -> dict:
        return draccus.encode(self)

    def _save_pretrained(self, save_directory: Path) -> None:
        with open(save_directory / TRAIN_CONFIG_NAME, "w") as f, draccus.config_type("json"):
            draccus.dump(self, f, indent=4)

    @classmethod
    def from_pretrained(
        cls: Type["TrainPipelineConfig"],
        pretrained_name_or_path: str | Path,
        **kwargs,
    ) -> "TrainPipelineConfig":
        model_id = str(pretrained_name_or_path)
        config_file: str | None = None
        if Path(model_id).is_dir():
            if TRAIN_CONFIG_NAME in os.listdir(model_id):
                config_file = os.path.join(model_id, TRAIN_CONFIG_NAME)
            else:
                print(f"{TRAIN_CONFIG_NAME} not found in {Path(model_id).resolve()}")
        elif Path(model_id).is_file():
            config_file = model_id
        else:
            raise FileNotFoundError(
                f"{TRAIN_CONFIG_NAME} not found in {model_id}")

        cli_args = kwargs.pop("cli_args", [])
        cfg = draccus.parse(cls, config_file, args=cli_args)

        return cfg
