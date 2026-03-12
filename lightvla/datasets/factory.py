import torch
import numpy as np
from torch import Tensor
from lightvla.common.datasets.factory import resolve_delta_timestamps, IMAGENET_STATS
from lightvla.configs.default import DatasetConfig
from lightvla.common.datasets.lerobot_dataset import LeRobotDataset
from lightvla.configs.types import FeatureType
from lightvla.configs.train_pipeline_config import TrainPipelineConfig
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from termcolor import colored
import logging
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import concurrent.futures
import numpy as np
from lightvla.common.datasets.factory import make_dataset
from lightvla.configs.types import NormalizationMode, PolicyFeature
from collections import defaultdict
from lightvla.common.policies.normalize import _no_stats_error_str

def create_stats_buffers(
    features: dict[str, PolicyFeature],
    norm_map: dict[str, NormalizationMode],
    stats: dict[str, dict[str, Tensor]] | None = None,
    device: str = 'cpu'
) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    """
    Create buffers per modality (e.g. "observation.image", "action") containing their mean, std, min, max
    statistics.

    Returns:
        dict: A nested dictionary:
            embodiment_id -> feature_key -> {"mean": tensor, "std": tensor}  (or min/max)
    """
    stats_buffers = defaultdict(dict)

    for key, ft in features.items():
        norm_mode = norm_map.get(ft.type, NormalizationMode.IDENTITY)
        if norm_mode is NormalizationMode.IDENTITY:
            continue

        shape = tuple(ft.shape)
        if ft.type is FeatureType.VISUAL:
            assert len(shape) == 3, f"number of dimensions of {key} != 3 ({shape=})"
            c, h, w = shape
            assert c < h and c < w, f"{key} is not channel first ({shape=})"
            shape = (c, 1, 1)

        # Initialize with inf (to be overwritten later)
        if norm_mode is NormalizationMode.MEAN_STD:
            buffer = {
                "mean": torch.full(shape, float('inf'), dtype=torch.float32, device=device),
                "std": torch.full(shape, float('inf'), dtype=torch.float32, device=device),
            }
        elif norm_mode is NormalizationMode.MIN_MAX:
            buffer = {
                "min": torch.full(shape, float('inf'), dtype=torch.float32, device=device),
                "max": torch.full(shape, float('inf'), dtype=torch.float32, device=device),
            }
        else:
            raise ValueError(f"Unsupported normalization mode: {norm_mode}")

        # If stats are provided, overwrite the inf values
        if stats:
            for embodiment_id, emb_stats in stats.items():
                stat_entry = emb_stats[key]
                if isinstance(stat_entry["mean"], np.ndarray):
                    converter = lambda x: torch.from_numpy(x).to(dtype=torch.float32, device=device)
                elif isinstance(stat_entry["mean"], torch.Tensor):
                    converter = lambda x: x.clone().to(dtype=torch.float32, device=device)
                else:
                    raise ValueError(f"Expected np.ndarray or torch.Tensor, got {type(stat_entry['mean'])}")

                if norm_mode is NormalizationMode.MEAN_STD:
                    buffer = {
                        "mean": converter(stat_entry["mean"]),
                        "std": converter(stat_entry["std"]),
                    }
                elif norm_mode is NormalizationMode.MIN_MAX:
                    buffer = {
                        "min": converter(stat_entry["min"]),
                        "max": converter(stat_entry["max"]),
                    }

                stats_buffers[embodiment_id][key] = buffer
        else:
            raise ValueError(f"Please provide the stats dict")

    return dict(stats_buffers)

class Normalize:
    def __init__(
        self,
        features: dict[str, PolicyFeature],
        norm_map: dict[str, NormalizationMode],
        stats: dict[str, dict[str, Tensor]] | None = None,
        device: str = 'cpu'
    ):
        """
        Args:
            shapes (dict): A dictionary where keys are input modalities (e.g. "observation.image") and values
            are their shapes (e.g. `[3,96,96]`]). These shapes are used to create the tensor buffer containing
            mean, std, min, max statistics. If the provided `shapes` contain keys related to images, the shape
            is adjusted to be invariant to height and width, assuming a channel-first (c, h, w) format.
            modes (dict): A dictionary where keys are output modalities (e.g. "observation.image") and values
                are their normalization modes among:
                    - "mean_std": subtract the mean and divide by standard deviation.
                    - "min_max": map to [-1, 1] range.
            stats (dict, optional): A dictionary where keys are output modalities (e.g. "observation.image")
                and values are dictionaries of statistic types and their values (e.g.
                `{"mean": torch.randn(3,1,1)}, "std": torch.randn(3,1,1)}`). If provided, as expected for
                training the model for the first time, these statistics will overwrite the default buffers. If
                not provided, as expected for finetuning or evaluation, the default buffers should to be
                overwritten by a call to `policy.load_state_dict(state_dict)`. That way, initializing the
                dataset is not needed to get the stats, since they are already in the policy state_dict.
        """

        self.features = features
        self.norm_map = norm_map
        self.stats = stats
        self.stats_buffers = create_stats_buffers(features, norm_map, stats, device)
    
    def forward(self, item: dict[str, Tensor], embodiment_id: int) -> dict[str, Tensor]:
        emb_stats_buffers = self.stats_buffers[embodiment_id]
        for key, ft in self.features.items():
            if key not in item:
                continue
            
            norm_mode = self.norm_map.get(ft.type, NormalizationMode.IDENTITY)
            if norm_mode is NormalizationMode.IDENTITY:
                # item[key] = item[key].to(dtype=torch.bfloat16) #TODO
                continue

            emb_stats_entry = emb_stats_buffers[key]

            if norm_mode is NormalizationMode.MEAN_STD:
                mean = emb_stats_entry["mean"]
                std = emb_stats_entry["std"]
                assert not torch.isinf(mean).any(), _no_stats_error_str("mean")
                assert not torch.isinf(std).any(), _no_stats_error_str("std")
                item[key] = (item[key] - mean) / (std + 1e-8)
            elif norm_mode is NormalizationMode.MIN_MAX:
                min = emb_stats_entry["min"]
                max = emb_stats_entry["max"]
                assert not torch.isinf(min).any(), _no_stats_error_str("min")
                assert not torch.isinf(max).any(), _no_stats_error_str("max")
                # normalize to [0,1]
                item[key] = (item[key] - min) / (max - min + 1e-8)
                # normalize to [-1, 1]
                item[key] = item[key] * 2 - 1
            else:
                raise ValueError(norm_mode)
            # item[key] = item[key].to(dtype=torch.bfloat16) #TODO
        return item

# fetch single task dataset
def load_single_dataset(repo_id: str, dataset_path: Path, base_policy: LightVLAConfig, 
                        # use_imagenet_stats: bool = False
                        ) -> LeRobotDataset:
    dataset_cfg = DatasetConfig(repo_id=repo_id, root=dataset_path, use_imagenet_stats=False)
    dataset_cfg.image_transforms.enable = False
    train_cfg = TrainPipelineConfig(dataset=dataset_cfg, policy=base_policy)
    return make_dataset(train_cfg)

# fetch the multi-task datasets
def fetch_datasets(
    repo_ids: list[str], 
    root: str | Path | None = None, 
    policy_cfg: LightVLAConfig | None = None, 
    # use_imagenet_stats: bool = False
) -> tuple[list[LeRobotDataset], list[TrainPipelineConfig]] | tuple[None, None]:
    
    base_policy = policy_cfg or LightVLAConfig()
    root_path = Path(root)
    datasets = [None] * len(repo_ids)
    error_flags = [False] * len(repo_ids)
    
    with ThreadPoolExecutor() as executor:
        future_to_index = {}
        for i, repo_id in enumerate(repo_ids):
            future = executor.submit(load_single_dataset, repo_id, root_path/repo_id, base_policy, 
                                    #  use_imagenet_stats
                                     )
            future_to_index[future] = i
        
        progress_bar = tqdm(total=len(repo_ids), desc="Loading raw datasets", dynamic_ncols=True, postfix={"success": 0, "errors": 0})
    
        for future in concurrent.futures.as_completed(future_to_index):
            idx = future_to_index[future]
            
            try:
                dataset = future.result(timeout=300)  
                datasets[idx] = dataset
                error_flags[idx] = False
                success_count = sum(d is not None for d in datasets)
                progress_bar.set_postfix(success=success_count, errors=sum(error_flags))
            except Exception as e:
                error_flags[idx] = True
                logging.error(f"Failed to load dataset '{repo_ids[idx]}': {str(e)}")
                progress_bar.set_postfix(success=sum(d is not None for d in datasets), errors=sum(error_flags)
                )
            finally:
                del future_to_index[future]

            progress_bar.update(1)
        
        progress_bar.close()
    
    valid_datasets = [d for d in datasets if d is not None]
    
    if valid_datasets:
        logging.info(colored(f"Successfully loaded {len(valid_datasets)}/{len(repo_ids)} datasets", "green", attrs=["bold"]))
        return valid_datasets
    else:
        logging.error("Failed to load any datasets")
        return None