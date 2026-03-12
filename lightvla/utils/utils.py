import torch.nn as nn
import numpy as np
import math
import torch
from torch import Tensor
from typing import Callable
import torch.nn.functional as F
import hydra
from pathlib import Path
import os.path as osp
from omegaconf import DictConfig
import logging

def auto_select_torch_device() -> torch.device:
    """Tries to select automatically a torch device."""
    if torch.cuda.is_available():
        logging.info("Cuda backend detected, using cuda.")
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        logging.info("Metal backend detected, using cuda.")
        return torch.device("mps")
    else:
        logging.warning("No accelerated backend detected. Using default cpu, this will be slow.")
        return torch.device("cpu")

def is_torch_device_available(try_device: str) -> bool:
    device_type = try_device.split(":")[0] if ":" in try_device else try_device
    try_device = str(device_type)  # Ensure try_device is a string
    if try_device == "cuda":
        return torch.cuda.is_available()
    elif try_device == "mps":
        return torch.backends.mps.is_available()
    elif try_device == "cpu":
        return True
    else:
        raise ValueError(f"Unknown device {try_device}. Supported devices are: cuda, mps or cpu.")


# action ->> torch tensor, shape (b, chunk, dim)
# norm_stats['action_min'] ->> numpy array, shape (dim,)
# proprio_type = 'action' or 'qpos'
def denormalize_action(action, norm_stats, proprio_type='action', norm_type='min_max'):
    if norm_type == 'min_max':
        key_word_min = proprio_type + "_min"
        key_word_max = proprio_type + "_max"
        action_min = norm_stats[key_word_min].to(action.device)
        action_max = norm_stats[key_word_max].to(action.device)
        action = (action + 1.) / 2.
        action = action * (action_max - action_min) + action_min
        return action
    else:
        return action


def get_limit_action(current_state, predicted_action, max_degree=5.0):
    """
    限制机械臂关节角单次移动不超过指定度数
    
    参数:
    current_state: 当前26维状态, 前14维是机械臂关节角 (弧度)
    predicted_action: 网络预测的26维动作
    max_degree: 最大允许移动角度（度）
    
    返回:
    limited_action: 限制后的动作
    """
    # 将度数转换为弧度
    max_radians = np.deg2rad(max_degree)
    
    deta_all_state=predicted_action-current_state

    
    # 计算需要的变化量
    required_deltas = deta_all_state[:14]
    
    max_deta_joint=np.max(np.abs(required_deltas))
    if max_deta_joint<max_radians:
        return predicted_action
    else:
        ratio=max_radians/max_deta_joint
        
        output_sates=current_state+ratio*deta_all_state
        return output_sates

def _relative_path_between(path1: Path, path2: Path) -> Path:
    """Returns path1 relative to path2."""
    path1 = path1.absolute()
    path2 = path2.absolute()
    try:
        return path1.relative_to(path2)
    except ValueError:  # most likely because path1 is not a subpath of path2
        common_parts = Path(osp.commonpath([path1, path2])).parts
        return Path(
            "/".join([".."] * (len(path2.parts) - len(common_parts)) + list(path1.parts[len(common_parts) :]))
        )

def init_hydra_config(config_path: str, overrides: list[str] | None = None) -> DictConfig:
    """Initialize a Hydra config given only the path to the relevant config file.

    For config resolution, it is assumed that the config file's parent is the Hydra config dir.
    """
    # TODO(alexander-soare): Resolve configs without Hydra initialization.
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    # Hydra needs a path relative to this file.
    hydra.initialize(
        str(_relative_path_between(Path(config_path).absolute().parent, Path(__file__).absolute().parent)),
        version_base="1.2",
    )
    cfg = hydra.compose(Path(config_path).stem, overrides)
    return cfg

def create_sinusoidal_pos_embedding(num_positions: int, dimension: int) -> Tensor:
    """1D sinusoidal positional embeddings as in Attention is All You Need.

    Args:
        num_positions: Number of token positions required.
    Returns: (num_positions, dimension) position embeddings (the first dimension is the batch dimension).

    """

    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / dimension) for hid_j in range(dimension)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(num_positions)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1
    return torch.from_numpy(sinusoid_table).float()

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor): # x: (b, )
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb # (b, dim)
    
def weights_init_encoder(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        assert m.weight.size(2) == m.weight.size(3)
        m.weight.data.fill_(0.0)
        m.bias.data.fill_(0.0)
        mid = m.weight.size(2) // 2
        gain = nn.init.calculate_gain("relu")
        nn.init.orthogonal_(m.weight.data[:, :, mid, mid], gain)


def get_loss_fn(loss: str) -> Callable:
    """Return an activation function given a string."""
    if loss == "mse_loss":
        return F.mse_loss
    if loss == "l1_loss":
        return F.l1_loss
    if loss == "ctc_loss":
        return F.ctc_loss
    raise RuntimeError(f"loss should be mse/l1/ctc, not {loss}.")

def get_activation_fn(activation: str) -> Callable:
    """Return an activation function given a string."""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    if activation == 'elu':
        return F.elu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")


def get_activation_nn(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    elif act_name == "identity":
        return nn.Identity()
    else:
        print("invalid activation function!")
        return None
    
def print_color(*args, color=None, attrs=(), **kwargs):
    import termcolor

    if len(args) > 0:
        args = tuple(termcolor.colored(arg, color=color, attrs=attrs) for arg in args)
    print(*args, **kwargs)

# Taken from https://github.com/SridharPandian/Holo-Dex/blob/main/holodex/utils/models.py
def create_fc(input_dim, output_dim, hidden_dims, use_batchnorm=False, dropout=None, is_moco=False):
    if hidden_dims is None:
        return nn.Sequential(*[nn.Linear(input_dim, output_dim)])

    layers = [nn.Linear(input_dim, hidden_dims[0]), nn.ReLU()]

    if use_batchnorm:
        layers.append(nn.BatchNorm1d(hidden_dims[0]))

    if dropout is not None:
        layers.append(nn.Dropout(p = dropout))

    for idx in range(len(hidden_dims) - 1):
        layers.append(nn.Linear(hidden_dims[idx], hidden_dims[idx + 1]))
        layers.append(nn.ReLU())

        if use_batchnorm:
            layers.append(nn.BatchNorm1d(hidden_dims[idx + 1]))

        if dropout is not None:
            layers.append(nn.Dropout(p = dropout))

    layers.append(nn.Linear(hidden_dims[-1], output_dim))
    if is_moco:
        layers.append(nn.BatchNorm1d(hidden_dims[-1], affine=False))
    return nn.Sequential(*layers)

if __name__=="__main__":
    pos_emb = SinusoidalPosEmb(5)
    x = torch.Tensor([1])
    a = pos_emb(x)
    print(a)
    print(a.shape)


