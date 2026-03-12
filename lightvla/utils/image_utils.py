import torch
from torch import Tensor
import numpy as np
def rgb_to_depth16(rgb_depth: Tensor) -> Tensor:
    """
    将 [0.0, 1.0] 范围内的 torch.float32 RGB 图像解码为 16-bit 深度图。
    假设: R 通道为高8位, G 通道为低8位, B 通道忽略。
    """
    rgb_8bit = (rgb_depth * 255.0).round().to(torch.uint8) # (c, h, w)

    high_byte = rgb_8bit[0, ...].to(torch.int32)  # R通道包含高8位
    low_byte  = rgb_8bit[1, ...].to(torch.int32)  # G通道包含低8位

    # 在 int32 上执行位运算（避免 UInt16 不支持 lshift 的问题）
    depth_16bit = (high_byte << 8) | low_byte

    # 转回 uint16 类型输出
    return depth_16bit.to(torch.uint16)

def rgb_to_depth_meters(rgb_depth: Tensor) -> Tensor:
    """
    将 [0.0, 1.0] 范围内的 float32 RGB 图像解码为以米 (m) 为单位的深度图。
    假设: R 通道为高8位, G 通道为低8位, B 通道忽略。
    输出为 float32 张量，适合模型输入。
    """
    rgb_8bit = (rgb_depth * 255.0).round().to(torch.uint8)

    high_byte = rgb_8bit[0, ...].to(torch.int32)
    low_byte  = rgb_8bit[1, ...].to(torch.int32)

    depth_mm = (high_byte << 8) | low_byte
    depth_m = depth_mm / 1000.0  # mm -> m

    return depth_m

def filter_depth_numpy(depth: np.ndarray, max_depth: float = 2.0, min_depth: float = 0.25) -> np.ndarray:
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth = np.clip(depth, a_min=min_depth, a_max=max_depth)
    
    return depth

def filter_depth_tensor(depth: torch.Tensor, max_depth: float = 2.0, min_depth: float = 0.25) -> torch.Tensor:
    depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth = torch.clamp(depth, min=min_depth, max=max_depth)
    
    return depth