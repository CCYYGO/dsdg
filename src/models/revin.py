"""
RevIN (Reversible Instance Normalization) 模块

RevIN 是一种用于处理时间序列分布偏移的可逆归一化方法：
- 前向传播时：对输入进行归一化，并保存统计量
- 反向传播时：使用保存的统计量进行反归一化

Author: Claude
Date: 2026-02-28
"""

import logging
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class RevIN(nn.Module):
    """可逆实例归一化层 (Reversible Instance Normalization)"""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-8,
        affine: bool = True
    ):
        """
        初始化 RevIN 层

        Args:
            num_features: 特征维度（对于单变量时间序列为1）
            eps: 防止除零的小常数
            affine: 是否使用可学习的仿射参数
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        # 可学习的仿射参数
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        """
        前向/反向归一化

        Args:
            x: 输入张量，shape: (batch, seq_len, features)
            reverse: False=归一化, True=反归一化

        Returns:
            归一化/反归一化后的张量
        """
        if not reverse:
            return self._normalize(x)
        else:
            return self._denormalize(x)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        归一化：减去均值，除以标准差

        Args:
            x: 输入张量

        Returns:
            归一化后的张量
        """
        # 计算每个样本的均值和标准差 (instance-level)
        self.mean = torch.mean(x, dim=1, keepdim=True)
        self.std = torch.std(x, dim=1, keepdim=True).clamp(min=self.eps)

        # 归一化
        x_norm = (x - self.mean) / self.std

        # 仿射变换（可选）
        if self.affine:
            x_norm = x_norm * self.weight + self.bias

        return x_norm

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        反归一化：乘以标准差，加上均值

        Args:
            x: 归一化后的张量

        Returns:
            反归一化后的张量
        """
        # 仿射逆变换（可选）
        if self.affine:
            x = (x - self.bias) / self.weight

        # 反归一化
        x_denorm = x * self.std + self.mean

        return x_denorm


class RevIN1D(nn.Module):
    """针对单变量时间序列优化的 RevIN 版本"""

    def __init__(
        self,
        num_features: int = 1,
        eps: float = 1e-8,
        affine: bool = True,
        global_norm: bool = True
    ):
        """
        初始化 RevIN1D 层

        Args:
            num_features: 特征维度
            eps: 防止除零的小常数
            affine: 是否使用可学习的仿射参数
            global_norm: True=对 seq_len * features 整体归一化, False=对 seq_len 维度逐时间步归一化
        """
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.global_norm = global_norm

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, 1))
            self.bias = nn.Parameter(torch.zeros(1, 1))

    def forward(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        """
        Args:
            x: shape (batch, seq_len, num_features) 或 (batch, seq_len)
            reverse: False=归一化, True=反归一化
        """
        # 确保 x 是 3D
        original_dim = x.dim()
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        if not reverse:
            return self._normalize(x)
        else:
            return self._denormalize(x, original_dim)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """归一化"""
        if self.global_norm:
            # 对 seq_len * features 整体归一化
            self.mean = torch.mean(x, dim=(1, 2), keepdim=True)  # (batch, 1, 1)
            self.std = torch.std(x, dim=(1, 2), keepdim=True).clamp(min=self.eps)  # (batch, 1, 1)
        else:
            # 对 seq_len 维度逐时间步归一化
            self.mean = torch.mean(x, dim=1, keepdim=True)  # (batch, seq_len, 1)
            self.std = torch.std(x, dim=1, keepdim=True).clamp(min=self.eps)  # (batch, seq_len, 1)

        x_norm = (x - self.mean) / self.std

        if self.affine:
            x_norm = x_norm * self.weight + self.bias

        return x_norm

    def _denormalize(self, x: torch.Tensor, original_dim: int) -> torch.Tensor:
        """反归一化"""
        if self.affine:
            x = (x - self.bias) / self.weight

        x_denorm = x * self.std + self.mean

        # 如果原始输入是 2D，则移除最后一个维度
        if original_dim == 2:
            x_denorm = x_denorm.squeeze(-1)

        return x_denorm
