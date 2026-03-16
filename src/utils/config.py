"""
配置与日志工具模块

Author: Claude
Date: 2026-02-28
"""

import logging
import random
from pathlib import Path
from typing import Optional
import json

import numpy as np
import torch


# 全局随机种子
RANDOM_SEED = 42


def setup_logging(
    log_level: int = logging.INFO,
    log_file: Optional[Path] = None
) -> None:
    """
    配置日志系统

    Args:
        log_level: 日志级别
        log_file: 日志文件路径（可选）
    """
    handlers = [logging.StreamHandler()]

    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers
    )


def set_random_seed(seed: int = RANDOM_SEED) -> None:
    """
    设置所有随机种子以确保可复现性

    Args:
        seed: 随机种子值
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: Path) -> dict:
    """
    加载JSON配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config: dict, config_path: Path) -> None:
    """
    保存配置到JSON文件

    Args:
        config: 配置字典
        config_path: 配置文件路径
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


class ExperimentConfig:
    """
    实验配置数据类

    注意：数据相关配置请使用 BaselineDataConfig（见 src/data/baseline_dataloader.py）
    本类仅负责模型和训练相关的配置

    配置说明：
    - 模型配置: hidden_dim, num_layers, dropout
    - 训练配置: batch_size, learning_rate, num_epochs, early_stop_patience
    - 设备配置: device
    - 随机种子: seed
    """

    # 模型配置
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1

    # 训练配置
    batch_size: int = 64
    learning_rate: float = 1e-3
    num_epochs: int = 100
    early_stop_patience: int = 10

    # 设备配置
    device: str = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    # 随机种子
    seed: int = RANDOM_SEED

    def to_dict(self) -> dict:
        """转换为字典"""
        config = {}
        for key, value in self.__annotations__.items():
            if isinstance(value, type):
                value = getattr(self, key)
            config[key] = value
        return config

    def save(self, path: Path) -> None:
        """保存配置"""
        save_config(self.to_dict(), path)

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        """从文件加载配置"""
        config_dict = load_config(path)
        config = cls()
        for key, value in config_dict.items():
            setattr(config, key, value)
        return config
