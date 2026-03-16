"""
training package - Training utilities

导出模块：
- trainer: Trainer 类，通用训练器
- baseline_trainer: BaselineTrainer 类，用于基准模型训练
"""

from src.training.trainer import Trainer, TrainConfig, DSDGTrainer

try:
    from src.training.baseline_trainer import (
        BaselineTrainer,
        BaselineModelConfig,
        plot_convergence_curves
    )
except ImportError:
    BaselineTrainer = None
    BaselineModelConfig = None
    plot_convergence_curves = None

__all__ = [
    # Generic trainer
    "Trainer",
    "TrainConfig",
    "DSDGTrainer",
    # Baseline trainer
    "BaselineTrainer",
    "BaselineModelConfig",
    "plot_convergence_curves"
]
