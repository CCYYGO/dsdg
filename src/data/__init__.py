"""
data package - Data loading and auditing

导出模块：
- auditor: DataAuditor 类，用于数据加载与审计
- baseline_dataloader: BaselineDataLoader 类，用于基准模型数据管道
"""

from src.data.auditor import DataAuditor
from src.data.dsdg_dataloader import DSDGDataConfig, DSDGDataModule

try:
    from src.data.baseline_dataloader import (
        BaselineDataLoader,
        BaselineDataConfig
    )
except ImportError:
    BaselineDataLoader = None
    BaselineDataConfig = None

__all__ = [
    "DataAuditor",
    "DSDGDataConfig",
    "DSDGDataModule",
    "BaselineDataLoader",
    "BaselineDataConfig"
]
