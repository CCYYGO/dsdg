"""
models package - Model architectures

导出模块：
- revin: RevIN 可逆归一化层
- baseline_models: 基准模型 (BaselineGRU, RevINGRU, BaselineAutoformer, RevINAutoformer)
- baseline_models (with Embedding): 带 Embedding 的基准模型 (BaselineGRUWithEmbed, RevINGRUWithEmbed, etc.)
- dsdg: DSDG 核心模型 (DSDGModel, TemporalEncoder, ContextualEncoder, GatedFusionUnit)
"""

from src.models.revin import RevIN, RevIN1D

try:
    from src.models.baseline_models import (
        BaselineGRU,
        RevINGRU,
        BaselineAutoformer,
        RevINAutoformer,
        BaselineGRUWithEmbed,
        RevINGRUWithEmbed,
        BaselineAutoformerWithEmbed,
        RevINAutoformerWithEmbed,
    )
except ImportError:
    BaselineGRU = None
    RevINGRU = None
    BaselineAutoformer = None
    RevINAutoformer = None
    BaselineGRUWithEmbed = None
    RevINGRUWithEmbed = None
    BaselineAutoformerWithEmbed = None
    RevINAutoformerWithEmbed = None

from src.models.dsdg import (
    ModelConfig,
    DSDGModel,
    TemporalEncoder,
    ContextualEncoder,
    GatedFusionUnit
)

__all__ = [
    # RevIN
    "RevIN",
    "RevIN1D",
    # Baseline models
    "BaselineGRU",
    "RevINGRU",
    "BaselineAutoformer",
    "RevINAutoformer",
    # Baseline models with Embedding
    "BaselineGRUWithEmbed",
    "RevINGRUWithEmbed",
    "BaselineAutoformerWithEmbed",
    "RevINAutoformerWithEmbed",
    # DSDG models
    "ModelConfig",
    "DSDGModel",
    "TemporalEncoder",
    "ContextualEncoder",
    "GatedFusionUnit",
]
