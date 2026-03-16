"""
DSDG 模型实现（论文级第一版）。

结构对应 `DSDG_Structure.png`：
1) 双时序编码流：
   - 负荷流：RevIN + GRU(Seq2Seq encoder)
   - 温度流：GRU(Seq2Seq encoder)
2) 上下文编码流：
   - 行业 embedding + 日历特征 MLP → 上下文向量 e
3) 先验流（Gate1 — Soft Attention 加权均值）：
   - 以上下文向量 e 为查询，对同日类型下所有候选原型矩阵计算 scaled 点积注意力；
   - softmax 归一化后加权求和，得先验向量 p（全微分，端到端可学习）；
   - 将 p 投影到统一隐空间 h_p。
4) Gate2 — 时序-先验门控融合：
   - 学习逐维门值，动态融合时序表征 h_t 与先验表征 h_p。
5) MLP 预测头输出 `pred_len` 小时预测值。
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.models.revin import RevIN1D

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """
    DSDG 模型超参数配置。

    字段含义：
    - pred_len: 输出预测步长（小时）
    - hidden_dim: 主干隐空间维度
    - num_industries: 行业 embedding 的词表大小（由数据模块生成）
    - prototype_dim: AIPL 原型维度（通常为 24）
    - top_k: Gate1 TopK 均值中选取的原型数量
    """

    pred_len: int = 24
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    industry_emb_dim: int = 16
    calendar_dim: int = 6
    calendar_hidden_dim: int = 32
    prototype_dim: int = 24
    num_industries: int = 64
    use_revin: bool = True


class GRUSeq2SeqEncoder(nn.Module):
    """
    GRU Seq2Seq 编码器（仅保留 encoder 部分）。

    输入支持变长序列；输出为“最后有效时间步”的编码表示。
    这与用户要求一致：预测时可变长输入，编码取最后一个有效点。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        编码序列并返回最后有效隐状态。

        注意：
        - `pack_padded_sequence` 需要 CPU 上的长度向量；
        - `hidden[-1]` 对应最后一层 GRU 的最终状态。
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        packed = pack_padded_sequence(
            x,
            lengths=lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        return hidden[-1]


class TemporalEncoder(nn.Module):
    """
    时序编码器：负荷流 + 温度流。

    - 负荷流可选 RevIN（用于缓解分布偏移）；
    - 两个 GRU 编码结果拼接后再投影到统一 hidden_dim。
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.use_revin = config.use_revin
        # affine=True：z-score 后叠加可学习缩放/偏移，增强分布适应能力；
        # norm_stats 同时携带 (mean, std, weight, bias)，反归一化需完整逆 affine。
        self.load_revin = RevIN1D(num_features=1, affine=True) if self.use_revin else None
        # 两路序列均须归一化以对齐量级；use_revin=True 时 RevIN 覆盖负荷流的兜底 norm，
        # use_revin=False 时两路均退化为无参 instance norm，保持对称一致。
        self.load_instance_norm = nn.InstanceNorm1d(num_features=1, affine=False, eps=1e-8)
        self.temp_instance_norm = nn.InstanceNorm1d(num_features=1, affine=False, eps=1e-8)
        self.load_gru = GRUSeq2SeqEncoder(
            input_dim=1,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
        )
        self.temp_gru = GRUSeq2SeqEncoder(
            input_dim=1,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
        )
        self.temporal_proj = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        load_seq: torch.Tensor,
        temp_seq: torch.Tensor,
        load_len: torch.Tensor,
        temp_len: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple]:
        """
        编码双时序输入。

        返回：
        - temporal_repr: 双流融合后的时序表示
        - temp_repr: 温度流表示（预留给扩展分析）
        - norm_stats: 负荷归一化参数元组，供调用方反归一化到原始量纲。
          - use_revin=True + affine=True：(mean, std, weight, bias)
          - use_revin=True + affine=False：(mean, std, None, None)
          - use_revin=False（兜底 InstanceNorm）：(mean, std, None, None)
          反归一化公式：pred_orig = (pred - bias) / weight * std + mean（None 时跳过 affine 逆变换）
        """
        def _inst_norm(
            module: nn.InstanceNorm1d, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """归一化并返回 (normed, mean, std)，shape (B, 1, 1)。"""
            x3d = x if x.dim() == 3 else x.unsqueeze(-1)
            mean = x3d.mean(dim=1, keepdim=True)
            std = x3d.std(dim=1, keepdim=True).clamp(min=1e-8)
            normed = module(x3d.transpose(1, 2)).transpose(1, 2)
            return normed, mean, std

        if self.use_revin and self.load_revin is not None:
            load_in = self.load_revin(load_seq, reverse=False)
            load_mean = self.load_revin.mean.detach()   # (B, 1, 1)
            load_std = self.load_revin.std.detach()     # (B, 1, 1)
            # affine 参数：shape (1, 1)，广播时与 (B, pred_len) 兼容
            load_weight = self.load_revin.weight.detach() if self.load_revin.affine else None
            load_bias = self.load_revin.bias.detach() if self.load_revin.affine else None
        else:
            load_in, load_mean, load_std = _inst_norm(self.load_instance_norm, load_seq)
            load_weight, load_bias = None, None

        temp_in, _, _ = _inst_norm(self.temp_instance_norm, temp_seq)

        load_repr = self.load_gru(load_in, load_len)
        temp_repr = self.temp_gru(temp_in, temp_len)
        temporal_repr = self.temporal_proj(torch.cat([load_repr, temp_repr], dim=-1))
        return temporal_repr, temp_repr, (load_mean, load_std, load_weight, load_bias)


class ContextualEncoder(nn.Module):
    """上下文编码器：行业离散特征 + 日历连续特征。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.industry_emb = nn.Embedding(config.num_industries, config.industry_emb_dim)
        self.calendar_encoder = nn.Sequential(
            nn.Linear(config.calendar_dim, config.calendar_hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(config.industry_emb_dim + config.calendar_hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

    def forward(self, industry_id: torch.Tensor, calendar_feat: torch.Tensor) -> torch.Tensor:
        """Encode static context representation."""
        industry_repr = self.industry_emb(industry_id)
        calendar_repr = self.calendar_encoder(calendar_feat)
        return self.out_proj(torch.cat([industry_repr, calendar_repr], dim=-1))


class PrototypeSoftAttention(nn.Module):
    """
    Gate1 — Soft Attention 原型加权聚合（论文公式对应 eq:gate1）。

    以上下文向量 e 为查询，对候选原型矩阵计算 scaled 点积注意力；
    softmax 归一化后对全部候选加权求和，得先验向量 p。
    整个路径全微分，query_proj 端到端可训练。

    输入：
    - context:    (B, hidden_dim)   — 上下文向量 e，由 ContextualEncoder 输出
    - candidates: (B, N, proto_dim) — 候选原型矩阵（同日类型下所有行业的原型）
    - num_valid:  (B,) long          — 各样本真实有效候选数（用于 mask padding 位置）

    输出：
    - p: (B, proto_dim) — 注意力加权先验向量
    """

    def __init__(self, hidden_dim: int, prototype_dim: int):
        super().__init__()
        self.scale = prototype_dim ** -0.5
        self.query_proj = nn.Linear(hidden_dim, prototype_dim, bias=False)

    def forward(
        self,
        context: torch.Tensor,
        candidates: torch.Tensor,
        num_valid: torch.Tensor,
    ) -> torch.Tensor:
        """
        Scaled 点积注意力加权聚合。

        步骤：
        1. 将 context 投影为查询向量 q: (B, proto_dim)；
        2. 计算 scaled 点积注意力分数: (B, N)；
        3. 对 padding 位置置 -inf，softmax 归一化得注意力权重 α: (B, N)；
        4. 加权求和得 p = α · candidates: (B, proto_dim)。
        """
        _, N, _ = candidates.shape
        q = self.query_proj(context)  # (B, proto_dim)

        scores = torch.bmm(candidates, q.unsqueeze(-1)).squeeze(-1) * self.scale  # (B, N)

        arange = torch.arange(N, device=candidates.device).unsqueeze(0)  # (1, N)
        mask = arange >= num_valid.unsqueeze(1)  # (B, N), True 表示 padding
        scores = scores.masked_fill(mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)  # (B, N)
        p = torch.bmm(attn.unsqueeze(1), candidates).squeeze(1)  # (B, proto_dim)
        return p


class GatedFusionUnit(nn.Module):
    """
    Gate2 — 时序-先验门控融合单元。

    对两个同维输入 x_primary/x_aux 学习逐维 gate，输出：
    `gate * x_primary + (1-gate) * x_aux`。
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, x_primary: torch.Tensor, x_aux: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse primary and aux vectors with a learnable gate."""
        gate = self.gate_net(torch.cat([x_primary, x_aux], dim=-1))
        fused = gate * x_primary + (1.0 - gate) * x_aux
        return fused, gate


class DSDGModel(nn.Module):
    """
    DSDG 主模型。

    forward 输入契约由数据模块保证：
    - 序列输入：load_seq/temp_seq + 对应长度
    - 上下文输入：industry_id/calendar_feat
    - 先验输入：prototype_candidates (B, N, proto_dim) + prototype_num (B,)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.temporal_encoder = TemporalEncoder(config)
        self.contextual_encoder = ContextualEncoder(config)
        # Gate1：Soft Attention 加权聚合（全微分，端到端可学习）
        self.gate1_attn = PrototypeSoftAttention(
            hidden_dim=config.hidden_dim,
            prototype_dim=config.prototype_dim,
        )
        self.prototype_proj = nn.Sequential(
            nn.Linear(config.prototype_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )
        # Gate2：时序-先验参数化门控融合
        self.gate_unit_2 = GatedFusionUnit(config.hidden_dim, config.dropout)
        self.head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.pred_len),
        )

    def forward(
        self,
        load_seq: torch.Tensor,
        temp_seq: torch.Tensor,
        load_len: torch.Tensor,
        temp_len: torch.Tensor,
        prototype_candidates: torch.Tensor,
        prototype_num: torch.Tensor,
        industry_id: torch.Tensor,
        calendar_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        前向传播。返回归一化空间的预测值，调用方负责用 aux['norm_stats'] 反归一化。

        流程：
        1) temporal_encoder 提取时序表示 h_t，同时输出负荷归一化统计量 norm_stats；
        2) contextual_encoder 提取上下文向量 e；
        3) Gate1 以 e 为查询，对候选原型矩阵加权聚合，得先验向量 p；
        4) prototype_proj 将 p 投影到隐空间，得 h_p；
        5) Gate2 门控融合 h_t 与 h_p，得融合表示 h；
        6) head 输出归一化空间的多步预测。

        aux 字段：
        - norm_stats: (mean, std)，shape (B, 1, 1)，用于在原始空间计算 loss / 评估指标
        - gate_2, prior_vec, prior_repr, temporal_repr: 可解释性分析用
        """
        temporal_repr, _, norm_stats = self.temporal_encoder(load_seq, temp_seq, load_len, temp_len)
        context_repr = self.contextual_encoder(industry_id, calendar_feat)

        prior_vec = self.gate1_attn(context_repr, prototype_candidates, prototype_num)
        prior_repr = self.prototype_proj(prior_vec)

        fused_repr, gate_2 = self.gate_unit_2(temporal_repr, prior_repr)
        pred = self.head(fused_repr)

        aux = {
            "norm_stats": norm_stats,
            "gate_2": gate_2,
            "prior_vec": prior_vec,
            "prior_repr": prior_repr,
            "temporal_repr": temporal_repr,
        }
        return pred, aux

    def forward_with_aux(
        self,
        load_seq: torch.Tensor,
        temp_seq: torch.Tensor,
        load_len: torch.Tensor,
        temp_len: torch.Tensor,
        prototype_candidates: torch.Tensor,
        prototype_num: torch.Tensor,
        industry_id: torch.Tensor,
        calendar_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """与训练器接口保持兼容的包装方法。"""
        return self.forward(
            load_seq=load_seq,
            temp_seq=temp_seq,
            load_len=load_len,
            temp_len=temp_len,
            prototype_candidates=prototype_candidates,
            prototype_num=prototype_num,
            industry_id=industry_id,
            calendar_feat=calendar_feat,
        )
