"""
训练器模块 (Trainer)

提供统一的训练和评估接口，支持：
1. 基准模型训练 (GRU, Autoformer)
2. DSDG 模型训练
3. 消融实验

Author: Claude
Date: 2026-02-28
"""

import copy
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    """训练配置"""
    batch_size: int = 64
    learning_rate: float = 1e-3
    num_epochs: int = 100
    early_stop_patience: int = 10
    device: str = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    seed: int = 42
    log_interval: int = 100


class Trainer:
    """通用训练器"""

    def __init__(
        self,
        model: nn.Module,
        config: TrainConfig
    ):
        self.model = model
        self.config = config

        self.device = torch.device(config.device)
        self.model.to(self.device)

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            verbose=True
        )

        self.train_losses = []
        self.val_losses = []

    def train_epoch(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        epoch: int = 0,
    ) -> float:
        """训练一个 epoch，带 batch 级进度条反馈。

        Args:
            train_loader: 训练数据加载器。
            criterion: 损失函数。
            epoch: 当前 epoch 编号（用于进度条标题）。

        Returns:
            该 epoch 的平均样本损失。
        """
        self.model.train()
        total_loss = 0.0
        current_lr = self.optimizer.param_groups[0]["lr"]

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d}",
            leave=False,
            unit="batch",
        )
        for batch in pbar:
            x, y = batch
            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()

            if hasattr(self.model, "forward_with_aux"):
                pred, _ = self.model.forward_with_aux(x)
            else:
                pred = self.model(x)

            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            batch_loss = loss.item()
            total_loss += batch_loss * x.size(0)
            pbar.set_postfix(batch_loss=f"{batch_loss:.4f}", lr=f"{current_lr:.2e}")

        return total_loss / len(train_loader.dataset)

    @torch.no_grad()
    def evaluate(
        self,
        val_loader: DataLoader,
        criterion: nn.Module
    ) -> float:
        """评估模型"""
        self.model.eval()
        total_loss = 0

        for batch in val_loader:
            x, y = batch
            x = x.to(self.device)
            y = y.to(self.device)

            if hasattr(self.model, "forward_with_aux"):
                pred, _ = self.model.forward_with_aux(x)
            else:
                pred = self.model(x)

            loss = criterion(pred, y)
            total_loss += loss.item() * x.size(0)

        return total_loss / len(val_loader.dataset)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        save_path: Optional[Path] = None,
        resume_from: Optional[Path] = None
    ) -> Dict[str, list]:
        """
        完整训练流程

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            criterion: 损失函数
            save_path: 模型保存路径
            resume_from: 从该路径加载 checkpoint 继续训练

        Returns:
            训练历史
        """
        start_epoch = 0
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        # 加载 checkpoint
        if resume_from and Path(resume_from).exists():
            checkpoint = torch.load(resume_from, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            if "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

            self.train_losses = checkpoint.get("train_losses", [])
            self.val_losses = checkpoint.get("val_losses", [])
            start_epoch = len(self.train_losses)
            best_val_loss = min(self.val_losses) if self.val_losses else float("inf")
            best_state = {
                "model": checkpoint["model_state_dict"].copy(),
                "optimizer": checkpoint.get("optimizer_state_dict", self.optimizer.state_dict()),
                "scheduler": checkpoint.get("scheduler_state_dict", self.scheduler.state_dict()),
                "epoch": start_epoch,
            }
            logger.info(
                f"Resumed from {resume_from} at epoch {start_epoch}, "
                f"historical best_val_loss={best_val_loss:.6f}"
            )

        if start_epoch >= self.config.num_epochs:
            logger.warning(
                f"start_epoch ({start_epoch}) >= num_epochs ({self.config.num_epochs}), "
                f"no additional training will run. Increase --num_epochs to continue."
            )

        for epoch in tqdm(range(start_epoch, self.config.num_epochs), desc="Training", unit="epoch"):
            train_loss = self.train_epoch(train_loader, criterion, epoch=epoch + 1)
            self.train_losses.append(train_loss)

            # 验证
            val_loss = self.evaluate(val_loader, criterion)
            self.val_losses.append(val_loss)

            # 学习率调度
            self.scheduler.step(val_loss)

            logger.info(
                f"Epoch {epoch+1}/{self.config.num_epochs} - "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
            )

            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {
                    "model": copy.deepcopy(self.model.state_dict()),
                    "optimizer": copy.deepcopy(self.optimizer.state_dict()),
                    "scheduler": copy.deepcopy(self.scheduler.state_dict()),
                    "epoch": epoch + 1,
                }
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stop_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        # 恢复最佳模型
        if best_state is not None:
            self.model.load_state_dict(best_state["model"])

        # 保存完整 checkpoint（模型 / 优化器 / 调度器状态均对应 best epoch）
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_dict = {
                "model_state_dict": self.model.state_dict(),
                "config": self.config,
                "train_losses": self.train_losses,
                "val_losses": self.val_losses,
            }
            if best_state is not None:
                save_dict["optimizer_state_dict"] = best_state["optimizer"]
                save_dict["scheduler_state_dict"] = best_state["scheduler"]
            else:
                save_dict["optimizer_state_dict"] = self.optimizer.state_dict()
                save_dict["scheduler_state_dict"] = self.scheduler.state_dict()
            torch.save(save_dict, save_path)
            logger.info(f"Model saved to {save_path}")

        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": best_val_loss
        }


class DSDGTrainer(Trainer):
    """DSDG 模型专用训练器"""

    def __init__(
        self,
        model: nn.Module,
        config: TrainConfig,
        prototype_bank: Optional[Dict] = None
    ):
        super().__init__(model, config)
        self.prototype_bank = prototype_bank

    def _move_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Move tensor batch to training device."""
        return {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }

    def _forward_batch(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward one DSDG batch。

        Returns:
            pred: 归一化空间预测，shape (B, pred_len)。
            norm_target: 与 pred 同一归一化空间的目标序列，用于计算训练损失。
            aux: 包含 norm_stats 等辅助信息的字典。
        """
        pred, aux = self.model.forward_with_aux(
            load_seq=batch["load_seq"],
            temp_seq=batch["temp_seq"],
            load_len=batch["load_len"],
            temp_len=batch["temp_len"],
            prototype_candidates=batch["prototype_candidates"],
            prototype_num=batch["prototype_num"],
            industry_id=batch["industry_id"],
            calendar_feat=batch["calendar_feat"],
        )
        # 用与输入相同的 norm_stats 对 target 做归一化，保证损失在归一化空间对称计算。
        # RevIN 公式：norm = (x - mean) / std，若有 affine 则再做 x * weight + bias。
        mean, std, weight, bias = aux["norm_stats"]
        target = batch["target_seq"]                     # (B, pred_len)
        norm_target = (target - mean.squeeze(-1)) / std.squeeze(-1)
        if weight is not None and bias is not None:
            norm_target = norm_target * weight + bias
        return pred, norm_target, aux

    @staticmethod
    def _denorm_pred(
        pred: torch.Tensor,
        norm_stats: Tuple,
    ) -> torch.Tensor:
        """将归一化空间预测值还原到原始量纲。

        反归一化链（与 RevIN1D 前向完全对称）：
          1. 逆 affine（若有）：pred = (pred - bias) / weight
          2. 逆 z-score：pred = pred * std + mean

        Args:
            pred: 归一化预测，shape (B, pred_len)
            norm_stats: (mean, std, weight, bias)
              - mean, std: shape (B, 1, 1)
              - weight, bias: shape (1, 1) 或 None（无 affine 时）

        Returns:
            原始量纲预测，shape (B, pred_len)
        """
        mean, std, weight, bias = norm_stats
        mean = mean.squeeze(-1)   # (B, 1)
        std = std.squeeze(-1)     # (B, 1)
        if weight is not None and bias is not None:
            pred = (pred - bias) / weight
        return pred * std + mean

    def train_epoch(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        epoch: int = 0,
    ) -> float:
        """训练一个 DSDG epoch，每隔 config.log_interval 个 batch 打印一次进度。

        Args:
            train_loader: 训练数据加载器。
            criterion: 损失函数。
            epoch: 当前 epoch 编号（用于进度条标题）。

        Returns:
            该 epoch 的平均样本损失。
        """
        self.model.train()
        total_loss = 0.0
        current_lr = self.optimizer.param_groups[0]["lr"]

        total_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader):
            batch = self._move_batch(batch)
            self.optimizer.zero_grad()

            pred, norm_target, aux = self._forward_batch(batch)
            loss = criterion(pred, norm_target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            batch_loss = loss.item()
            total_loss += batch_loss * batch["target_seq"].size(0)

            if (batch_idx + 1) % self.config.log_interval == 0 or (batch_idx + 1) == total_batches:
                logger.info(
                    "Epoch %03d [%d/%d]  loss=%.4f  lr=%.2e",
                    epoch, batch_idx + 1, total_batches, batch_loss, current_lr,
                )

        return total_loss / len(train_loader.dataset)

    @torch.no_grad()
    def evaluate(
        self,
        val_loader: DataLoader,
        criterion: nn.Module
    ) -> float:
        """评估 DSDG 模型"""
        self.model.eval()
        total_loss = 0.0

        for batch in val_loader:
            batch = self._move_batch(batch)
            pred, norm_target, aux = self._forward_batch(batch)
            loss = criterion(pred, norm_target)
            total_loss += loss.item() * batch["target_seq"].size(0)

        return total_loss / len(val_loader.dataset)

    @torch.no_grad()
    def collect_interpretability_data(
        self,
        data_loader: DataLoader,
        max_batches: int = 20,
    ) -> Dict[str, np.ndarray]:
        """
        收集模型内部表示，用于可解释性分析。

        收集字段：
        - gate_2:        Gate2 逐维门值 (N, hidden_dim)，反映各样本时序/先验融合比例
        - prior_vec:     Gate1 注意力加权先验向量 (N, proto_dim)，代表模型选用的行业形态
        - prior_repr:    prior_vec 投影后的隐空间表示 (N, hidden_dim)，可用于行业聚类分析
        - temporal_repr: 双流时序编码最终表示 (N, hidden_dim)，可做 t-SNE/UMAP 分布可视化

        Args:
            data_loader: 数据加载器。
            max_batches: 最多处理的 batch 数（控制采样规模）。

        Returns:
            字段名 -> numpy 数组的字典，N 为实际采集样本总数。
        """
        self.model.eval()

        keys = ["gate_2", "prior_vec", "prior_repr", "temporal_repr"]
        buffers: Dict[str, List[np.ndarray]] = {k: [] for k in keys}

        for batch_idx, batch in enumerate(data_loader):
            if batch_idx >= max_batches:
                break
            batch = self._move_batch(batch)
            _, _, aux = self._forward_batch(batch)

            for k in keys:
                tensor = aux.get(k)
                if tensor is not None:
                    buffers[k].append(tensor.detach().cpu().numpy())

        return {
            k: np.concatenate(v, axis=0) if v else np.array([])
            for k, v in buffers.items()
        }


def train_dsdg(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
    prototype_bank: Optional[Dict] = None,
    save_path: Optional[Path] = None
) -> Dict:
    """
    训练 DSDG 模型

    Args:
        model: DSDG 模型
        train_loader: 训练集 DataLoader
        val_loader: 验证集 DataLoader
        config: 训练配置
        prototype_bank: 原型库
        save_path: 模型保存路径

    Returns:
        训练历史
    """
    trainer = DSDGTrainer(model, config, prototype_bank)

    # 损失函数（归一化空间 MAE，与评估指标 MAPE 对齐）
    criterion = nn.L1Loss()

    # 训练
    history = trainer.train(train_loader, val_loader, criterion, save_path)

    return history


