"""
评估指标模块 (Evaluation Metrics)

提供多维度评估指标：
1. MAPE (Mean Absolute Percentage Error) - 主要指标
2. RMSE (Root Mean Square Error)
3. R² (R-squared)
4. 大盘指标（先求和后计算MAPE）

Author: Claude
Date: 2026-02-28
"""

import logging
from typing import Dict, Optional
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

logger = logging.getLogger(__name__)


@dataclass
class MetricsResult:
    """评估指标结果"""
    mape: float
    rmse: float
    mae: float
    r2: float
    n_samples: int


def calculate_mape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 1e-8
) -> float:
    """
    计算 MAPE (Mean Absolute Percentage Error)

    Args:
        y_true: 真实值
        y_pred: 预测值
        epsilon: 防止除零的小常数

    Returns:
        MAPE 值（百分比）
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 过滤掉真实值为0的样本
    mask = np.abs(y_true) > epsilon
    y_true_filtered = y_true[mask]
    y_pred_filtered = y_pred[mask]

    if len(y_true_filtered) == 0:
        return np.nan

    mape = np.mean(np.abs((y_true_filtered - y_pred_filtered) / y_true_filtered)) * 100
    return mape


def calculate_smape(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> float:
    """
    计算 Symmetric MAPE

    Args:
        y_true: 真实值
        y_pred: 预测值

    Returns:
        sMAPE 值（百分比）
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2

    mask = denominator > 1e-8
    smape = np.mean(numerator[mask] / denominator[mask]) * 100
    return smape


def calculate_portfolio_mape(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> float:
    """
    计算大盘 MAPE（先求和后计算 MAPE）

    模拟实际业务场景：将所有用户的预测值求和，再与真实值求和比较

    Args:
        y_true: 真实值数组 (n_samples, n_users) 或 (n_samples,)
        y_pred: 预测值数组

    Returns:
        大盘 MAPE
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 如果是 2D，按时间步求和
    if y_true.ndim == 2:
        y_true_sum = y_true.sum(axis=1)
        y_pred_sum = y_pred.sum(axis=1)
    else:
        y_true_sum = y_true
        y_pred_sum = y_pred

    # 计算 MAPE
    mask = np.abs(y_true_sum) > 1e-8
    mape = np.mean(np.abs((y_true_sum[mask] - y_pred_sum[mask]) / y_true_sum[mask])) * 100

    return mape


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: Optional[list] = None
) -> Dict[str, float]:
    """
    计算多种评估指标

    Args:
        y_true: 真实值
        y_pred: 预测值
        metrics: 需要计算的指标列表，默认 ["mape", "rmse", "mae", "r2"]

    Returns:
        指标字典
    """
    if metrics is None:
        metrics = ["mape", "rmse", "mae", "r2", "smape", "portfolio_mape"]

    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    results = {}

    if "mape" in metrics:
        results["mape"] = calculate_mape(y_true, y_pred)

    if "smape" in metrics:
        results["smape"] = calculate_smape(y_true, y_pred)

    if "rmse" in metrics:
        results["rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))

    if "mae" in metrics:
        results["mae"] = mean_absolute_error(y_true, y_pred)

    if "r2" in metrics:
        results["r2"] = r2_score(y_true, y_pred)

    if "portfolio_mape" in metrics:
        results["portfolio_mape"] = calculate_portfolio_mape(y_true, y_pred)

    return results


def calculate_metrics_by_group(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray
) -> pd.DataFrame:
    """
    按分组计算指标

    Args:
        y_true: 真实值
        y_pred: 预测值
        groups: 分组标签

    Returns:
        包含各组指标的 DataFrame
    """
    results = []

    for group in np.unique(groups):
        mask = groups == group
        y_t = y_true[mask]
        y_p = y_pred[mask]

        metrics = calculate_metrics(y_t, y_p)
        metrics["group"] = group
        metrics["n_samples"] = len(y_t)

        results.append(metrics)

    return pd.DataFrame(results)


def evaluate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    prototype: Optional[np.ndarray] = None,
    static: Optional[np.ndarray] = None,
    model_type: str = "pytorch",
    is_portfolio: bool = False
) -> Dict[str, float]:
    """
    评估模型性能

    Args:
        model: 模型对象
        X: 输入特征
        y: 真实目标
        prototype: 原型特征（可选）
        static: 静态特征（可选）
        model_type: "pytorch" 或 "xgboost"
        is_portfolio: 是否计算大盘指标

    Returns:
        指标字典
    """
    if model_type == "pytorch":
        model.eval()
        with torch.no_grad():
            if prototype is not None and static is not None:
                X_tensor = torch.FloatTensor(X).to(model.device)
                proto_tensor = torch.FloatTensor(prototype).to(model.device)
                static_tensor = torch.FloatTensor(static).to(model.device)
                y_pred, _ = model(X_tensor, proto_tensor, static_tensor, reverse=True)
            else:
                X_tensor = torch.FloatTensor(X)
                y_pred = model(X_tensor)
            y_pred = y_pred.cpu().numpy().flatten()
    else:
        y_pred = model.predict(X).flatten()

    y_true = y.flatten()

    metrics = calculate_metrics(y_true, y_pred)

    # 添加大盘指标
    if is_portfolio:
        metrics["portfolio_mape"] = calculate_portfolio_mape(y_true, y_pred)

    return metrics
