"""Aggregated-level data loader for comparison group experiments.

Supports GRU, TCN, Autoformer, Informer baselines trained on
truth_agg_data.feather + temperature.feather.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


@dataclass
class CompareDataConfig:
    """Configuration for comparison group data loading.

    Attributes:
        load_path: Path to truth_agg_data.feather (columns: date_time, load).
        temp_path: Path to temperature.feather (columns: date_time, TMP).
        train_start_date: Start of training window (inclusive).
        train_end_date: End of training window (inclusive, by day).
        val_start_date: Start of validation window (inclusive).
        val_end_date: End of validation window (inclusive, by day).
        test_start_date: First PREDICTION date (inclusive).
        test_end_date: Last prediction date (inclusive, by day).
        lookback_hours: Number of historical hours used as input.
        pred_len: Number of hours to predict (one day = 24).
        batch_size: DataLoader batch size.
        num_workers: DataLoader worker count.
    """

    load_path: str
    temp_path: str
    train_start_date: str = "2023-01-01"
    train_end_date: str = "2024-06-30"
    val_start_date: str = "2024-07-01"
    val_end_date: str = "2024-07-31"
    test_start_date: str = "2024-08-01"
    test_end_date: str = "2024-09-30"
    lookback_hours: int = 168  # 7 days
    pred_len: int = 24
    batch_size: int = 64
    num_workers: int = 0


class StandardScaler:
    """Simple Z-score scaler fitted on 1-D or 2-D arrays.

    Args:
        mean: Per-feature mean (shape: n_features).
        std: Per-feature standard deviation (shape: n_features).
    """

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "StandardScaler":
        """Fit scaler on x (n_samples, n_features) or (n_samples,)."""
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def inverse_transform_load(self, x: np.ndarray) -> np.ndarray:
        """Inverse-transform only the load feature (index 0)."""
        return x * self.std_[0] + self.mean_[0]


class SlidingWindowDataset(Dataset):
    """Sliding-window dataset over a 2-D feature array.

    Args:
        data: Array of shape (T, n_features), already normalised.
        lookback: Input sequence length.
        pred_len: Target sequence length (load values only, feature 0).
        stride: Step between consecutive windows (default 1).
    """

    def __init__(
        self,
        data: np.ndarray,
        lookback: int,
        pred_len: int,
        stride: int = 1,
    ) -> None:
        self.data = data.astype(np.float32)
        self.lookback = lookback
        self.pred_len = pred_len
        self.stride = stride
        total = lookback + pred_len
        self.indices = list(range(0, len(data) - total + 1, stride))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.indices[idx]
        x = self.data[start : start + self.lookback]  # (lookback, n_feat)
        y = self.data[
            start + self.lookback : start + self.lookback + self.pred_len, 0
        ]  # (pred_len,) — load only
        return torch.from_numpy(x), torch.from_numpy(y)


def _load_merged(config: CompareDataConfig) -> pd.DataFrame:
    """Load and merge load + temperature DataFrames.

    Returns:
        DataFrame with columns [date_time, load, TMP] sorted by date_time.
    """
    load_df = pd.read_feather(config.load_path)[["date_time", "load"]]
    temp_df = pd.read_feather(config.temp_path)[["date_time", "TMP"]]

    load_df["date_time"] = pd.to_datetime(load_df["date_time"])
    temp_df["date_time"] = pd.to_datetime(temp_df["date_time"])

    df = pd.merge(load_df, temp_df, on="date_time", how="left")
    df = df.sort_values("date_time").reset_index(drop=True)
    df["TMP"] = df["TMP"].ffill().bfill()
    return df


def build_dataloaders(
    config: CompareDataConfig,
) -> Tuple[DataLoader, DataLoader, StandardScaler, pd.DataFrame]:
    """Build train/val DataLoaders and return scaler + full DataFrame.

    The scaler is fitted on the training portion only.  The full DataFrame
    is returned for use during rolling test-set prediction.

    Args:
        config: Data configuration.

    Returns:
        (train_loader, val_loader, scaler, full_df)
    """
    df = _load_merged(config)
    logger.info(
        "Loaded merged data: %d rows, range %s to %s",
        len(df),
        df["date_time"].min(),
        df["date_time"].max(),
    )

    # --- date boundaries ---
    train_start = pd.Timestamp(config.train_start_date)
    train_end = pd.Timestamp(config.train_end_date) + pd.Timedelta(hours=23)
    val_start = pd.Timestamp(config.val_start_date)
    val_end = pd.Timestamp(config.val_end_date) + pd.Timedelta(hours=23)

    feat_cols = ["load", "TMP"]

    # Fit scaler on train only
    train_mask = (df["date_time"] >= train_start) & (df["date_time"] <= train_end)
    train_raw = df.loc[train_mask, feat_cols].values
    scaler = StandardScaler().fit(train_raw)
    logger.info(
        "Scaler fitted: load mean=%.2f std=%.2f | TMP mean=%.2f std=%.2f",
        scaler.mean_[0],
        scaler.std_[0],
        scaler.mean_[1],
        scaler.std_[1],
    )

    # Normalise full array
    all_norm = scaler.transform(df[feat_cols].values).astype(np.float32)
    df_norm = df.copy()
    df_norm[feat_cols] = all_norm

    # --- Train dataset ---
    train_data = df_norm.loc[train_mask, feat_cols].values
    train_ds = SlidingWindowDataset(train_data, config.lookback_hours, config.pred_len)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    logger.info("Train dataset: %d samples", len(train_ds))

    # --- Val dataset ---
    val_mask = (df["date_time"] >= val_start) & (df["date_time"] <= val_end)
    val_data = df_norm.loc[val_mask, feat_cols].values
    val_ds = SlidingWindowDataset(val_data, config.lookback_hours, config.pred_len)
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    logger.info("Val dataset: %d samples", len(val_ds))

    return train_loader, val_loader, scaler, df


def get_test_input(
    df: pd.DataFrame,
    scaler: StandardScaler,
    prediction_date: pd.Timestamp,
    lookback_hours: int,
) -> torch.Tensor:
    """Return a single input tensor for rolling D+1 prediction.

    Args:
        df: Full raw DataFrame (load, TMP columns).
        scaler: Fitted scaler.
        prediction_date: The day D whose hours 00:00-23:00 we want to predict.
        lookback_hours: Number of past hours used as input.

    Returns:
        Tensor of shape (1, lookback_hours, 2).
    """
    end_ts = prediction_date - pd.Timedelta(hours=1)  # last hour of D-1
    start_ts = end_ts - pd.Timedelta(hours=lookback_hours - 1)

    mask = (df["date_time"] >= start_ts) & (df["date_time"] <= end_ts)
    window = df.loc[mask, ["load", "TMP"]].values

    if len(window) < lookback_hours:
        raise ValueError(
            f"Not enough data for prediction date {prediction_date}: "
            f"expected {lookback_hours} rows, got {len(window)}"
        )

    window_norm = scaler.transform(window).astype(np.float32)
    return torch.from_numpy(window_norm).unsqueeze(0)  # (1, T, 2)
