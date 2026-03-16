"""Training framework for comparison group baseline models.

Provides CompareTrainer with early stopping and rolling D+1 prediction.
"""

import copy
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.compare_dataloader import StandardScaler, get_test_input

logger = logging.getLogger(__name__)


class CompareTrainer:
    """Trainer for comparison-group models.

    Args:
        device: Torch device string ('mps', 'cuda', 'cpu').
        lr: Adam learning rate.
        epochs: Maximum training epochs.
        patience: Early stopping patience (by val loss).
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        device: str = "cpu",
        lr: float = 1e-3,
        epochs: int = 100,
        patience: int = 10,
        seed: int = 42,
    ) -> None:
        self.device = torch.device(device)
        self.lr = lr
        self.epochs = epochs
        self.patience = patience
        self.seed = seed

    def _seed(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

    def train(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Path,
    ) -> nn.Module:
        """Train model with early stopping; save best checkpoint.

        Args:
            model: PyTorch model with the standard forward(x) interface.
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            save_path: Path to save best model weights (.pt).

        Returns:
            Model loaded with best (lowest val loss) weights.
        """
        self._seed()
        save_path.parent.mkdir(parents=True, exist_ok=True)

        model = model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.L1Loss()

        best_val_loss = float("inf")
        no_improve = 0
        best_state = copy.deepcopy(model.state_dict())

        for epoch in range(1, self.epochs + 1):
            # --- train ---
            model.train()
            train_losses = []
            for x, y in train_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                optimizer.zero_grad()
                pred = model(x)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            train_loss = float(np.mean(train_losses))

            # --- validate ---
            val_loss = self._evaluate(model, val_loader, criterion)

            if epoch % 10 == 0 or epoch == 1:
                logger.info(
                    "Epoch %d/%d  train_loss=%.4f  val_loss=%.4f",
                    epoch,
                    self.epochs,
                    train_loss,
                    val_loss,
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                torch.save(best_state, save_path)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    logger.info(
                        "Early stopping at epoch %d (best val_loss=%.4f)",
                        epoch,
                        best_val_loss,
                    )
                    break

        model.load_state_dict(best_state)
        logger.info("Training complete. Best val_loss=%.4f", best_val_loss)
        return model

    def _evaluate(
        self, model: nn.Module, loader: DataLoader, criterion: nn.Module
    ) -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                y = y.to(self.device)
                pred = model(x)
                losses.append(criterion(pred, y).item())
        return float(np.mean(losses)) if losses else float("inf")

    def predict_rolling(
        self,
        model: nn.Module,
        full_df: pd.DataFrame,
        scaler: StandardScaler,
        test_start: str,
        test_end: str,
        lookback_hours: int,
        pred_len: int = 24,
    ) -> pd.DataFrame:
        """Rolling D+1 prediction over the test date range.

        For each day D in [test_start, test_end]:
            - Input: actual observed data for [D-lookback_hours : D-1 23:00]
            - Output: model forecast for D 00:00 ~ D 23:00, in original scale

        Args:
            model: Trained model.
            full_df: Raw (un-normalised) merged DataFrame (date_time, load, TMP).
            scaler: Fitted StandardScaler.
            test_start: First prediction date string (e.g. '2024-08-01').
            test_end: Last prediction date string (e.g. '2024-09-30').
            lookback_hours: Input sequence length.
            pred_len: Forecast horizon (hours per day).

        Returns:
            DataFrame with columns [date_time, forecast_load], one row per hour.
        """
        model = model.to(self.device)
        model.eval()

        start_date = pd.Timestamp(test_start)
        end_date = pd.Timestamp(test_end)
        prediction_dates = pd.date_range(start_date, end_date, freq="D")

        records = []
        with torch.no_grad():
            for pred_date in prediction_dates:
                x = get_test_input(full_df, scaler, pred_date, lookback_hours)
                x = x.to(self.device)
                pred_norm = model(x).squeeze(0).cpu().numpy()  # (pred_len,)
                pred_load = scaler.inverse_transform_load(pred_norm)  # original scale

                hours = pd.date_range(pred_date, periods=pred_len, freq="h")
                for ts, val in zip(hours, pred_load):
                    records.append({"date_time": ts, "forecast_load": float(val)})

        result = pd.DataFrame(records)
        logger.info(
            "Rolling prediction complete: %d rows, %s to %s",
            len(result),
            result["date_time"].min(),
            result["date_time"].max(),
        )
        return result
