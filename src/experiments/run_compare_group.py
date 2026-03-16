"""End-to-end experiment runner for comparison group baselines.

Trains GRU, TCN, Autoformer, and Informer on aggregated load data and
saves rolling D+1 forecasts to experiments/outputs/compare_group/.

Usage:
    python -m src.experiments.run_compare_group
"""

import logging
import sys
from pathlib import Path

import torch

# --- Project root on sys.path ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]

from src.data.compare_dataloader import CompareDataConfig, build_dataloaders
from src.models.compare_models import (
    CompareAutoformer,
    CompareGRU,
    CompareInformer,
    CompareTCN,
)
from src.training.compare_trainer import CompareTrainer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "outputs" / "compare_group"
CHECKPOINT_DIR = PROJECT_ROOT / "experiments" / "checkpoints" / "compare_group"
LOG_DIR = PROJECT_ROOT / "experiments" / "outputs" / "log"

LOAD_PATH = str(DATA_ROOT / "truth_agg_data.feather")
TEMP_PATH = str(DATA_ROOT / "temperature.feather")

N_FEATURES = 2
PRED_LEN = 24
LOOKBACK_HOURS = 168  # 7 days

# Models registry: name → callable that returns an nn.Module
MODEL_REGISTRY = {
    "GRU": lambda: CompareGRU(n_features=N_FEATURES, hidden_dim=128, num_layers=2,
                               pred_len=PRED_LEN, dropout=0.1),
    "TCN": lambda: CompareTCN(n_features=N_FEATURES, channels=64, kernel_size=3,
                               pred_len=PRED_LEN, dropout=0.1),
    "Autoformer": lambda: CompareAutoformer(n_features=N_FEATURES, d_model=128,
                                             n_heads=4, pred_len=PRED_LEN, dropout=0.1),
    "Informer": lambda: CompareInformer(n_features=N_FEATURES, d_model=128, n_heads=4,
                                         n_layers=2, pred_len=PRED_LEN, dropout=0.1),
}


def _get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / "compare_group.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="a"),
        ],
    )


def run_one_model(model_name: str, trainer: CompareTrainer) -> None:
    """Train a single model and save its rolling-forecast output.

    Args:
        model_name: Key in MODEL_REGISTRY (e.g. 'GRU').
        trainer: Configured CompareTrainer instance.
    """
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Model: %s", model_name)
    logger.info("=" * 60)

    config = CompareDataConfig(
        load_path=LOAD_PATH,
        temp_path=TEMP_PATH,
        train_start_date="2023-01-01",
        train_end_date="2024-06-30",
        val_start_date="2024-07-01",
        val_end_date="2024-07-31",
        test_start_date="2024-08-01",
        test_end_date="2024-09-30",
        lookback_hours=LOOKBACK_HOURS,
        pred_len=PRED_LEN,
        batch_size=64,
        num_workers=0,
    )

    train_loader, val_loader, scaler, full_df = build_dataloaders(config)

    model = MODEL_REGISTRY[model_name]()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Model parameters: %d", n_params)

    save_path = CHECKPOINT_DIR / f"{model_name}_best.pt"
    model = trainer.train(model, train_loader, val_loader, save_path=save_path)

    result_df = trainer.predict_rolling(
        model=model,
        full_df=full_df,
        scaler=scaler,
        test_start=config.test_start_date,
        test_end=config.test_end_date,
        lookback_hours=LOOKBACK_HOURS,
        pred_len=PRED_LEN,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{model_name}.feather"
    result_df.reset_index(drop=True).to_feather(out_path)
    logger.info("Saved forecast → %s  (%d rows)", out_path, len(result_df))


def main() -> None:
    _setup_logging()
    logger = logging.getLogger(__name__)

    device = _get_device()
    logger.info("Device: %s", device)

    trainer = CompareTrainer(
        device=device,
        lr=1e-3,
        epochs=100,
        patience=10,
        seed=42,
    )

    for model_name in MODEL_REGISTRY:
        run_one_model(model_name, trainer)

    logger.info("All models complete. Results in %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
