"""
独立 DSDG 训练脚本。

职责边界：
- 仅负责 DSDG 训练与产物输出；
- 不包含 AIPL 原型提取流程（由独立脚本预构建）。
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

from src.data.dsdg_dataloader import DSDGDataConfig, DSDGDataModule
from src.models.dsdg import DSDGModel, ModelConfig
from src.training.trainer import DSDGTrainer, TrainConfig
from src.utils.config import set_random_seed, setup_logging
from src.visualization.plots import DataVisualizer

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """
    解析命令行参数。

    参数分组：
    - 数据切分参数（成对 start/end）
    - 窗口参数（21/7/pred_len）
    - 训练参数
    - 模型参数
    """
    parser = argparse.ArgumentParser(description="Run standalone DSDG experiment")

    parser.add_argument("--data_dir", type=str, default="../data")
    parser.add_argument("--output_dir", type=str, default="../experiments/outputs_dsdg")
    parser.add_argument("--prototype_path", type=str, default="../experiments/outputs/phase_1_aipl/industry_prototypes_by_daytype.json")
    parser.add_argument("--industry_index_path", type=str, default="../data/industry_index.json", help="行业→idx 映射文件路径（由 build_industry_index 生成）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    # Paired split dates
    parser.add_argument("--train_start_date", type=str, default="2023-01-01")
    parser.add_argument("--train_end_date", type=str, default="2024-06-01")
    parser.add_argument("--val_start_date", type=str, default="2024-06-01")
    parser.add_argument("--val_end_date", type=str, default="2024-07-01")
    parser.add_argument("--test_start_date", type=str, default="2024-07-01")
    parser.add_argument("--test_end_date", type=str, default=None)

    # Window configuration
    parser.add_argument("--load_history_days", type=int, default=21)
    parser.add_argument("--temp_history_days", type=int, default=7)
    parser.add_argument("--pred_len", type=int, default=24)
    parser.add_argument("--min_history_hours", type=int, default=24)
    parser.add_argument("--max_users", type=int, default=None)

    # Training configuration
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--gate_stat_batches", type=int, default=20)
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to checkpoint for resuming training")
    parser.add_argument("--log_interval", type=int, default=100, help="单个 epoch 内每隔多少个 batch 打印一次训练进度")

    # Model configuration
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--industry_emb_dim", type=int, default=16)
    parser.add_argument("--calendar_hidden_dim", type=int, default=32)
    parser.add_argument("--disable_revin", action="store_true")

    return parser.parse_args()


def run_dsdg_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    """
    执行 DSDG 独立训练流程并保存产物。

    输出包括：
    - 最优 checkpoint
    - 收敛曲线
    - gate 分布图
    - summary（用于后续推理引擎恢复配置）
    """
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) 构建数据管线配置
    data_config = DSDGDataConfig(
        train_start_date=args.train_start_date,
        train_end_date=args.train_end_date,
        val_start_date=args.val_start_date,
        val_end_date=args.val_end_date,
        test_start_date=args.test_start_date,
        test_end_date=args.test_end_date,
        load_history_days=args.load_history_days,
        temp_history_days=args.temp_history_days,
        pred_len=args.pred_len,
        min_history_hours=args.min_history_hours,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_users=args.max_users,
        industry_index_path=args.industry_index_path,
    )
    # 2) 构建 train/val/test loader
    data_module = DSDGDataModule(
        data_dir=data_dir,
        config=data_config,
        prototype_path=Path(args.prototype_path) if args.prototype_path else None,
    )
    train_loader, val_loader, test_loader = data_module.build_dataloaders()

    # 3) 构建模型配置并实例化 DSDG
    model_config = ModelConfig(
        pred_len=args.pred_len,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        industry_emb_dim=args.industry_emb_dim,
        calendar_dim=data_module.calendar_dim,
        calendar_hidden_dim=args.calendar_hidden_dim,
        prototype_dim=data_module.prototype_dim,
        num_industries=data_module.num_industries,
        use_revin=not args.disable_revin,
    )
    model = DSDGModel(model_config)

    # 4) 构建训练器配置
    train_config = TrainConfig(
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        early_stop_patience=args.early_stop_patience,
        device=args.device,
        seed=args.seed,
        log_interval=args.log_interval,
    )
    trainer = DSDGTrainer(model=model, config=train_config)

    # 5) 启动训练
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=nn.L1Loss(),
        save_path=output_dir / "checkpoints" / "dsdg_best.pt",
        resume_from=args.checkpoint_path,
    )

    # 6) 保存训练可视化产物
    visualizer = DataVisualizer(output_dir)
    visualizer.plot_training_convergence(
        train_losses=history["train_losses"],
        val_losses=history["val_losses"],
        labels=["DSDG"],
        save_name="fig_dsdg_training_convergence.png",
    )

    # 7) 提取验证集内部表示，供可解释性分析
    interp_data = trainer.collect_interpretability_data(val_loader, max_batches=args.gate_stat_batches)
    if interp_data["gate_2"].size > 0:
        visualizer.plot_gate_distribution(
            gate_values=interp_data["gate_2"],
            save_name="fig_dsdg_gate2_distribution.png",
        )

    # 8) 导出训练摘要，推理阶段可据此恢复关键配置和索引映射
    summary = {
        "best_val_loss": float(history["best_val_loss"]),
        "n_train_samples": len(train_loader.dataset),
        "n_val_samples": len(val_loader.dataset),
        "n_test_samples": len(test_loader.dataset),
        "data_config": data_config.__dict__,
        "model_config": model_config.__dict__,
        "industry_to_id": data_module.industry_to_id,
    }
    with open(output_dir / "dsdg_experiment_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    """CLI 入口。"""
    args = parse_args()
    set_random_seed(args.seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(log_file=Path(args.output_dir) / "log" / f"dsdg_{timestamp}.log")

    summary = run_dsdg_experiment(args)
    logger.info("Standalone DSDG experiment finished: %s", summary)


if __name__ == "__main__":
    main()
