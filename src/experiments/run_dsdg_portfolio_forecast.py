"""
DSDG 组合预测入口脚本（支持单日与日期区间）。

功能：
- 加载训练好的 DSDG 作为预测引擎；
- 对代理全量用户逐户推理；
- 按小时聚合为公司级负荷预测。
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Tuple

from src.inference.dsdg_engine import DSDGPortfolioEngine
from src.utils.config import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Run DSDG portfolio forecast")
    parser.add_argument("--data_dir", type=str, default="../data")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--summary_path", type=str, required=True)
    parser.add_argument("--prototype_path", type=str, default=None)
    parser.add_argument("--target_date", type=str, default=None, help="Forecast date in YYYY-MM-DD")
    parser.add_argument("--forecast_start_date", type=str, default=None, help="Forecast start date in YYYY-MM-DD")
    parser.add_argument("--forecast_end_date", type=str, default=None, help="Forecast end date in YYYY-MM-DD")
    parser.add_argument("--output_dir", type=str, default="../experiments/portfolio_forecast")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _resolve_forecast_range(args: argparse.Namespace) -> Tuple[str, str]:
    """
    解析预测日期范围。

    支持两种调用方式：
    - 单日：`target_date`
    - 区间：`forecast_start_date + forecast_end_date`
    """
    has_single_day = args.target_date is not None
    has_range = args.forecast_start_date is not None or args.forecast_end_date is not None

    if has_single_day and has_range:
        raise ValueError("Please use either target_date or forecast_start_date/forecast_end_date.")
    if has_single_day:
        return args.target_date, args.target_date
    if args.forecast_start_date is None or args.forecast_end_date is None:
        raise ValueError("Please provide both forecast_start_date and forecast_end_date.")
    return args.forecast_start_date, args.forecast_end_date


def main() -> None:
    """
    CLI 入口。

    输出文件：
    - 单日：`user_forecast_<date>.csv` / `portfolio_forecast_<date>.csv`
    - 区间：`user_forecast_<start>_to_<end>.csv` / `portfolio_forecast_<start>_to_<end>.csv`
    """
    args = parse_args()
    forecast_start_date, forecast_end_date = _resolve_forecast_range(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=output_dir / "log" / f"portfolio_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    # 初始化推理引擎（会自动恢复模型结构和权重）。
    engine = DSDGPortfolioEngine(
        data_dir=Path(args.data_dir),
        checkpoint_path=Path(args.checkpoint_path),
        summary_path=Path(args.summary_path),
        prototype_path=Path(args.prototype_path) if args.prototype_path else None,
        device=args.device,
    )
    # 核心推理流程：逐户预测 -> 分时聚合。
    user_df, portfolio_df = engine.forecast_portfolio_for_range(
        start_date=forecast_start_date,
        end_date=forecast_end_date,
    )

    output_suffix = (
        forecast_start_date
        if forecast_start_date == forecast_end_date
        else f"{forecast_start_date}_to_{forecast_end_date}"
    )
    user_path = output_dir / f"user_forecast_{output_suffix}.csv"
    portfolio_path = output_dir / f"portfolio_forecast_{output_suffix}.csv"
    user_df.to_csv(user_path, index=False, encoding="utf-8-sig")
    portfolio_df.to_csv(portfolio_path, index=False, encoding="utf-8-sig")

    logger.info("Saved user-level forecast to: %s", user_path)
    logger.info("Saved portfolio-level forecast to: %s", portfolio_path)
    logger.info(
        "Forecast completed: users=%d, days=%d, hours=%d",
        user_df["user_code"].nunique(),
        user_df["target_date"].nunique(),
        len(portfolio_df),
    )


if __name__ == "__main__":
    main()
