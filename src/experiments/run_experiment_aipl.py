"""
AIPL 相关实验运行脚本（不包含 DSDG 训练）

当前支持：
1. Phase 0: 数据审计与EDA
2. Phase 1: AIPL原型提取

Usage:
    python -m src.experiments.run_experiment_aipl --phase 0
    python -m src.experiments.run_experiment_aipl --phase 1
    python -m src.experiments.run_experiment_aipl --phase all

Author: Claude
Date: 2026-02-28
"""

import argparse
import logging
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.utils.config import setup_logging, set_random_seed
from src.data.auditor import DataAuditor
from src.features.prototype import PrototypeExtractor
from src.visualization.plots import DataVisualizer

logger = logging.getLogger(__name__)

# 数据管道与调用关系见: docs/data_pipeline.md


def run_phase_0(data_dir: Path, output_dir: Path) -> None:
    """
    Phase 0: 数据审计与EDA

    做什么: 加载数据，进行基本统计分析，绘制探索性图表
    为什么: 建立对数据的完整认知，为后续实验奠定基础
    产出: data_audit_basic.json, 行业分布图, 大盘趋势图, 滞后相关性图
    """
    logger.info("=" * 60)
    logger.info("Starting Phase 0: Data Audit & EDA")
    logger.info("=" * 60)

    # 加载数据
    auditor = DataAuditor(data_dir)

    # 基本统计
    stats = auditor.basic_statistics()
    logger.info(f"Data stats: {stats['n_users']} users, {stats['n_records']} records")

    # 保存统计信息
    output_dir.mkdir(parents=True, exist_ok=True)

    import json
    with open(output_dir / "data_audit_basic.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # 行业分布统计
    industry_dist = auditor.industry_distribution()
    industry_dist.to_csv(output_dir / "industry_distribution.csv", index=False, encoding="utf-8-sig")

    # 可视化
    visualizer = DataVisualizer(output_dir)
    visualizer.plot_industry_distribution(industry_dist)

    # 绘制大盘日趋势
    load_df = auditor.load_df
    daily_load = load_df.groupby("biz_date").agg(
        load_sum=("load", "sum"),
        load_mean=("load", "mean"),
        n_records=("load", "count")
    ).reset_index()
    daily_load["dayofweek"] = pd.to_datetime(daily_load["biz_date"]).dt.dayofweek
    visualizer.plot_portfolio_daily_trend(daily_load)

    # 滞后相关性分析
    visualizer.plot_lag_correlation(load_df)

    # 行业日模式对比
    visualizer.plot_industry_daily_pattern(load_df, auditor.industry_df)

    # 行业日类型模式对比 (工作日 vs 周末 vs 节假日)
    load_df_with_daytype = auditor.add_day_type_feature()
    visualizer.plot_industry_daily_pattern_by_daytype(
        load_df_with_daytype, auditor.industry_df
    )
    logger.info("Industry-daytype pattern visualization added")

    logger.info("Phase 0 completed!")
    logger.info(f"Outputs saved to: {output_dir}")


def run_phase_1(data_dir: Path, output_dir: Path) -> None:
    """
    Phase 1: AIPL原型提取（基于标幺化曲线）

    做什么:
    1. 对每个用户做标幺化（消除量纲，聚焦用电形态）
    2. 提取行业+日类型条件原型 P_{j,r}
    3. 计算 DTW 相似度和重构误差

    为什么: 为 DSDG 提供行业级别的先验知识
    产出: industry_prototypes_by_daytype.json, DTW相似度热力图, 重构误差
    """
    logger.info("=" * 60)
    logger.info("Starting Phase 1: AIPL Prototype Extraction (Normalized)")
    logger.info("=" * 60)

    # 加载数据
    auditor = DataAuditor(data_dir)
    load_df = auditor.load_df
    industry_df = auditor.industry_df

    # 添加日类型特征
    load_df = auditor.add_day_type_feature(load_df)

    # 提取行业+日类型条件原型（基于标幺化曲线）
    extractor = PrototypeExtractor(load_df, industry_df)
    prototypes = extractor.extract_daytype_prototypes(
        train_only=True,
        train_end_date="2024-06-01"
    )

    # 保存条件原型
    extractor.save_prototypes(prototypes, output_dir / "industry_prototypes_by_daytype.json")

    # 计算 DTW 相似度
    similarity, labels = extractor.compute_prototype_similarity_dtw(prototypes)
    np.save(output_dir / "prototype_similarity_matrix_dtw.npy", similarity)

    # 绘制 DTW 相似度热力图
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(similarity, xticklabels=labels, yticklabels=labels,
                cmap="RdYlBu_r", vmin=0, vmax=1, ax=ax)
    ax.set_title("DTW-based Prototype Similarity (Industry-Daytype)", fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()
    plt.savefig(output_dir / "fig_prototype_similarity_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 计算重构误差（基于标幺化曲线）
    error_df = extractor.compute_reconstruction_error(prototypes)
    error_df.to_csv(output_dir / "prototype_reconstruction_errors.csv", index=False)

    logger.info(f"Prototype reconstruction error: mean={error_df['mape'].mean():.2f}%")

    logger.info("Phase 1 completed!")
    logger.info(f"Outputs saved to: {output_dir}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Run experiment pipeline")

    # 通用参数
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["0", "1"],
        help="Experiment phase to run"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="../data",
        help="Data directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../experiments/outputs",
        help="Output directory"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    # 设置随机种子
    set_random_seed(args.seed)

    # 设置日志
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(args.output_dir) / "log" / f"experiment_{timestamp}.log"
    setup_logging(log_file=log_file)

    # 配置
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    logger.info(f"Running experiment phase: {args.phase}")
    logger.info(f"Data directory: {data_dir}")
    logger.info(f"Output directory: {output_dir}")

    # 根据 phase 执行
    phase_map = {
        "0": lambda: run_phase_0(data_dir, output_dir / "phase_0_eda"),
        "1": lambda: run_phase_1(data_dir, output_dir / "phase_1_aipl"),
    }

    if args.phase == "all":
        # 执行所有阶段
        for phase in ["0", "1"]:
            phase_map[phase]()
    else:
        phase_map[args.phase]()

    logger.info("=" * 60)
    logger.info("Experiment pipeline completed!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
