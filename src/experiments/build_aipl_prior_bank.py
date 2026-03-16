"""
预构建 AIPL 行业先验库脚本。

用途：
- 在 DSDG 训练前离线提取行业-日类型原型；
- 将原型与质量评估结果固化到文件，供训练/推理复用。
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np

from src.data.auditor import DataAuditor
from src.features.prototype import PrototypeExtractor
from src.utils.config import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """解析先验库构建参数。"""
    parser = argparse.ArgumentParser(description="Build AIPL prior bank")
    parser.add_argument("--data_dir", type=str, default="../data")
    parser.add_argument("--output_dir", type=str, default="../experiments/aipl_prior_bank")
    parser.add_argument("--train_end_date", type=str, default="2024-06-01")
    parser.add_argument("--daytype_col", type=str, default="day_type_group")
    return parser.parse_args()


def build_aipl_prior_bank(
    data_dir: Path,
    output_dir: Path,
    train_end_date: str,
    daytype_col: str = "day_type_group",
) -> Dict[str, Any]:
    """
    构建并保存 AIPL 行业先验库。

    产物：
    - `industry_prototypes_by_daytype.json`
    - `prototype_similarity_matrix_dtw.npy`
    - `prototype_reconstruction_errors.csv`
    - `aipl_prior_bank_summary.json`
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) 加载原始数据并补充 day_type 特征
    auditor = DataAuditor(data_dir)
    load_df = auditor.add_day_type_feature(auditor.load_df)
    industry_df = auditor.industry_df

    # 2) 提取行业-日类型条件原型
    extractor = PrototypeExtractor(load_df, industry_df, daytype_col=daytype_col)
    prototypes = extractor.extract_daytype_prototypes(
        train_only=True,
        train_end_date=train_end_date,
    )
    extractor.save_prototypes(prototypes, output_dir / "industry_prototypes_by_daytype.json")

    # 3) 计算原型间 DTW 相似度
    similarity, labels = extractor.compute_prototype_similarity_dtw(prototypes)
    np.save(output_dir / "prototype_similarity_matrix_dtw.npy", similarity)

    # 4) 计算用户曲线被原型重构时的误差
    errors = extractor.compute_reconstruction_error(prototypes)
    errors.to_csv(output_dir / "prototype_reconstruction_errors.csv", index=False)

    summary = {
        "n_prototypes": len(prototypes),
        "prototype_dim": int(len(next(iter(prototypes.values())).prototype)) if prototypes else 0,
        "reconstruction_mean_mae": float(errors["mae"].mean()) if not errors.empty else None,
        "reconstruction_median_mae": float(errors["mae"].median()) if not errors.empty else None,
        "labels": labels,
    }
    with open(output_dir / "aipl_prior_bank_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    """CLI 入口。"""
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    setup_logging(log_file=Path(args.output_dir) / "log" / f"aipl_prior_{timestamp}.log")

    summary = build_aipl_prior_bank(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        train_end_date=args.train_end_date,
        daytype_col=args.daytype_col,
    )
    logger.info("AIPL prior bank built: %s", summary)


if __name__ == "__main__":
    main()
