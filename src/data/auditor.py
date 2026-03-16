"""
数据加载与审计模块 (Data Loading and Auditing)

本模块负责：
1. 加载原始 feather 数据
2. 数据质量检查与审计
3. 基础统计分析

Author: Claude
Date: 2026-02-28
"""

import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
import json

import pandas as pd
import numpy as np

# 配置日志
logger = logging.getLogger(__name__)


def _map_day_type_group(day_type_code: int) -> str:
    """
    将 day_type 编码映射为更细粒度的分组标签。

    规则：
    - 0~5: Workday
    - 6: Saturday
    - 7: Sunday
    - 8~16: Holiday_<code>（每类节假日/春节前后窗口单独保留）
    """
    if day_type_code <= 5:
        return "Workday"
    if day_type_code == 6:
        return "Saturday"
    if day_type_code == 7:
        return "Sunday"
    return f"Holiday_{day_type_code}"


class DataAuditor:
    """数据审计器，负责加载和检查数据质量"""

    def __init__(self, data_dir: Path):
        """
        初始化数据审计器

        Args:
            data_dir: 数据目录路径
        """
        self.data_dir = Path(data_dir)
        self.load_data_path = self.data_dir / "data_his_load.feather"
        self.industry_path = self.data_dir / "user_industry.feather"
        self._load_df: Optional[pd.DataFrame] = None
        self._industry_df: Optional[pd.DataFrame] = None

    @property
    def load_df(self) -> pd.DataFrame:
        """延迟加载负荷数据"""
        if self._load_df is None:
            logger.info(f"Loading load data from {self.load_data_path}")
            self._load_df = pd.read_feather(self.load_data_path)
            logger.info(f"Load data shape: {self._load_df.shape}")
        return self._load_df

    @property
    def industry_df(self) -> pd.DataFrame:
        """延迟加载行业数据"""
        if self._industry_df is None:
            logger.info(f"Loading industry data from {self.industry_path}")
            self._industry_df = pd.read_feather(self.industry_path)
            logger.info(f"Industry data shape: {self._industry_df.shape}")
        return self._industry_df

    def basic_statistics(self) -> Dict:
        """
        计算数据基本统计信息

        Returns:
            包含基本统计信息的字典
        """
        df = self.load_df
        stats = {
            "n_users": df["user_code"].nunique(),
            "n_records": len(df),
            "date_range": {
                "min": str(df["biz_date"].min()),
                "max": str(df["biz_date"].max())
            },
            "n_dates": df["biz_date"].nunique(),
            "n_hours": df["hour"].nunique(),
            "hours": sorted(df["hour"].unique().tolist()),
            "load_stats": {
                "min": float(df["load"].min()),
                "max": float(df["load"].max()),
                "mean": float(df["load"].mean()),
                "std": float(df["load"].std())
            }
        }

        # 用户级别统计
        user_stats = df.groupby("user_code")["load"].agg(["mean", "std", "count"])
        stats["user_load_stats"] = {
            "mean_of_user_means": float(user_stats["mean"].mean()),
            "mean_of_user_stds": float(user_stats["std"].mean()),
            "std_of_user_means": float(user_stats["mean"].std()),
            "min_user_mean": float(user_stats["mean"].min()),
            "max_user_mean": float(user_stats["mean"].max())
        }

        logger.info(f"Basic statistics computed: {stats['n_users']} users, {stats['n_records']} records")
        return stats

    def industry_distribution(self) -> pd.DataFrame:
        """
        统计行业分布

        Returns:
            行业分布统计 DataFrame
        """
        merged = self.load_df.merge(
            self.industry_df,
            on="user_code",
            how="left"
        )

        industry_stats = merged.groupby("行业一级标签").agg(
            n_users=("user_code", "nunique"),
            n_records=("biz_date", "count"),
            mean_load=("load", "mean")
        ).reset_index()

        industry_stats["pct_users"] = industry_stats["n_users"] / industry_stats["n_users"].sum() * 100

        logger.info(f"Industry distribution computed: {len(industry_stats)} industries")
        return industry_stats

    def get_user_industry_map(self) -> pd.DataFrame:
        """
        获取用户-行业映射表

        Returns:
            用户行业映射 DataFrame
        """
        return self.industry_df.copy()

    def add_day_type_feature(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        为负荷数据添加日类型特征

        Args:
            df: 负荷数据 DataFrame，如果为 None 则使用 load_df

        Returns:
            添加了日类型特征的 DataFrame
        """
        if df is None:
            df = self.load_df.copy()
        else:
            df = df.copy()

        # 尝试导入 day_type 工具
        try:
            from src.utils.day_type import generate_day_type
        except ImportError:
            logger.warning("Could not import day_type tool, using simple weekday")
            df["day_type"] = pd.to_datetime(df["biz_date"]).dt.weekday + 1
            df["day_type_group"] = df["day_type"].apply(
                lambda x: _map_day_type_group(int(x))
            )
            return df

        # 优化：提取唯一日期，避免重复计算
        df["biz_date"] = pd.to_datetime(df["biz_date"])
        unique_dates = df[["biz_date"]].drop_duplicates().copy()

        # 仅对唯一日期生成日类型
        unique_dates["day_type"] = unique_dates["biz_date"].apply(
            lambda x: generate_day_type(x.strftime("%Y-%m-%d"))
        )

        # 仅对唯一日类型进行分组
        unique_dates["day_type_group"] = unique_dates["day_type"].apply(
            lambda x: _map_day_type_group(int(x))
        )

        # 将结果合并回原始 DataFrame
        df = df.merge(unique_dates, on="biz_date", how="left")

        # 恢复原始日期格式
        df["biz_date"] = df["biz_date"].dt.strftime("%Y-%m-%d")

        logger.info(f"Day type feature added: {df['day_type_group'].value_counts().to_dict()}")
        return df

    def save_statistics(self, output_dir: Path) -> None:
        """
        保存统计信息到文件

        Args:
            output_dir: 输出目录
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存基本统计
        stats = self.basic_statistics()
        stats_path = output_dir / "data_audit_basic.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        logger.info(f"Statistics saved to {stats_path}")

        # 保存行业分布
        industry_dist = self.industry_distribution()
        industry_path = output_dir / "industry_distribution.csv"
        industry_dist.to_csv(industry_path, index=False, encoding="utf-8-sig")
        logger.info(f"Industry distribution saved to {industry_path}")


def run_audit(data_dir: Path, output_dir: Path) -> None:
    """
    运行完整的数据审计流程

    Args:
        data_dir: 数据目录
        output_dir: 输出目录
    """
    auditor = DataAuditor(data_dir)
    auditor.save_statistics(output_dir)
    logger.info("Data audit completed!")


if __name__ == "__main__":
    from src.utils.config import setup_logging

    setup_logging()
    data_dir = Path("../data")
    output_dir = Path("../data/audit_outputs")
    run_audit(data_dir, output_dir)
