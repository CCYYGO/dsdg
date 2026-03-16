"""
行业原型特征提取模块 (AIPL - Adaptive Industry Prototype Learning)

本模块负责：
1. 用户级标幺化 - 消除量纲，聚焦用电形态
2. 行业+日类型条件原型 P_{j,r} - 基于标幺化曲线
3. 原型质量验证 - DTW 相似度分析

Author: Claude
Date: 2026-02-28
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

from tqdm import tqdm
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class IndustryPrototype:
    """行业原型数据结构"""
    industry: str
    day_type: str  # "Workday" / "Saturday" / "Sunday" / "Holiday_8"... "Holiday_16"
    prototype: np.ndarray  # shape: (24,) - 24小时标幺化负荷曲线
    n_users: int
    volatility: float  # 波动指数 (std/mean)


class PrototypeExtractor:
    """行业原型提取器 - 基于标幺化曲线"""

    def __init__(
        self,
        load_df: pd.DataFrame,
        industry_df: pd.DataFrame,
        daytype_col: str = "day_type_group"
    ):
        """
        初始化原型提取器

        Args:
            load_df: 负荷数据 DataFrame
            industry_df: 行业数据 DataFrame
            daytype_col: 日类型列名
        """
        self.load_df = load_df
        self.industry_df = industry_df
        self.daytype_col = daytype_col

        # 合并数据
        self._merged = load_df.merge(industry_df, on="user_code", how="left")

    def normalize_user_load(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        逐日曲线 z-score 归一化（per-day-curve instance normalization）。

        对每条 (user_code, biz_date) 24h 负荷曲线独立做 zero-mean / unit-variance，
        与模型侧 TemporalEncoder 的 InstanceNorm 语义完全一致，使原型和查询向量
        处于同一归一化空间，保证 Gate1 点积注意力的量纲有效性。

        Args:
            df: 含 user_code、biz_date、hour、load 列的负荷 DataFrame。

        Returns:
            添加了 normalized_load 列的 DataFrame（原行顺序保留）。
        """
        df = df.copy()

        # 按 (user_code, biz_date) 分组计算各条日曲线的均值和标准差
        grp = df.groupby(["user_code", "biz_date"])["load"]
        curve_mean = grp.transform("mean")
        curve_std = grp.transform("std").fillna(0.0)

        # 标准差为 0 的曲线（全零或全常数）退化为零向量，与 InstanceNorm 行为一致
        curve_std = curve_std.clip(lower=1e-8)

        df["normalized_load"] = (df["load"] - curve_mean) / curve_std

        logger.info(
            "Per-day-curve z-score normalization applied: "
            "mean=%.4f, std=%.4f",
            float(df["normalized_load"].mean()),
            float(df["normalized_load"].std()),
        )
        return df

    def extract_daytype_prototypes(
        self,
        train_only: bool = True,
        train_end_date: str = "2024-06-01"
    ) -> Dict[Tuple[str, str], IndustryPrototype]:
        """
        提取行业+日类型条件原型 P_{j,r}

        基于标幺化曲线，提取每个行业在每种日类型下的典型用电形态

        Args:
            train_only: 是否仅使用训练集数据
            train_end_date: 训练集结束日期

        Returns:
            (行业, 日类型) -> 原型 的字典
        """
        logger.info(
            "Extracting industry-daytype conditional prototypes "
            "(per-day-curve z-score normalized)..."
        )

        df = self._merged.copy()

        # 训练集筛选（避免信息泄露）
        if train_only:
            df = df[df["biz_date"] < train_end_date]
            logger.info(f"Using training data only: {train_end_date} cutoff")

        # 添加日类型列
        if self.daytype_col not in df.columns:
            logger.warning(f"Daytype column '{self.daytype_col}' not found, skipping")
            return {}

        # 逐日曲线 z-score 归一化，与模型 TemporalEncoder 的 InstanceNorm 对齐
        df = self.normalize_user_load(df)

        prototypes = {}

        industries = df["行业一级标签"].dropna().unique()
        daytypes = df[self.daytype_col].dropna().unique()

        for industry in industries:
            for daytype in daytypes:
                mask = (
                    (df["行业一级标签"] == industry) &
                    (df[self.daytype_col] == daytype)
                )
                subset = df[mask]

                # 样本量过少时跳过（至少需要覆盖一条完整日曲线 × 多用户）
                if len(subset) < 10:
                    logger.warning(f"Skipping industry {industry}, daytype {daytype} due to insufficient data: {len(subset)} samples")
                    continue

                # 条件原型：z-score 归一化曲线按小时取均值，保留形态信息
                hourly_pattern = subset.groupby("hour")["normalized_load"].mean()

                # 确保是24小时
                if len(hourly_pattern) < 24:
                    logger.warning(f"Skipping industry {industry}, daytype {daytype} due to insufficient data: {len(hourly_pattern)} hours")
                    continue

                prototype_values = hourly_pattern.sort_index().values

                n_users = subset["user_code"].nunique()

                # z-score 空间均值≈0，改用标准差直接衡量各曲线离散程度
                volatility = float(subset["normalized_load"].std())

                key = (str(industry), str(daytype))
                prototypes[key] = IndustryPrototype(
                    industry=str(industry),
                    day_type=str(daytype),
                    prototype=prototype_values,
                    n_users=n_users,
                    volatility=volatility
                )

        logger.info(f"Extracted {len(prototypes)} industry-daytype prototypes")
        return prototypes

    def compute_prototype_similarity_dtw(
        self,
        prototypes: Dict[Tuple[str, str], IndustryPrototype]
    ) -> Tuple[np.ndarray, List[str]]:
        """
        计算原型之间的 DTW 相似度

        Args:
            prototypes: 原型字典

        Returns:
            (相似度矩阵, 标签列表)
        """
        try:
            from dtaidistance import dtw
        except ImportError:
            logger.warning("dtaidistance not installed, using fallback")
            return self._compute_cosine_similarity(prototypes)

        keys = list(prototypes.keys())
        n = len(keys)

        # 计算 DTW 距离矩阵
        distances = np.zeros((n, n))

        for i in tqdm(range(n), desc="Computing DTW similarity"):
            for j in range(i + 1, n):
                vec_i = prototypes[keys[i]].prototype.astype(np.float64)
                vec_j = prototypes[keys[j]].prototype.astype(np.float64)

                dist = dtw.distance(vec_i, vec_j)
                distances[i, j] = dist
                distances[j, i] = dist

        # 转换为相似度 (归一化)
        max_dist = distances.max()
        if max_dist > 0:
            similarity = 1 - (distances / max_dist)
        else:
            similarity = 1 - distances

        np.fill_diagonal(similarity, 1.0)

        # 生成标签（保留完整 day_type，避免 Holiday_8~Holiday_16 被首字母掩盖）
        labels = [self._format_prototype_label(k[0], k[1]) for k in keys]

        logger.info(f"DTW similarity matrix computed: {similarity.shape}")
        return similarity, labels

    def _compute_cosine_similarity(
        self,
        prototypes: Dict[Tuple[str, str], IndustryPrototype]
    ) -> Tuple[np.ndarray, List[str]]:
        """余弦相似度（备选方案）"""
        from sklearn.metrics.pairwise import cosine_similarity

        keys = list(prototypes.keys())
        vectors = np.array([prototypes[k].prototype for k in keys])
        similarity = cosine_similarity(vectors)
        labels = [self._format_prototype_label(k[0], k[1]) for k in keys]

        return similarity, labels

    @staticmethod
    def _format_prototype_label(industry: str, day_type: str) -> str:
        """
        格式化原型标签。

        保留完整 day_type 信息，避免节假日细分标签（Holiday_8~Holiday_16）被折叠。
        """
        industry_part = str(industry)[:10]
        day_type_part = str(day_type)
        return f"{industry_part}_{day_type_part}"

    def compute_reconstruction_error(
        self,
        prototypes: Dict[Tuple[str, str], IndustryPrototype]
    ) -> pd.DataFrame:
        """
        用条件原型重构用户标幺化曲线，计算重构误差

        Args:
            prototypes: 条件原型字典

        Returns:
            重构误差 DataFrame
        """
        logger.info("Computing prototype reconstruction error (z-score space, MAE metric)...")

        df = self._merged.copy()
        df = self.normalize_user_load(df)

        if self.daytype_col not in df.columns:
            logger.warning("Daytype column not found")
            return pd.DataFrame()

        # 保证 hour 为 int，避免 "0"~"23" 字符串导致后续 reindex(range(24)) 全空
        df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
        df = df.dropna(subset=["hour"])
        df["hour"] = df["hour"].astype(int)

        # 1) 用户元信息（按 user_code, day_type 保留，避免把多日类型用户压成单一类型）
        user_meta = (
            df[["user_code", "行业一级标签", self.daytype_col]]
            .dropna(subset=["行业一级标签", self.daytype_col])
            .drop_duplicates(subset=["user_code", self.daytype_col])
            .rename(columns={"行业一级标签": "industry", self.daytype_col: "day_type"})
        )

        # 2) 计算用户-日类型模式矩阵：(n_user_daytype, 24)
        user_hourly = (
            df.groupby(["user_code", self.daytype_col, "hour"], as_index=False)["normalized_load"]
            .mean()
        )
        user_pattern = user_hourly.pivot(
            index=["user_code", self.daytype_col],
            columns="hour",
            values="normalized_load"
        )
        user_pattern = user_pattern.reindex(columns=range(24))
        user_pattern = user_pattern.dropna(axis=0, how="any")
        if user_pattern.empty:
            logger.warning("No complete 24-hour user-daytype pattern for reconstruction error.")
            return pd.DataFrame(columns=["user_code", "industry", "day_type", "mae"])

        # 3) 拼接元信息，仅保留有完整24小时模式的用户-日类型样本
        user_pattern = user_pattern.reset_index()
        user_pattern = user_pattern.rename(columns={self.daytype_col: "day_type"})
        merged = user_pattern.merge(user_meta, on=["user_code", "day_type"], how="inner")
        if merged.empty:
            logger.warning("No valid user-daytype metadata after pattern merge.")
            return pd.DataFrame(columns=["user_code", "industry", "day_type", "mae"])

        # 4) 构建原型 DataFrame（扁平为 p_0 ... p_23）
        proto_rows = []
        for (industry, daytype), proto in prototypes.items():
            values = np.asarray(proto.prototype, dtype=np.float32)
            if values.shape[0] != 24:
                continue
            row = {"industry": str(industry), "day_type": str(daytype)}
            row.update({f"p_{h}": float(values[h]) for h in range(24)})
            proto_rows.append(row)

        if not proto_rows:
            logger.warning("No valid 24-hour prototypes for reconstruction error.")
            return pd.DataFrame(columns=["user_code", "industry", "day_type", "mae"])

        proto_df = pd.DataFrame(proto_rows)

        # 5) 将用户模式与对应原型按 (industry, day_type) 对齐
        merged = merged.merge(proto_df, on=["industry", "day_type"], how="inner")
        if merged.empty:
            logger.warning("No matched (industry, day_type) between users and prototypes.")
            return pd.DataFrame(columns=["user_code", "industry", "day_type", "mae"])

        # 6) 向量化计算 MAE（z-score 空间均值≈0，MAPE 分母不稳定，改用 MAE）
        user_cols = list(range(24))
        proto_cols = [f"p_{h}" for h in range(24)]

        user_mat = merged[user_cols].to_numpy(dtype=np.float32)
        proto_mat = merged[proto_cols].to_numpy(dtype=np.float32)

        mae_vec = np.mean(np.abs(user_mat - proto_mat), axis=1)
        merged["mae"] = mae_vec

        error_df = merged[["user_code", "industry", "day_type", "mae"]].copy()
        logger.info(
            "Reconstruction error computed for %d users: mean_mae=%.4f",
            len(error_df),
            float(error_df["mae"].mean()),
        )
        return error_df

    def save_prototypes(
        self,
        prototypes: Dict,
        output_path: Path
    ) -> None:
        """保存原型到文件"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {}
        for key, proto in prototypes.items():
            data[f"{key[0]}_{key[1]}"] = {
                "industry": proto.industry,
                "day_type": proto.day_type,
                "prototype": proto.prototype.tolist(),
                "n_users": proto.n_users,
                "volatility": float(proto.volatility)
            }

        import json
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"Prototypes saved to {output_path}")


def run_prototype_extraction(
    data_dir: Path,
    output_dir: Path,
    train_end_date: str = "2024-06-01"
) -> Dict:
    """
    运行完整的原型提取流程

    Args:
        data_dir: 数据目录
        output_dir: 输出目录
        train_end_date: 训练集结束日期

    Returns:
        提取结果摘要
    """
    from src.data.auditor import DataAuditor
    from src.visualization.plots import DataVisualizer

    # 加载数据
    auditor = DataAuditor(data_dir)
    load_df = auditor.load_df
    industry_df = auditor.industry_df

    # 添加日类型特征
    load_df = auditor.add_day_type_feature(load_df)

    # 提取条件原型
    extractor = PrototypeExtractor(load_df, industry_df)
    prototypes = extractor.extract_daytype_prototypes(
        train_only=True,
        train_end_date=train_end_date
    )

    # 保存原型
    extractor.save_prototypes(prototypes, output_dir / "industry_prototypes_by_daytype.json")

    # 计算 DTW 相似度
    similarity, labels = extractor.compute_prototype_similarity_dtw(prototypes)
    np.save(output_dir / "prototype_similarity_matrix_dtw.npy", similarity)

    # 绘制相似度热力图
    visualizer = DataVisualizer(output_dir)
    # 使用简化的热力图绘制
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(similarity, xticklabels=labels, yticklabels=labels,
                cmap="RdYlBu_r", vmin=0, vmax=1, ax=ax)
    ax.set_title("DTW-based Prototype Similarity (Industry-Daytype)")
    plt.xticks(rotation=45, ha='right', fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(output_dir / "fig_prototype_similarity_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 计算重构误差
    error_df = extractor.compute_reconstruction_error(prototypes)
    error_df.to_csv(output_dir / "prototype_reconstruction_errors.csv", index=False)

    results = {
        "n_prototypes": len(prototypes),
        "reconstruction_mean_mae": float(error_df["mae"].mean()),
        "reconstruction_median_mae": float(error_df["mae"].median())
    }

    logger.info(f"Phase 1 completed: {results}")
    return results


if __name__ == "__main__":
    from src.utils.config import setup_logging

    setup_logging()
    data_dir = Path("../data")
    output_dir = Path("../data/prototype_outputs")
    run_prototype_extraction(data_dir, output_dir)
