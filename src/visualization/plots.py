"""
可视化模块 (Visualization)

提供论文所需的各种图表绘制功能：
1. 数据探索图表
2. 原型相关图表
3. 训练过程图表
4. 性能对比图表
5. 可解释性分析图表

Author: Claude
Date: 2026-02-28
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

# 使用无衬线字体，避免中文字体问题
import matplotlib.font_manager as fm

# 常见的中文字体列表，按优先级选择第一个可用字体
mac_fonts = ['Songti SC', 'SimHei', 'Arial Unicode MS', 'PingFang SC', 'Heiti TC','STHeiti',]
available_fonts = [f.name for f in fm.fontManager.ttflist]
for font in mac_fonts:
    if font in available_fonts:
        plt.rcParams['font.sans-serif'] = [font]
        break

plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题

logger = logging.getLogger(__name__)

# 行业中文转英文映射
INDUSTRY_NAME_MAP = {
    "交通运输（充电桩）": "Transport(CPS)",
    "交通运输（铁路轨道）": "Transport(Rail)",
    "农林牧渔": "Agriculture",
    "化学原料及化学制品": "Chemical",
    "医药制造业": "Pharma",
    "发电厂": "PowerPlant",
    "商业物业": "Commercial",
    "工艺品及其他制造业": "Crafts",
    "木材加工及制品和家具制造业": "Wood",
    "橡胶和塑料制品业": "RubberPlastic",
    "水利环保": "WaterEnv",
    "电信和其它信息传输服务业": "Telecom",
    "电气、电子设备制造业": "Electronics",
    "纺织加工业": "Textile",
    "通用及专用设备制造业": "Equipment",
    "造纸及纸制品业": "Paper",
    "金属冶炼制品产业": "Metallurgy",
    "非金属矿物制品业": "Nonmetal",
    "非金属矿物制品业（水泥）": "Cement",
    "非金属矿物制品业（陶瓷）": "Ceramics",
    "食品饮料": "FoodBeverage"
}


def get_industry_en_name(cn_name: str) -> str:
    """获取行业英文名称"""
    return INDUSTRY_NAME_MAP.get(cn_name, cn_name[:10])


# 学术配色（适合中文期刊，参考Nature/Science风格）
ACADEMIC_COLORS = [
    '#2878B5',  # 深蓝
    '#C82423',  # 深红
    '#54B345',  # 绿
    '#F8AC8C',  # 浅橙
    '#9AC9DB',  # 浅蓝
    '#FFBE7A',  # 浅黄
    '#8E44AD',  # 紫
    '#16A085',  # 青绿
    '#D35400',  # 橙红
    '#7F8C8D',  # 灰
]

# 细粒度日类型基础颜色（其余 Holiday_x 动态分配）
DAYTYPE_COLORS = {
    "Workday": "#2878B5",   # 蓝
    "Saturday": "#C82423",  # 红
    "Sunday": "#54B345",    # 绿
}

DAYTYPE_LABELS_ZH = {
    "Workday": "工作日(0-5)",
    "Saturday": "周六(6)",
    "Sunday": "周日(7)",
}

WEEKDAY_LABELS_ZH = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


@dataclass
class PlotConfig:
    """绘图配置"""
    fig_size: Tuple[int, int] = (12, 6)
    dpi: int = 150
    style: str = "seaborn-v0_8-whitegrid"
    color_palette: str = "husl"


class DataVisualizer:
    """数据可视化器"""

    def __init__(self, output_dir: Path, config: Optional[PlotConfig] = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or PlotConfig()

        plt.style.use(self.config.style)

    def plot_industry_distribution(
        self,
        industry_stats: pd.DataFrame,
        save_name: str = "fig_industry_distribution.png"
    ) -> None:
        """绘制行业分布图"""
        fig, ax = plt.subplots(figsize=self.config.fig_size)

        # 按用户数排序
        df = industry_stats.sort_values("n_users", ascending=True).copy()

        # 转换行业名称为英文
        # df["industry_en"] = df["行业一级标签"].apply(get_industry_en_name)
        df["industry_en"] = df["行业一级标签"]

        n = len(df)
        colors = [ACADEMIC_COLORS[i % len(ACADEMIC_COLORS)] for i in range(n)]
        bars = ax.barh(
            df["industry_en"],
            df["n_users"],
            color=colors,
            edgecolor='white',
            linewidth=0.5
        )

        # 添加数值标签
        for bar, pct in zip(bars, df["pct_users"]):
            ax.text(
                bar.get_width() + 5,
                bar.get_y() + bar.get_height()/2,
                f"{pct:.1f}%",
                va="center",
                fontsize=9
            )

        ax.set_xlabel("用户数量", fontsize=12)
        ax.set_ylabel("行业", fontsize=12)
        ax.set_title("行业用户数量分布", fontsize=14)

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Industry distribution plot saved to {save_name}")

    def plot_portfolio_daily_trend(
        self,
        daily_load: pd.DataFrame,
        save_name: str = "fig_portfolio_daily_trend.png"
    ) -> None:
        """绘制大盘日负荷趋势"""
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        # 日负荷趋势
        ax1 = axes[0]
        ax1.plot(daily_load["biz_date"], daily_load["load_sum"], linewidth=1, color=ACADEMIC_COLORS[0])
        ax1.set_xlabel("日期", fontsize=12)
        ax1.set_ylabel("总负荷（标幺化）", fontsize=12)
        ax1.set_title("大盘日负荷趋势（2023-2024）", fontsize=14)
        ax1.tick_params(axis="x", rotation=45)

        # 添加月份分隔标记
        ax1.grid(True, alpha=0.3)

        # 周内模式
        ax2 = axes[1]
        weekly_pattern = daily_load.groupby("dayofweek")["load_sum"].mean()
        bar_colors = [ACADEMIC_COLORS[0]] * 5 + [ACADEMIC_COLORS[1]] * 2  # 工作日/周末区分
        ax2.bar(range(7), weekly_pattern.values, color=bar_colors, alpha=0.85, edgecolor='white')
        ax2.set_xticks(range(7))
        ax2.set_xticklabels(WEEKDAY_LABELS_ZH, fontsize=10)
        ax2.set_xlabel("星期", fontsize=12)
        ax2.set_ylabel("平均负荷", fontsize=12)
        ax2.set_title("周内负荷模式", fontsize=14)
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Portfolio trend plot saved to {save_name}")

    def plot_lag_correlation(
        self,
        load_df: pd.DataFrame,
        lag_days: List[int] = [1, 2, 3, 4, 5, 6, 7],
        save_name: str = "fig_lag_correlation.png"
    ) -> None:
        """绘制滞后相关性分析"""
        # 计算各滞后天的相关系数
        correlations = []

        for lag in lag_days:
            df_shifted = load_df.copy()
            df_shifted["load_lag"] = df_shifted.groupby("user_code")["load"].shift(lag)
            valid_data = df_shifted.dropna(subset=["load", "load_lag"])
            corr = valid_data["load"].corr(valid_data["load_lag"])
            correlations.append(corr)

        fig, ax = plt.subplots(figsize=self.config.fig_size)

        colors = [ACADEMIC_COLORS[0]] * len(lag_days)
        # 标记 d-4
        if 4 in lag_days:
            idx = lag_days.index(4)
            colors[idx] = ACADEMIC_COLORS[1]

        bars = ax.bar(lag_days, correlations, color=colors, alpha=0.85, edgecolor='white')
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)

        # 标注 d-4
        idx_4 = lag_days.index(4)
        ax.annotate(
            "d-4\n（提前4日）",
            xy=(4, correlations[idx_4]),
            xytext=(5, correlations[idx_4] + 0.05),
            fontsize=10,
            color=ACADEMIC_COLORS[1],
            fontweight='bold'
        )

        ax.set_xlabel("滞后天数 (d-k)", fontsize=12)
        ax.set_ylabel("相关系数", fontsize=12)
        ax.set_title("负荷滞后相关性分析：r(d, d-k)", fontsize=14)
        ax.set_xticks(lag_days)
        ax.set_ylim(0, max(correlations) * 1.2)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Lag correlation plot saved to {save_name}")

    def plot_industry_daily_pattern(
        self,
        load_df: pd.DataFrame,
        industry_df: pd.DataFrame,
        top_n: int = 6,
        save_name: str = "fig_industry_daily_pattern.png"
    ) -> None:
        """绘制行业日负荷曲线对比"""
        # 合并数据
        merged = load_df.merge(industry_df, on="user_code")

        # 获取主要行业
        top_industries = (
            merged.groupby("行业一级标签")["user_code"]
            .nunique()
            .sort_values(ascending=False)
            .head(top_n)
            .index
            .tolist()
        )

        fig, ax = plt.subplots(figsize=self.config.fig_size)

        # 确保 hour 是整数类型（数据中是字符串）
        merged = merged.copy()
        merged["hour"] = merged["hour"].astype(int)

        for i, industry in enumerate(top_industries):
            industry_data = merged[merged["行业一级标签"] == industry]
            hourly_pattern = industry_data.groupby("hour")["load"].mean().sort_index()
            ax.plot(hourly_pattern.index, hourly_pattern.values,
                   label=industry, color=ACADEMIC_COLORS[i % len(ACADEMIC_COLORS)],
                   linewidth=2, marker='o', markersize=3)

        ax.set_xlabel("时刻（小时）", fontsize=12)
        ax.set_ylabel("平均负荷（标幺化）", fontsize=12)
        ax.set_title(f"主要行业日负荷曲线对比（Top {top_n}）", fontsize=14)
        ax.legend(loc="upper right", fontsize=9)
        ax.set_xticks(range(0, 24, 2))
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Industry daily pattern plot saved to {save_name}")

    def plot_industry_daily_pattern_by_daytype(
        self,
        load_df: pd.DataFrame,
        industry_df: pd.DataFrame,
        top_n: int = 4,
        save_name: str = "fig_industry_daytype_pattern.png"
    ) -> None:
        """绘制行业-细粒度日类型日负荷曲线对比。"""
        # 合并数据
        merged = load_df.merge(industry_df, on="user_code")

        # 确保有 day_type_group 列
        if "day_type_group" not in merged.columns:
            logger.warning("day_type_group column not found, skipping daytype plot")
            return

        # 确保 hour 是整数类型（数据中是字符串）
        merged["hour"] = merged["hour"].astype(int)

        # 获取主要行业
        # top_industries = (
        #     merged.groupby("行业一级标签")["user_code"]
        #     .nunique()
        #     .sort_values(ascending=False)
        #     .head(top_n)
        #     .index
        #     .tolist()
        # )
        industry_list = merged["行业一级标签"].unique().tolist()

        daytypes = sorted(
            merged["day_type_group"].dropna().unique().tolist(),
            key=self._daytype_sort_key
        )
        colors_daytype = self._build_daytype_color_map(daytypes)

        # 为每个行业创建一个子图 (21个行业使用 7x3 网格)
        n_industries = len(industry_list)
        n_cols = 3
        n_rows = (n_industries + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten()

        # for idx, industry in enumerate(top_industries):
        for idx, industry in enumerate(industry_list):
            ax = axes[idx]
            industry_data = merged[merged["行业一级标签"] == industry]

            for daytype in daytypes:
                daytype_data = industry_data[industry_data["day_type_group"] == daytype]
                if len(daytype_data) > 0:
                    hourly_pattern = daytype_data.groupby("hour")["load"].mean().sort_index()
                    ax.plot(hourly_pattern.index, hourly_pattern.values,
                           label=self._daytype_label(daytype), color=colors_daytype[daytype],
                           linewidth=2, marker='o', markersize=3)

            ax.set_xlabel("时刻（小时）", fontsize=10)
            ax.set_title(f"{industry}", fontsize=12, fontweight='bold')
            ax.legend(loc="upper right", fontsize=8)
            ax.set_xticks(range(0, 24, 4))
            ax.grid(True, alpha=0.3)

        # 隐藏多余的子图
        for idx in range(len(industry_list), len(axes)):
            axes[idx].axis('off')

        plt.suptitle("各行业细粒度日类型负荷曲线对比",
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Industry-daytype pattern plot saved to {save_name}")

    @staticmethod
    def _daytype_sort_key(daytype: str) -> int:
        """细粒度日类型排序：工作日->周六->周日->Holiday_8..Holiday_16。"""
        if daytype == "Workday":
            return 0
        if daytype == "Saturday":
            return 1
        if daytype == "Sunday":
            return 2
        if daytype.startswith("Holiday_"):
            try:
                code = int(daytype.split("_", maxsplit=1)[1])
                return 3 + code
            except ValueError:
                return 999
        return 998

    @staticmethod
    def _daytype_label(daytype: str) -> str:
        """生成日类型中文图例标签。"""
        if daytype in DAYTYPE_LABELS_ZH:
            return DAYTYPE_LABELS_ZH[daytype]
        if daytype.startswith("Holiday_"):
            return f"节假日({daytype.split('_', maxsplit=1)[1]})"
        return daytype

    @staticmethod
    def _build_daytype_color_map(daytypes: List[str]) -> Dict[str, str]:
        """为细粒度日类型构建颜色映射，Holiday_x 动态使用调色板。"""
        color_map: Dict[str, str] = {}
        holiday_daytypes = [d for d in daytypes if d.startswith("Holiday_")]
        holiday_palette = sns.color_palette("husl", max(1, len(holiday_daytypes))).as_hex()

        holiday_idx = 0
        for daytype in daytypes:
            if daytype in DAYTYPE_COLORS:
                color_map[daytype] = DAYTYPE_COLORS[daytype]
            elif daytype.startswith("Holiday_"):
                color_map[daytype] = holiday_palette[holiday_idx]
                holiday_idx += 1
            else:
                color_map[daytype] = "#7F8C8D"
        return color_map

    def plot_prototype_similarity_heatmap(
        self,
        similarity_matrix: np.ndarray,
        labels: List[str],
        save_name: str = "fig_prototype_similarity_heatmap.png"
    ) -> None:
        """绘制原型相似度热力图"""
        # 转换标签为英文
        # en_labels = [get_industry_en_name(l) for l in labels]
        # en_labels = labels

        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(
            similarity_matrix,
            xticklabels=labels,
            yticklabels=labels,
            annot=False,
            cmap="RdYlBu_r",
            vmin=0,
            vmax=1,
            ax=ax,
            cbar_kws={'label': 'Cosine Similarity'}
        )

        ax.set_title("Industry Prototype Similarity Matrix", fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Prototype similarity heatmap saved to {save_name}")

    def plot_training_convergence(
        self,
        train_losses: List[float],
        val_losses: List[float],
        labels: List[str] = None,
        save_name: str = "fig_training_convergence.png"
    ) -> None:
        """绘制训练收敛曲线对比"""
        fig, ax = plt.subplots(figsize=self.config.fig_size)

        if labels is None:
            labels = ["Model A", "Model B"]

        ax.plot(train_losses, label=f"{labels[0]} (Train)", linestyle="-", linewidth=2)
        ax.plot(val_losses, label=f"{labels[0]} (Val)", linestyle="--", linewidth=2)

        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Loss (MSE)", fontsize=12)
        ax.set_title("Training Convergence", fontsize=14)
        ax.legend()
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Training convergence plot saved to {save_name}")

    def plot_performance_by_industry(
        self,
        performance_df: pd.DataFrame,
        save_name: str = "fig_performance_by_industry.png"
    ) -> None:
        """绘制分行业性能对比"""
        fig, ax = plt.subplots(figsize=self.config.fig_size)

        df = performance_df.sort_values("mape", ascending=True).copy()
        df["industry_en"] = df["industry"].apply(get_industry_en_name)

        colors = ["green" if x < 15 else "orange" if x < 25 else "red" for x in df["mape"]]

        # ax.barh(df["industry_en"], df["mape"], color=colors, alpha=0.8, edgecolor='black')
        ax.barh(df["industry"], df["mape"], color=colors, alpha=0.8, edgecolor='black')
        ax.axvline(x=15, color="green", linestyle="--", linewidth=1, alpha=0.7, label="Good (<15%)")
        ax.axvline(x=25, color="orange", linestyle="--", linewidth=1, alpha=0.7, label="Fair (<25%)")

        ax.set_xlabel("MAPE (%)", fontsize=12)
        ax.set_ylabel("Industry", fontsize=12)
        ax.set_title("Prediction MAPE by Industry", fontsize=14)
        ax.legend()

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Performance by industry plot saved to {save_name}")

    def plot_gate_distribution(
        self,
        gate_values: np.ndarray,
        groups: Optional[np.ndarray] = None,
        group_names: Optional[List[str]] = None,
        save_name: str = "fig_gate_distribution.png"
    ) -> None:
        """绘制门控因子分布"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 整体分布
        ax1 = axes[0]
        ax1.hist(gate_values.flatten(), bins=50, color="steelblue", alpha=0.7, edgecolor="black")
        ax1.axvline(x=gate_values.mean(), color="red", linestyle="--",
                   linewidth=2, label=f"Mean: {gate_values.mean():.3f}")
        ax1.set_xlabel("Gate Value (g)", fontsize=12)
        ax1.set_ylabel("Frequency", fontsize=12)
        ax1.set_title("Gate Value Distribution", fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')

        # 按组分布
        if groups is not None and group_names is not None:
            ax2 = axes[1]
            data_to_plot = []
            for g in np.unique(groups):
                mask = groups == g
                data_to_plot.append(gate_values[mask].flatten())

            bp = ax2.boxplot(data_to_plot, labels=group_names, patch_artist=True)
            colors = plt.cm.viridis(np.linspace(0, 1, len(group_names)))
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)

            ax2.set_xlabel("Group", fontsize=12)
            ax2.set_ylabel("Gate Value (g)", fontsize=12)
            ax2.set_title("Gate Distribution by Industry Group", fontsize=14)
            ax2.tick_params(axis="x", rotation=45)
            ax2.grid(True, alpha=0.3, axis='y')
        else:
            axes[1].axis("off")

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Gate distribution plot saved to {save_name}")

    def plot_load_scale_distribution(
        self,
        user_means: np.ndarray,
        user_stds: np.ndarray,
        save_name: str = "fig_load_scale_distribution.png"
    ) -> None:
        """绘制用户负荷量纲分布"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 用户平均负荷分布
        ax1 = axes[0]
        ax1.hist(user_means, bins=50, color="steelblue", alpha=0.7, edgecolor="black")
        ax1.axvline(x=np.mean(user_means), color="red", linestyle="--",
                   linewidth=2, label=f"Mean: {np.mean(user_means):.3f}")
        ax1.set_xlabel("User Mean Load", fontsize=12)
        ax1.set_ylabel("Number of Users", fontsize=12)
        ax1.set_title("Distribution of User Mean Loads", fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')

        # 用户负荷标准差分布
        ax2 = axes[1]
        ax2.hist(user_stds, bins=50, color="coral", alpha=0.7, edgecolor="black")
        ax2.axvline(x=np.mean(user_stds), color="red", linestyle="--",
                   linewidth=2, label=f"Mean: {np.mean(user_stds):.3f}")
        ax2.set_xlabel("User Load Std", fontsize=12)
        ax2.set_ylabel("Number of Users", fontsize=12)
        ax2.set_title("Distribution of User Load Variability", fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Load scale distribution plot saved to {save_name}")


def save_metrics_table(
    metrics_dict: Dict,
    output_path: Path,
    format: str = "csv"
) -> None:
    """保存指标表格"""
    df = pd.DataFrame(metrics_dict).T

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "csv":
        df.to_csv(output_path, encoding="utf-8-sig")
    elif format == "json":
        df.to_json(output_path, orient="index", force_ascii=False, indent=2)

    logger.info(f"Metrics table saved to {output_path}")


class TestEvaluator:
    """测试集评估可视化器"""

    def __init__(self, output_dir: Path, config: Optional[PlotConfig] = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or PlotConfig()
        plt.style.use(self.config.style)

    def plot_forecast_comparison(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        dates: np.ndarray,
        n_days: int = 14,
        sample_user_idx: Optional[int] = None,
        save_name: str = "fig_test_forecast_comparison.png"
    ) -> None:
        """
        绘制测试集预测对比图（时序对比）

        Args:
            y_true: 真实值 (n_samples, 24) 或 (n_samples * 24,)
            y_pred: 预测值 (n_samples, 24) 或 (n_samples * 24,)
            dates: 日期数组 (n_samples,) - 每个样本对应的日期
            n_days: 展示的天数
            sample_user_idx: 样本索引（如果是多用户数据）
            save_name: 保存文件名
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # 判断输入格式
        if y_true.ndim == 1:
            # 展平数据：需要知道每个位置对应的日期和小时
            n_total = len(y_true)
            hours_per_day = 24
            n_samples = n_total // hours_per_day

            # 重建日期数组（每个样本对应一天）
            if len(dates) != n_samples:
                logger.warning(f"Date length ({len(dates)}) != expected samples ({n_samples}), using index")
                dates = np.array([f"Day-{i}" for i in range(n_samples)])

            # 绘制图表
            fig, ax = plt.subplots(figsize=(14, 6))

            # 获取唯一日期
            unique_dates = np.unique(dates)
            selected_dates = unique_dates[:min(n_days, len(unique_dates))]

            all_hours = []
            all_true = []
            all_pred = []

            for day_idx, date in enumerate(selected_dates):
                start_idx = day_idx * hours_per_day
                end_idx = start_idx + hours_per_day

                if end_idx > n_total:
                    break

                for h in range(hours_per_day):
                    hour_idx = start_idx + h
                    all_hours.append(f"{date[:10]}\n{h:02d}:00")
                    all_true.append(y_true[hour_idx])
                    all_pred.append(y_pred[hour_idx])
        else:
            # 2D 数据 (n_samples, 24)
            n_samples, n_hours = y_true.shape

            if len(dates) != n_samples:
                logger.warning(f"Date length ({len(dates)}) != n_samples ({n_samples}), using index")
                dates = np.array([f"Day-{i}" for i in range(n_samples)])

            unique_dates = np.unique(dates)
            selected_dates = unique_dates[:min(n_days, len(unique_dates))]

            # 创建日期到索引的映射
            date_to_idx = {d: i for i, d in enumerate(dates)}

            fig, ax = plt.subplots(figsize=(14, 6))

            all_hours = []
            all_true = []
            all_pred = []

            for date in selected_dates:
                sample_idx = date_to_idx.get(date)
                if sample_idx is None:
                    continue

                for h in range(y_true.shape[1]):
                    all_hours.append(f"{date[:10]}\n{h:02d}:00")
                    all_true.append(y_true[sample_idx, h])
                    all_pred.append(y_pred[sample_idx, h])

        if len(all_hours) == 0:
            logger.warning("No data to plot for forecast comparison")
            plt.close()
            return

        x = np.arange(len(all_hours))
        ax.plot(x, all_true, label="Ground Truth", color="steelblue", linewidth=1.5, alpha=0.8)
        ax.plot(x, all_pred, label="Prediction", color="coral", linewidth=1.5, alpha=0.8, linestyle="--")

        # 设置x轴标签（每隔几个小时显示）
        tick_step = max(1, len(all_hours) // 15)
        ax.set_xticks(x[::tick_step])
        ax.set_xticklabels([all_hours[i] for i in range(0, len(all_hours), tick_step)], rotation=45, ha="right", fontsize=8)

        ax.set_xlabel("Date / Hour", fontsize=12)
        ax.set_ylabel("Load (Normalized)", fontsize=12)
        ax.set_title(f"Test Set Forecast Comparison (First {len(selected_dates)} Days)", fontsize=14)
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True, alpha=0.3)

        # 计算整体MAPE
        mape = np.mean(np.abs((np.array(all_true) - np.array(all_pred)) / (np.array(all_true) + 1e-8))) * 100
        ax.text(0.02, 0.98, f"MAPE: {mape:.2f}%", transform=ax.transAxes,
                fontsize=11, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Forecast comparison plot saved to {save_name}")

    def plot_hourly_error_distribution(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        dates: Optional[np.ndarray] = None,
        save_name: str = "fig_hourly_error_distribution.png"
    ) -> None:
        """
        绘制分时刻误差分布图

        Args:
            y_true: 真实值 (n_samples, 24) 或 (n_samples * 24,)
            y_pred: 预测值 (n_samples, 24) 或 (n_samples * 24,)
            dates: 日期数组 (n_samples,) - 可选
            save_name: 保存文件名
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # 处理展平的数据格式
        if y_true.ndim == 1:
            n_total = len(y_true)
            n_hours = 24
            n_samples = n_total // n_hours
            y_true = y_true.reshape(n_samples, n_hours)
            y_pred = y_pred.reshape(n_samples, n_hours)
        else:
            n_samples, n_hours = y_true.shape

        # 计算每个小时的误差（百分比误差）
        errors = np.abs((y_true - y_pred) / (y_true + 1e-8)) * 100  # (n_samples, 24)

        # 计算每个小时的统计量
        hourly_mape = np.mean(errors, axis=0)  # (24,)
        hourly_median = np.median(errors, axis=0)
        hourly_std = np.std(errors, axis=0)

        fig, axes = plt.subplots(2, 1, figsize=(14, 10))

        # 上图：MAPE 箱线图按小时统计
        ax1 = axes[0]
        data_by_hour = [errors[:, h] for h in range(n_hours)]

        bp = ax1.boxplot(
            data_by_hour,
            positions=range(n_hours),
            patch_artist=True,
            showfliers=False,
            widths=0.6
        )

        colors = plt.cm.coolwarm(np.linspace(0, 1, n_hours))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax1.plot(range(n_hours), hourly_mape, color="darkred", linewidth=2, marker="o",
                markersize=6, label="Mean MAPE")
        ax1.plot(range(n_hours), hourly_median, color="navy", linewidth=2, marker="s",
                markersize=5, linestyle="--", label="Median MAPE")

        ax1.set_xlabel("Hour of Day", fontsize=12)
        ax1.set_ylabel("Absolute Percentage Error (%)", fontsize=12)
        ax1.set_title("Hourly Error Distribution (Boxplot)", fontsize=14)
        ax1.legend(loc="upper right", fontsize=10)
        ax1.set_xticks(range(n_hours))
        ax1.set_xticklabels([f"{h:02d}:00" for h in range(n_hours)], rotation=45, ha="right", fontsize=9)
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.set_ylim(0, min(50, np.percentile(errors, 95) * 1.2))

        # 下图：均值和标准差趋势
        ax2 = axes[1]
        x = np.arange(n_hours)

        ax2.fill_between(x, hourly_mape - hourly_std, hourly_mape + hourly_std,
                        alpha=0.3, color="steelblue", label="±1 Std")
        ax2.plot(x, hourly_mape, color="steelblue", linewidth=2, marker="o",
                markersize=8, label="Mean MAPE")

        # 标注最高误差时刻
        max_hour = np.argmax(hourly_mape)
        ax2.annotate(
            f"Peak: {hourly_mape[max_hour]:.1f}%\n@{max_hour:02d}:00",
            xy=(max_hour, hourly_mape[max_hour]),
            xytext=(max_hour + 2, hourly_mape[max_hour] + 5),
            fontsize=10,
            arrowprops=dict(arrowstyle="->", color="red"),
            color="red",
            fontweight="bold"
        )

        ax2.set_xlabel("Hour of Day", fontsize=12)
        ax2.set_ylabel("MAPE (%)", fontsize=12)
        ax2.set_title("Hourly MAPE with Standard Deviation", fontsize=14)
        ax2.legend(loc="upper right", fontsize=10)
        ax2.set_xticks(range(n_hours))
        ax2.set_xticklabels([f"{h:02d}:00" for h in range(n_hours)], rotation=45, ha="right", fontsize=9)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        # 打印每小时MAPE统计
        logger.info("Hourly MAPE Statistics:")
        for h in range(n_hours):
            logger.info(f"  {h:02d}:00 - Mean: {hourly_mape[h]:.2f}%, Median: {hourly_median[h]:.2f}%, Std: {hourly_std[h]:.2f}%")

        logger.info(f"Hourly error distribution plot saved to {save_name}")

    def plot_prediction_scatter(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_name: str = "fig_prediction_scatter.png"
    ) -> None:
        """
        绘制预测散点图（真实值 vs 预测值）

        Args:
            y_true: 真实值
            y_pred: 预测值
            save_name: 保存文件名
        """
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="steelblue")

        # 绘制理想对角线
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal (y=x)")

        # 计算R²
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - (ss_res / ss_tot)

        ax.set_xlabel("Ground Truth", fontsize=12)
        ax.set_ylabel("Prediction", fontsize=12)
        ax.set_title(f"Prediction Scatter Plot (R² = {r2:.4f})", fontsize=14)
        ax.legend(loc="upper left", fontsize=10)
        ax.grid(True, alpha=0.3)

        # 设置相同坐标范围
        ax.set_xlim(min_val * 0.95, max_val * 1.05)
        ax.set_ylim(min_val * 0.95, max_val * 1.05)
        ax.set_aspect("equal")

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=self.config.dpi, bbox_inches='tight')
        plt.close()

        logger.info(f"Prediction scatter plot saved to {save_name}")
