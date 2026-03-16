"""
对比实验结果分析与图表生成

生成论文 05_experiments.tex 所需的三张核心图：
1. fig_all_models_portfolio_test_period.png — 全程时序对比图（全景+局部放大）
2. fig_hourly_mape_comparison.png          — 逐小时 MAPE 雷达图
3. fig_dsdg_typical_day_forecast.png       — 三类典型场景预测对比图

同时计算并打印所有模型的 MAPE_agg / RMSE / MAE 指标，供核对 LaTeX 表格。

Usage:
    conda activate tsa
    python src/experiments/generate_comparison_figures.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ── 路径设置 ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import calculate_mape  # noqa: E402

# ── 日志 ──────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── 字体（与 plots.py 保持一致） ──────────────────────────────────────────────
_mac_fonts = ["Songti SC", "SimHei", "Arial Unicode MS", "PingFang SC", "Heiti TC", "STHeiti"]
_available = {f.name for f in fm.fontManager.ttflist}
_CN_FONT = next((f for f in _mac_fonts if f in _available), None)


def _apply_cn_font() -> None:
    """在 plt.style.use() 之后重新应用中文字体，防止被 style 覆盖。"""
    if _CN_FONT:
        plt.rcParams["font.sans-serif"] = [_CN_FONT]
    plt.rcParams["axes.unicode_minus"] = False


_apply_cn_font()

# ── 学术配色（与 plots.py 一致） ──────────────────────────────────────────────
ACADEMIC_COLORS = [
    "#2878B5",  # 深蓝  → DSDG（本文方法）
    "#C82423",  # 深红  → RevIN+GRU
    "#54B345",  # 绿    → RevIN+Autoformer
    "#F8AC8C",  # 浅橙  → RevIN+TCN
    "#9AC9DB",  # 浅蓝  → RevIN+Informer
    "#FFBE7A",  # 浅黄
    "#8E44AD",  # 紫
    "#16A085",  # 青绿
    "#D35400",  # 橙红
    "#7F8C8D",  # 灰
]

# 模型显示名称（tex 里用的名字）
MODEL_LABELS = {
    "DSDG":        "DSDG (Ours)",
    "GRU":         "RevIN+GRU",
    "Autoformer":  "RevIN+Autoformer",
    "TCN":         "RevIN+TCN",
    "Informer":    "RevIN+Informer",
}

MODEL_COLORS = {
    "Actual":      "#000000",
    "DSDG":        ACADEMIC_COLORS[0],
    "GRU":         ACADEMIC_COLORS[1],
    "Autoformer":  ACADEMIC_COLORS[2],
    "TCN":         ACADEMIC_COLORS[3],
    "Informer":    ACADEMIC_COLORS[4],
}

MODEL_LINESTYLES = {
    "Actual":      "-",
    "DSDG":        "-",
    "GRU":         "--",
    "Autoformer":  "-.",
    "TCN":         ":",
    "Informer":    (0, (3, 1, 1, 1)),
}

# ── 输出目录 ──────────────────────────────────────────────────────────────────
OUTPUT_DIR = PROJECT_ROOT / "images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════════════════════

def load_actual_portfolio(
    test_start: str = "2024-08-01",
    test_end: str = "2024-09-30",
) -> pd.DataFrame:
    """从历史负荷文件聚合得到大盘实际值序列。

    Returns:
        DataFrame with columns [biz_date (str), hour (int), actual_load (float)]
        sorted by (biz_date, hour), 1464 rows.
    """
    path = PROJECT_ROOT / "data" / "data_his_load.feather"
    logger.info("加载历史负荷数据: %s", path)
    df = pd.read_feather(path)

    # biz_date 可能是 date / datetime / str
    df["biz_date"] = pd.to_datetime(df["biz_date"]).dt.strftime("%Y-%m-%d")
    mask = (df["biz_date"] >= test_start) & (df["biz_date"] <= test_end)
    df_test = df[mask].copy()

    portfolio = (
        df_test.groupby(["biz_date", "hour"])["load"]
        .sum()
        .reset_index()
        .rename(columns={"load": "actual_load"})
    )
    portfolio["hour"] = portfolio["hour"].astype(int)
    portfolio = portfolio.sort_values(["biz_date", "hour"]).reset_index(drop=True)
    logger.info("实际大盘序列: %d 行", len(portfolio))
    return portfolio


def load_dsdg_portfolio() -> pd.DataFrame:
    """加载 DSDG 聚合预测结果。

    Returns:
        DataFrame with columns [biz_date (str), hour (int), pred_DSDG (float)]
    """
    path = (
        PROJECT_ROOT
        / "experiments/outputs/portfolio_forecast"
        / "portfolio_forecast_2024-08-01_to_2024-09-30.csv"
    )
    logger.info("加载 DSDG 预测: %s", path)
    df = pd.read_csv(path)
    df = df.rename(columns={"target_date": "biz_date", "pred_load_sum": "pred_DSDG"})
    df["biz_date"] = df["biz_date"].astype(str)
    df["hour"] = df["hour"].astype(int)
    return df[["biz_date", "hour", "pred_DSDG"]]


def load_compare_group() -> dict[str, pd.DataFrame]:
    """加载四个全局基线模型的预测结果。

    Returns:
        dict: model_name -> DataFrame with [biz_date (str), hour (int), pred_<name> (float)]
    """
    compare_dir = PROJECT_ROOT / "experiments/outputs/compare_group"
    models = {}
    for model_name in ["GRU", "Autoformer", "TCN", "Informer"]:
        path = compare_dir / f"{model_name}.feather"
        logger.info("加载 %s 预测: %s", model_name, path)
        df = pd.read_feather(path)
        df["biz_date"] = pd.to_datetime(df["date_time"]).dt.strftime("%Y-%m-%d")
        df["hour"] = pd.to_datetime(df["date_time"]).dt.hour
        col = f"pred_{model_name}"
        df = df.rename(columns={"forecast_load": col})
        models[model_name] = df[["biz_date", "hour", col]]
    return models


def build_merged_df() -> pd.DataFrame:
    """合并实际值 + 所有模型预测到统一 DataFrame（1464 行）。"""
    actual = load_actual_portfolio()
    dsdg = load_dsdg_portfolio()
    compare = load_compare_group()

    df = actual.copy()
    df = df.merge(dsdg, on=["biz_date", "hour"], how="left")
    for model_name, pred_df in compare.items():
        df = df.merge(pred_df, on=["biz_date", "hour"], how="left")

    # 添加连续时间索引和 datetime 列
    df["datetime"] = pd.to_datetime(df["biz_date"]) + pd.to_timedelta(df["hour"], unit="h")
    df = df.sort_values("datetime").reset_index(drop=True)

    logger.info("合并后 DataFrame: %d 行 × %d 列", *df.shape)
    logger.info("列名: %s", df.columns.tolist())
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 指标计算
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """计算所有模型的 MAPE_agg / RMSE / MAE，并打印对比表。

    Returns:
        DataFrame with columns [Model, MAPE_agg (%), RMSE (MWh), MAE (MWh)]
    """
    models_order = ["DSDG", "GRU", "Autoformer", "TCN", "Informer"]
    actual = df["actual_load"].values
    rows = []
    for model in models_order:
        col = f"pred_{model}"
        if col not in df.columns:
            continue
        pred = df[col].values
        mape = calculate_mape(actual, pred)
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        rows.append({"Model": MODEL_LABELS[model], "MAPE_agg (%)": round(mape, 2),
                     "RMSE (MWh)": round(rmse, 2), "MAE (MWh)": round(mae, 2)})

    result_df = pd.DataFrame(rows)
    logger.info("\n\n========== 各模型性能对比 ==========\n%s\n", result_df.to_string(index=False))
    return result_df


def compute_hourly_mape(df: pd.DataFrame) -> pd.DataFrame:
    """计算每个模型在 0-23 时各小时的 MAPE（用于雷达图）。

    Returns:
        DataFrame, index=hour (0-23), columns=model names
    """
    models_order = ["DSDG", "GRU", "Autoformer", "TCN", "Informer"]
    result = {}
    actual = df["actual_load"].values
    for model in models_order:
        col = f"pred_{model}"
        if col not in df.columns:
            continue
        hourly = []
        for h in range(24):
            mask = df["hour"] == h
            mape_h = calculate_mape(actual[mask], df[col].values[mask])
            hourly.append(mape_h)
        result[model] = hourly
    hourly_df = pd.DataFrame(result, index=range(24))
    return hourly_df


def compute_single_day_mape(df: pd.DataFrame, date_str: str) -> dict:
    """计算指定日期各模型的 MAPE_agg。"""
    day = df[df["biz_date"] == date_str]
    actual = day["actual_load"].values
    result = {}
    for model in ["DSDG", "TCN", "GRU", "Informer", "Autoformer"]:
        col = f"pred_{model}"
        if col in day.columns:
            result[model] = calculate_mape(actual, day[col].values)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 1: 全程时序对比图
# ═══════════════════════════════════════════════════════════════════════════════

def plot_portfolio_timeseries(df: pd.DataFrame) -> None:
    """生成全程时序对比图（全景 + 局部放大）。

    Layout: 2 rows
      Row 1: 全 1464 小时时序（Actual + DSDG + GRU + Autoformer）
      Row 2: 节假日放大窗口（2024-09-13 ~ 2024-09-20，7 天）
    """
    PLOT_MODELS = ["DSDG", "TCN", "GRU", "Informer", "Autoformer"]
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), dpi=150,
                              gridspec_kw={"height_ratios": [1.6, 1]})
    plt.style.use("seaborn-v0_8-whitegrid")
    _apply_cn_font()

    # ── 上图：全程 ────────────────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(df["datetime"], df["actual_load"],
             color=MODEL_COLORS["Actual"], lw=1.0, label="实测值",
             zorder=5, alpha=0.9)
    for model in PLOT_MODELS:
        col = f"pred_{model}"
        ax1.plot(df["datetime"], df[col],
                 color=MODEL_COLORS[model],
                 ls=MODEL_LINESTYLES[model],
                 lw=0.9, label=MODEL_LABELS[model], alpha=0.85)

    # 标注中秋节日期
    mid_autumn = pd.Timestamp("2024-09-17")
    ax1.axvline(mid_autumn, color="#8E44AD", lw=1.2, ls="--", alpha=0.7)
    ax1.text(mid_autumn + pd.Timedelta(hours=3), ax1.get_ylim()[1] * 0.97,
             "中秋节", fontsize=7.5, color="#8E44AD", va="top")

    ax1.set_ylabel("负荷（MWh）", fontsize=10)
    ax1.set_title("大盘预测与实测负荷对比（2024年8—9月）",
                  fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.85, ncol=6)
    ax1.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
    ax1.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0, interval=1))
    ax1.tick_params(axis="x", rotation=0, labelsize=8)
    ax1.tick_params(axis="y", labelsize=8.5)

    # 标注放大窗口范围
    zoom_start = pd.Timestamp("2024-09-13")
    zoom_end   = pd.Timestamp("2024-09-21")
    ymin, ymax = ax1.get_ylim()
    ax1.axvspan(zoom_start, zoom_end, alpha=0.07, color="#F8AC8C", zorder=0)

    # ── 下图：局部放大 ────────────────────────────────────────────────────────
    ax2 = axes[1]
    mask_zoom = (df["datetime"] >= zoom_start) & (df["datetime"] < zoom_end)
    df_zoom = df[mask_zoom]

    ax2.plot(df_zoom["datetime"], df_zoom["actual_load"],
             color=MODEL_COLORS["Actual"], lw=1.2, label="实测值", zorder=5)
    for model in PLOT_MODELS:
        col = f"pred_{model}"
        ax2.plot(df_zoom["datetime"], df_zoom[col],
                 color=MODEL_COLORS[model],
                 ls=MODEL_LINESTYLES[model],
                 lw=1.1, label=MODEL_LABELS[model], alpha=0.9)

    ax2.axvline(mid_autumn, color="#8E44AD", lw=1.2, ls="--", alpha=0.7)
    ax2.text(mid_autumn + pd.Timedelta(hours=2), ax2.get_ylim()[1] * 0.97,
             "中秋节\n（9月17日）", fontsize=7.5, color="#8E44AD", va="top")

    ax2.set_ylabel("负荷（MWh）", fontsize=10)
    ax2.set_title("局部放大：9月13—20日（节假日时段）",
                  fontsize=10, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.85, ncol=6)
    ax2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
    ax2.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=1))
    ax2.tick_params(axis="x", rotation=15, labelsize=8)
    ax2.tick_params(axis="y", labelsize=8.5)

    plt.tight_layout(h_pad=2.0)
    out_path = OUTPUT_DIR / "fig_all_models_portfolio_test_period.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("已保存: %s", out_path)


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 2: 逐小时 MAPE 雷达图
# ═══════════════════════════════════════════════════════════════════════════════

def plot_hourly_mape_radar(hourly_df: pd.DataFrame) -> None:
    """生成逐小时 MAPE 雷达图（24 顶点 = 0-23 时）。

    只绘制主要三个模型（DSDG / GRU / Autoformer）以保持清晰。
    """
    RADAR_MODELS = ["DSDG", "TCN", "GRU", "Informer", "Autoformer"]
    N = 24
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=(7, 7), dpi=150,
                            subplot_kw={"projection": "polar"})

    for model in RADAR_MODELS:
        if model not in hourly_df.columns:
            continue
        values = hourly_df[model].tolist()
        values += values[:1]  # 闭合
        ax.plot(angles, values,
                color=MODEL_COLORS[model],
                lw=2.0,
                ls=MODEL_LINESTYLES[model],
                label=MODEL_LABELS[model])
        ax.fill(angles, values, color=MODEL_COLORS[model], alpha=0.07)

    # 刻度与标签
    ax.set_theta_offset(np.pi / 2)   # 0 时在正上方
    ax.set_theta_direction(-1)        # 顺时针方向

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f"{h:02d}:00" for h in range(N)], fontsize=7.5)

    # y 轴范围：以最大值上浮 20% 为上限
    max_val = max(hourly_df[RADAR_MODELS].max())
    ymax = max_val * 1.25
    ax.set_ylim(0, ymax)
    yticks = np.linspace(0, ymax, 5)[1:]  # 不含 0
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{v:.1f}%" for v in yticks], fontsize=7, color="#555")

    ax.set_title("逐小时 MAPE 对比（0—23时）",
                 fontsize=11, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12),
              fontsize=9, framealpha=0.85)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "fig_hourly_mape_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("已保存: %s", out_path)


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 3: 典型场景对比图
# ═══════════════════════════════════════════════════════════════════════════════

def plot_typical_days(df: pd.DataFrame) -> None:
    """生成三类典型场景的 1×3 预测对比子图。

    Scenarios:
      1. 正常工作日 (2024-09-20)
      2. 节假日/中秋节 (2024-09-17)
      3. 夏季峰值日 (2024-09-11)
    """
    SCENARIOS = [
        ("2024-09-20", "正常工作日\n（9月20日）"),
        ("2024-09-17", "中秋节假日\n（9月17日）"),
        ("2024-09-11", "夏季峰值日\n（9月11日）"),
    ]
    PLOT_MODELS = ["DSDG", "TCN", "GRU", "Informer", "Autoformer"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150, sharey=False)
    plt.style.use("seaborn-v0_8-whitegrid")
    _apply_cn_font()

    for ax, (date_str, title) in zip(axes, SCENARIOS):
        day_df = df[df["biz_date"] == date_str].copy().sort_values("hour")
        hours = day_df["hour"].values

        # 实际值
        ax.plot(hours, day_df["actual_load"].values,
                color=MODEL_COLORS["Actual"], lw=1.8,
                label="实测值", zorder=6, marker="o", markersize=2.5)

        # 模型预测
        for model in PLOT_MODELS:
            col = f"pred_{model}"
            if col not in day_df.columns:
                continue
            mape_val = calculate_mape(day_df["actual_load"].values, day_df[col].values)
            label = f"{MODEL_LABELS[model]}\n({mape_val:.1f}%)"
            ax.plot(hours, day_df[col].values,
                    color=MODEL_COLORS[model],
                    ls=MODEL_LINESTYLES[model],
                    lw=1.5, label=label, alpha=0.88)

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("时刻（时）", fontsize=9)
        ax.set_ylabel("负荷（MWh）", fontsize=9)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.tick_params(labelsize=8.5)
        ax.legend(loc="upper left", fontsize=7.5, framealpha=0.85)

    plt.suptitle(
        "三类典型场景预测对比",
        fontsize=12, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    out_path = OUTPUT_DIR / "fig_dsdg_typical_day_forecast.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("已保存: %s", out_path)


# ═══════════════════════════════════════════════════════════════════════════════
# 主函数
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    logger.info("===== 对比实验结果分析 =====")

    # 1. 加载 & 合并数据
    df = build_merged_df()

    # 2. 计算指标（打印至控制台，供核对 tex 中的硬编码数字）
    metrics_df = compute_metrics(df)
    hourly_df = compute_hourly_mape(df)

    # 打印典型场景单日 MAPE
    for date, label in [
        ("2024-09-20", "正常工作日"),
        ("2024-09-17", "节假日（中秋）"),
        ("2024-09-11", "夏季峰值日"),
    ]:
        day_mape = compute_single_day_mape(df, date)
        mape_str = "  ".join(f"{MODEL_LABELS[m]}: {v:.1f}%" for m, v in day_mape.items())
        logger.info("[%s %s]  %s", label, date, mape_str)

    # 3. 生成三张图
    logger.info("--- 生成 Figure 1: 全程时序对比图 ---")
    plot_portfolio_timeseries(df)

    logger.info("--- 生成 Figure 2: 逐小时 MAPE 雷达图 ---")
    plot_hourly_mape_radar(hourly_df)

    logger.info("--- 生成 Figure 3: 典型场景对比图 ---")
    plot_typical_days(df)

    logger.info("===== 全部完成，图片已保存至 images/ =====")


if __name__ == "__main__":
    main()
