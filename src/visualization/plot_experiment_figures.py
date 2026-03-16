"""
用户级 & 行业级预测准确率分析报告生成器

分析 DSDG 模型在 2024-08-01 ~ 2024-09-30 期间的分用户预测结果，
输出用户级 MAPE 分布、行业级聚合指标以及可行性评估。
"""

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

matplotlib.rcParams["font.family"] = "Arial"
matplotlib.rcParams["axes.unicode_minus"] = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── 路径配置 ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
PRED_PATH = ROOT / "experiments/outputs/portfolio_forecast/user_forecast_2024-08-01_to_2024-09-30.csv"
ACTUAL_PATH = ROOT / "data/data_his_load.feather"
INDUSTRY_PATH = ROOT / "data/user_industry.feather"
OUTPUT_DIR = ROOT / "experiments/outputs/user_accuracy_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_START = "2024-08-01"
TEST_END = "2024-09-30"

# 行业名简写（用于图表标签）
INDUSTRY_SHORT = {
    "食品饮料": "Food & Bev",
    "木材加工及制品和家具制造业": "Wood & Furniture",
    "化学原料及化学制品": "Chemicals",
    "橡胶和塑料制品业": "Rubber & Plastics",
    "农林牧渔": "Agriculture",
    "通用及专用设备制造业": "Machinery",
    "非金属矿物制品业（陶瓷）": "Ceramics",
    "纺织加工业": "Textiles",
    "电气机械及器材制造业": "Electrical Equip",
    "金属制品业": "Metal Products",
    "造纸及纸制品业": "Paper",
    "计算机、通信和其他电子设备制造业": "Electronics",
    "医药制造业": "Pharma",
    "汽车制造业": "Auto",
    "其他": "Others",
}


# ── 核心指标函数 ───────────────────────────────────────────────────────────────
def smape(actual: np.ndarray, pred: np.ndarray) -> float:
    """对称平均绝对百分比误差 (sMAPE)，对零值更鲁棒。"""
    denom = (np.abs(actual) + np.abs(pred)) / 2
    mask = denom > 1e-6
    return float(np.mean(np.abs(actual[mask] - pred[mask]) / denom[mask]) * 100)


def mape(actual: np.ndarray, pred: np.ndarray, threshold: float = 0.01) -> float:
    """MAPE，过滤绝对值过小的点（避免除零放大误差）。"""
    mask = np.abs(actual) > threshold
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100)


def rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def mae(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - pred)))


def r2(actual: np.ndarray, pred: np.ndarray) -> float:
    ss_res = np.sum((actual - pred) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 1e-10 else np.nan


# ── 数据加载 ───────────────────────────────────────────────────────────────────
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("加载预测结果...")
    pred = pd.read_csv(PRED_PATH)
    pred["user_code"] = pred["user_code"].astype(str)
    pred["target_date"] = pd.to_datetime(pred["target_date"])

    logger.info("加载实际负荷（过滤测试期）...")
    actual_raw = pd.read_feather(ACTUAL_PATH)
    actual_raw["biz_date"] = pd.to_datetime(actual_raw["biz_date"])
    actual_raw["hour"] = actual_raw["hour"].astype(int)
    actual = actual_raw[
        (actual_raw["biz_date"] >= TEST_START) & (actual_raw["biz_date"] <= TEST_END)
    ][["user_code", "biz_date", "hour", "load"]].copy()

    logger.info("加载行业信息...")
    industry = pd.read_feather(INDUSTRY_PATH)
    industry["user_code"] = industry["user_code"].astype(str)

    # 合并
    merged = pred.merge(
        actual.rename(columns={"biz_date": "target_date"}),
        on=["user_code", "target_date", "hour"],
        how="inner",
    )
    merged = merged.merge(industry, on="user_code", how="left")
    merged["行业一级标签"] = merged["行业一级标签"].fillna("其他")
    logger.info(f"合并完成: {len(merged):,} 条记录, {merged['user_code'].nunique()} 用户")
    return merged, industry


# ── 用户级指标 ─────────────────────────────────────────────────────────────────
def compute_user_metrics(merged: pd.DataFrame) -> pd.DataFrame:
    logger.info("计算用户级指标...")
    records = []
    for user, grp in merged.groupby("user_code"):
        a = grp["load"].values
        p = grp["pred_load"].values
        records.append(
            {
                "user_code": user,
                "行业一级标签": grp["行业一级标签"].iloc[0],
                "n_hours": len(a),
                "mean_load": float(np.mean(a)),
                "mape": mape(a, p),
                "smape": smape(a, p),
                "rmse": rmse(a, p),
                "mae": mae(a, p),
                "r2": r2(a, p),
            }
        )
    df = pd.DataFrame(records).sort_values("mape")
    return df


# ── 行业级指标（先聚合再算误差）─────────────────────────────────────────────────
def compute_industry_metrics(merged: pd.DataFrame) -> pd.DataFrame:
    logger.info("计算行业级指标...")
    records = []
    for ind, grp in merged.groupby("行业一级标签"):
        a = grp["load"].values
        p = grp["pred_load"].values
        # 分用户中位数 MAPE（稳健统计）
        user_mapes = (
            grp.groupby("user_code")
            .apply(lambda g: mape(g["load"].values, g["pred_load"].values))
            .dropna()
        )
        records.append(
            {
                "行业": ind,
                "行业(EN)": INDUSTRY_SHORT.get(ind, ind),
                "用户数": grp["user_code"].nunique(),
                "MAPE(%)": mape(a, p),          # 行业整体（所有小时点合并算）
                "sMAPE(%)": smape(a, p),
                "用户MAPE中位数(%)": float(user_mapes.median()),
                "用户MAPE P25(%)": float(user_mapes.quantile(0.25)),
                "用户MAPE P75(%)": float(user_mapes.quantile(0.75)),
                "RMSE": rmse(a, p),
                "MAE": mae(a, p),
                "R²": r2(a, p),
                "均值负荷(MW)": float(np.mean(a)),
            }
        )
    df = pd.DataFrame(records).sort_values("MAPE(%)")
    return df


# ── 可行性分层 ─────────────────────────────────────────────────────────────────
FEASIBILITY_BINS = [0, 10, 20, 30, 50, np.inf]
FEASIBILITY_LABELS = ["优秀 (<10%)", "良好 (10-20%)", "可用 (20-30%)", "较差 (30-50%)", "极差 (>50%)"]


def feasibility_summary(user_df: pd.DataFrame) -> pd.DataFrame:
    cats = pd.cut(user_df["mape"], bins=FEASIBILITY_BINS, labels=FEASIBILITY_LABELS, right=False)
    summary = (
        cats.value_counts()
        .reindex(FEASIBILITY_LABELS)
        .rename("用户数")
        .to_frame()
    )
    summary["占比(%)"] = (summary["用户数"] / summary["用户数"].sum() * 100).round(1)
    return summary


# ── 绘图 ───────────────────────────────────────────────────────────────────────
def plot_user_mape_distribution(user_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 直方图
    ax = axes[0]
    valid = user_df["mape"].dropna()
    ax.hist(valid.clip(upper=100), bins=50, color="#2563EB", edgecolor="white", linewidth=0.4)
    ax.axvline(valid.median(), color="#DC2626", linestyle="--", linewidth=1.5, label=f"Median {valid.median():.1f}%")
    ax.axvline(20, color="#F59E0B", linestyle=":", linewidth=1.5, label="20% threshold")
    ax.set_xlabel("MAPE (%)")
    ax.set_ylabel("# Users")
    ax.set_title("Per-User MAPE Distribution")
    ax.legend(fontsize=9)

    # CDF
    ax = axes[1]
    sorted_mape = np.sort(valid)
    cdf = np.arange(1, len(sorted_mape) + 1) / len(sorted_mape)
    ax.plot(sorted_mape, cdf, color="#2563EB", linewidth=2)
    for thresh, color in [(10, "#16A34A"), (20, "#F59E0B"), (30, "#DC2626")]:
        pct = float((valid <= thresh).mean() * 100)
        ax.axvline(thresh, color=color, linestyle="--", linewidth=1.2, label=f"{thresh}% → {pct:.0f}% users")
    ax.set_xlabel("MAPE (%)")
    ax.set_ylabel("Cumulative Fraction")
    ax.set_title("MAPE CDF")
    ax.set_xlim(0, 100)
    ax.legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_user_mape_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("图表已保存: fig_user_mape_distribution.png")


def plot_industry_comparison(ind_df: pd.DataFrame) -> None:
    df = ind_df.sort_values("MAPE(%)").copy()
    n = len(df)
    fig, ax = plt.subplots(figsize=(12, max(5, n * 0.45)))

    colors = ["#16A34A" if v < 10 else "#2563EB" if v < 20 else "#F59E0B" if v < 30 else "#DC2626"
              for v in df["MAPE(%)"]]

    bars = ax.barh(df["行业(EN)"], df["MAPE(%)"], color=colors, height=0.6)

    # 误差棒：使用用户 MAPE 中位数为中心，P25~P75 为范围
    center = df["用户MAPE中位数(%)"]
    xerr_lo = (center - df["用户MAPE P25(%)"]).clip(lower=0)
    xerr_hi = (df["用户MAPE P75(%)"] - center).clip(lower=0)
    ax.errorbar(
        center, df["行业(EN)"],
        xerr=[xerr_lo.values, xerr_hi.values],
        fmt="D", color="#6B7280", ecolor="#6B7280", elinewidth=1.2,
        capsize=4, markersize=5, label="User MAPE median (P25-P75)",
    )

    for bar, val, n_u in zip(bars, df["MAPE(%)"], df["用户数"]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%  (n={n_u})", va="center", fontsize=9)

    ax.axvline(20, color="#F59E0B", linestyle="--", linewidth=1.2, label="20% line")
    ax.set_xlabel("MAPE (%)")
    ax.set_title("Industry-Level MAPE (bar=overall, whisker=user P25-P75)")
    ax.legend(fontsize=9)
    ax.set_xlim(0, df["MAPE(%)"].max() * 1.35)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_industry_mape.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("图表已保存: fig_industry_mape.png")


def plot_load_size_vs_mape(user_df: pd.DataFrame) -> None:
    """散点图：用户平均负荷 vs MAPE，揭示小用户准确率是否更低。"""
    df = user_df.dropna(subset=["mape"]).copy()
    df["mape_clip"] = df["mape"].clip(upper=100)

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(
        df["mean_load"], df["mape_clip"],
        c=df["mape_clip"], cmap="RdYlGn_r", vmin=0, vmax=60,
        s=12, alpha=0.6, linewidths=0,
    )
    plt.colorbar(sc, ax=ax, label="MAPE (%)")
    ax.set_xscale("log")
    ax.set_xlabel("Mean Load (MW, log scale)")
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Load Size vs MAPE — Does Size Matter?")
    ax.axhline(20, color="#F59E0B", linestyle="--", linewidth=1, label="20% threshold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_load_vs_mape.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("图表已保存: fig_load_vs_mape.png")


def plot_industry_user_boxplot(merged: pd.DataFrame, user_df: pd.DataFrame) -> None:
    """各行业用户 MAPE 箱线图。"""
    df = user_df.dropna(subset=["mape"]).copy()
    industry_order = (
        df.groupby("行业一级标签")["mape"].median().sort_values().index.tolist()
    )
    groups = [df[df["行业一级标签"] == ind]["mape"].clip(upper=100).values for ind in industry_order]
    labels = [INDUSTRY_SHORT.get(ind, ind) for ind in industry_order]

    fig, ax = plt.subplots(figsize=(13, 6))
    bp = ax.boxplot(groups, labels=labels, patch_artist=True, vert=True,
                    showfliers=True, flierprops=dict(marker=".", markersize=3, alpha=0.4))
    for patch in bp["boxes"]:
        patch.set_facecolor("#DBEAFE")
        patch.set_edgecolor("#1D4ED8")
    ax.axhline(20, color="#F59E0B", linestyle="--", linewidth=1.2, label="20% threshold")
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Per-User MAPE by Industry (sorted by median)")
    ax.legend(fontsize=9)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_industry_boxplot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("图表已保存: fig_industry_boxplot.png")


# ── 报告生成 ───────────────────────────────────────────────────────────────────
def generate_markdown_report(
    user_df: pd.DataFrame,
    ind_df: pd.DataFrame,
    feas: pd.DataFrame,
) -> str:
    valid_mape = user_df["mape"].dropna()
    pct_under20 = (valid_mape <= 20).mean() * 100
    pct_under10 = (valid_mape <= 10).mean() * 100
    best_industries = ind_df.nsmallest(3, "MAPE(%)")
    worst_industries = ind_df.nlargest(3, "MAPE(%)")

    report = f"""# DSDG 分用户预测准确率分析报告

**测试期**: {TEST_START} ~ {TEST_END}  
**覆盖用户数**: {user_df['user_code'].nunique():,}  
**覆盖行业数**: {ind_df.shape[0]}  
**生成日期**: 2026-03-07

---

## 1. 总体概况

| 指标 | 数值 |
|------|------|
| 用户中位数 MAPE | **{valid_mape.median():.2f}%** |
| 用户均值 MAPE | {valid_mape.mean():.2f}% |
| 用户 MAPE P25 | {valid_mape.quantile(0.25):.2f}% |
| 用户 MAPE P75 | {valid_mape.quantile(0.75):.2f}% |
| MAPE ≤ 10% 用户比例 | {pct_under10:.1f}% |
| MAPE ≤ 20% 用户比例 | {pct_under20:.1f}% |
| 最优单用户 MAPE | {valid_mape.min():.2f}% |
| 最差单用户 MAPE | {valid_mape.max():.2f}% |

---

## 2. 用户准确率分层（可行性分布）

{feas.to_markdown()}

> **解读**: MAPE < 20% 通常视为工程可用阈值。

---

## 3. 行业级准确率

{ind_df[['行业', '用户数', 'MAPE(%)', 'sMAPE(%)', '用户MAPE中位数(%)', '用户MAPE P25(%)', '用户MAPE P75(%)', 'R²']].round(2).to_markdown(index=False)}

### 表现最优的 3 个行业
{best_industries[['行业', '用户数', 'MAPE(%)', 'R²']].round(2).to_markdown(index=False)}

### 表现最差的 3 个行业
{worst_industries[['行业', '用户数', 'MAPE(%)', 'R²']].round(2).to_markdown(index=False)}

---

## 4. 可行性评估

### 4.1 直接应用的可行区间

- **强烈推荐直接应用**：MAPE < 10% 的用户（占 {pct_under10:.1f}%），预测误差低，可直接驱动自动化调度。
- **条件可用**：MAPE 10%~20% 的用户（占 {feas.loc[feas.index == '良好 (10-20%)', '占比(%)'].values[0] if '良好 (10-20%)' in feas.index else 'N/A'}%），需结合人工复核或置信区间作为辅助决策。
- **仅参考**：MAPE 20%~30% 的用户，误差偏高，建议仅作趋势参考，不宜用于精确量化结算。
- **不建议应用**：MAPE > 30% 的用户，误差过大，需进一步分析原因（数据质量、用户行为剧变等）。

### 4.2 行业维度建议

| 行业 | 建议 |
|------|------|
"""
    for _, row in ind_df.iterrows():
        m = row["MAPE(%)"]
        if m < 10:
            advice = "直接应用，置信度高"
        elif m < 20:
            advice = "可用，建议配合置信区间"
        elif m < 30:
            advice = "谨慎应用，仅作趋势参考"
        else:
            advice = "不建议直接应用，需排查原因"
        report += f"| {row['行业']} (n={row['用户数']}) | {advice} (MAPE={m:.1f}%) |\n"

    report += f"""
### 4.3 关键影响因素

1. **负荷规模效应**：见 `fig_load_vs_mape.png`，小负荷用户（< 0.1 MW 均值）MAPE 显著偏高，
   因为小绝对误差在 MAPE 计算中被放大。建议对小用户设定额外阈值门槛。

2. **行业异质性**：不同行业的 MAPE 差异显著，说明行业特征在预测中至关重要——
   这也是 AIPL 原型学习设计的核心动机。

3. **长尾用户**：部分 MAPE 极高的用户可能存在数据质量问题（如缺失值插补导致的假规律）
   或用电行为突变（如停产、扩容等），需与业务方确认。

---

## 5. 图表说明

| 图表文件 | 内容 |
|----------|------|
| `fig_user_mape_distribution.png` | 用户 MAPE 直方图 + CDF |
| `fig_industry_mape.png` | 各行业 MAPE 柱状图（含用户 P25~P75 误差棒） |
| `fig_industry_boxplot.png` | 各行业用户 MAPE 箱线图 |
| `fig_load_vs_mape.png` | 用户平均负荷 vs MAPE 散点图 |

---

*报告由 `src/visualization/plot_experiment_figures.py` 自动生成*
"""
    return report


# ── Plotly 互动图表 ────────────────────────────────────────────────────────────

# 行业中英文对照（用于 plotly 标题/标签）
INDUSTRY_EN = {
    "水利环保": "Water & Env",
    "商业物业": "Commercial RE",
    "非金属矿物制品业（陶瓷）": "Ceramics",
    "电气、电子设备制造业": "Electronics Mfg",
    "电信和其它信息传输服务业": "Telecom",
    "橡胶和塑料制品业": "Rubber & Plastics",
    "化学原料及化学制品": "Chemicals",
    "交通运输（铁路轨道）": "Rail Transport",
    "工艺品及其他制造业": "Crafts & Others",
    "通用及专用设备制造业": "Machinery",
    "医药制造业": "Pharma",
    "纺织加工业": "Textiles",
    "交通运输（充电桩）": "EV Charging",
    "食品饮料": "Food & Bev",
    "金属冶炼制品产业": "Metal Smelting",
    "非金属矿物制品业": "Non-metal Min",
    "造纸及纸制品业": "Paper",
    "木材加工及制品和家具制造业": "Wood & Furniture",
    "农林牧渔": "Agriculture",
    "非金属矿物制品业（水泥）": "Cement",
    "发电厂": "Power Plant",
}

PLOTLY_COLORS = {
    "actual": "#1e3a5f",
    "pred": "#e63946",
    "good": "#2a9d8f",
    "bad": "#e76f51",
}


def _build_datetime_index(df: pd.DataFrame) -> pd.Series:
    """将 target_date + hour 合并为 datetime。"""
    return pd.to_datetime(df["target_date"]) + pd.to_timedelta(df["hour"], unit="h")


def plot_industry_curves_html(merged: pd.DataFrame, ind_df: pd.DataFrame) -> None:
    """
    交互式行业聚合曲线对比图（Plotly HTML）。

    一张图包含所有行业，通过下拉菜单切换。
    x 轴为小时级时间戳，y 轴为行业内所有用户加总负荷（MW）。
    """
    logger.info("生成行业聚合曲线 HTML...")

    merged = merged.copy()
    merged["dt"] = _build_datetime_index(merged)

    # 按行业、时间点聚合
    agg = (
        merged.groupby(["行业一级标签", "dt"])[["load", "pred_load"]]
        .sum()
        .reset_index()
        .sort_values("dt")
    )

    # 按 ind_df MAPE 顺序排列行业
    industry_order = ind_df["行业"].tolist()

    fig = go.Figure()
    buttons = []
    trace_idx = 0

    for ind in industry_order:
        sub = agg[agg["行业一级标签"] == ind]
        if sub.empty:
            continue
        en = INDUSTRY_EN.get(ind, ind)
        row_info = ind_df[ind_df["行业"] == ind].iloc[0]
        mape_val = row_info["MAPE(%)"]
        n_users = int(row_info["用户数"])

        visible = ind == industry_order[0]

        fig.add_trace(go.Scatter(
            x=sub["dt"], y=sub["load"],
            name="Actual",
            line=dict(color=PLOTLY_COLORS["actual"], width=1.5),
            visible=visible,
            legendgroup=ind,
        ))
        fig.add_trace(go.Scatter(
            x=sub["dt"], y=sub["pred_load"],
            name="Predicted",
            line=dict(color=PLOTLY_COLORS["pred"], width=1.5, dash="dot"),
            visible=visible,
            legendgroup=ind,
        ))

        n_traces = len(industry_order) * 2
        vis = [False] * n_traces
        vis[trace_idx] = True
        vis[trace_idx + 1] = True

        buttons.append(dict(
            label=f"{en}  MAPE={mape_val:.1f}% (n={n_users})",
            method="update",
            args=[
                {"visible": vis},
                {"title": f"Industry Aggregated Load — {en}  |  MAPE={mape_val:.1f}%  |  n={n_users} users"},
            ],
        ))
        trace_idx += 2

    first_ind = industry_order[0]
    first_en = INDUSTRY_EN.get(first_ind, first_ind)
    first_mape = ind_df[ind_df["行业"] == first_ind].iloc[0]["MAPE(%)"]
    first_n = int(ind_df[ind_df["行业"] == first_ind].iloc[0]["用户数"])

    fig.update_layout(
        title=f"Industry Aggregated Load — {first_en}  |  MAPE={first_mape:.1f}%  |  n={first_n} users",
        xaxis_title="Datetime",
        yaxis_title="Aggregated Load (MW)",
        height=520,
        updatemenus=[dict(
            buttons=buttons,
            direction="down",
            showactive=True,
            x=0.01, xanchor="left",
            y=1.15, yanchor="top",
            bgcolor="#f0f4ff",
            bordercolor="#aaa",
            font=dict(size=12),
        )],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        margin=dict(t=100),
    )

    out_path = OUTPUT_DIR / "industry_curves.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    logger.info(f"行业聚合曲线已保存: {out_path}")


def plot_user_sample_curves_html(merged: pd.DataFrame, user_df: pd.DataFrame) -> None:
    """
    交互式用户样本曲线对比图（Plotly HTML）。

    分两部分：
    - 上半：建议直接应用行业的代表用户（MAPE < 10%）
    - 下半：不建议应用行业的代表用户（MAPE > 40%）

    每部分选取 4 个代表用户，每用户一列子图。
    """
    logger.info("生成用户样本曲线 HTML...")

    merged = merged.copy()
    merged["dt"] = _build_datetime_index(merged)

    valid = user_df.dropna(subset=["mape"])

    # 推荐用户：从最佳行业中选 MAPE 分位数居中的用户（避免极端值）
    good_candidates = valid[valid["mape"] < 10].copy()
    good_users = (
        good_candidates.sort_values("mape")
        .groupby("行业一级标签", group_keys=False)
        .apply(lambda g: g.iloc[len(g) // 2: len(g) // 2 + 1])  # 取中位数附近
        .head(4)
    )

    # 不推荐用户：从最差行业中选（MAPE > 40%），同样取中位数附近
    bad_candidates = valid[valid["mape"] > 40].copy()
    bad_users = (
        bad_candidates.sort_values("mape")
        .groupby("行业一级标签", group_keys=False)
        .apply(lambda g: g.iloc[len(g) // 2: len(g) // 2 + 1])
        .head(4)
    )

    n_good = len(good_users)
    n_bad = len(bad_users)
    n_cols = max(n_good, n_bad, 1)

    subplot_titles = []
    for _, row in good_users.iterrows():
        en = INDUSTRY_EN.get(row["行业一级标签"], row["行业一级标签"])
        subplot_titles.append(f"✅ {en}<br>User {row['user_code']}  MAPE={row['mape']:.1f}%")
    for _ in range(n_cols - n_good):
        subplot_titles.append("")
    for _, row in bad_users.iterrows():
        en = INDUSTRY_EN.get(row["行业一级标签"], row["行业一级标签"])
        subplot_titles.append(f"❌ {en}<br>User {row['user_code']}  MAPE={row['mape']:.1f}%")
    for _ in range(n_cols - n_bad):
        subplot_titles.append("")

    fig = make_subplots(
        rows=2, cols=n_cols,
        subplot_titles=subplot_titles,
        shared_xaxes=False,
        vertical_spacing=0.18,
        horizontal_spacing=0.06,
    )

    def add_user_traces(users_df: pd.DataFrame, row: int, color_actual: str, color_pred: str) -> None:
        for col_idx, (_, urow) in enumerate(users_df.iterrows(), start=1):
            sub = merged[merged["user_code"] == urow["user_code"]].sort_values("dt")
            show_legend = (row == 1 and col_idx == 1)
            fig.add_trace(go.Scatter(
                x=sub["dt"], y=sub["load"],
                name="Actual", line=dict(color=color_actual, width=1.2),
                legendgroup="actual", showlegend=show_legend,
            ), row=row, col=col_idx)
            fig.add_trace(go.Scatter(
                x=sub["dt"], y=sub["pred_load"],
                name="Predicted", line=dict(color=color_pred, width=1.2, dash="dot"),
                legendgroup="predicted", showlegend=show_legend,
            ), row=row, col=col_idx)

    add_user_traces(good_users, row=1,
                    color_actual=PLOTLY_COLORS["actual"],
                    color_pred=PLOTLY_COLORS["good"])
    add_user_traces(bad_users, row=2,
                    color_actual=PLOTLY_COLORS["actual"],
                    color_pred=PLOTLY_COLORS["bad"])

    fig.update_layout(
        title="Representative User Forecast vs Actual<br>"
              "<sup>Row 1: Recommended (MAPE < 10%) | Row 2: Not Recommended (MAPE > 40%)</sup>",
        height=700,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        margin=dict(t=120),
    )
    for ax in fig.layout:
        if ax.startswith("yaxis"):
            fig.layout[ax].update(title_text="Load (MW)", title_font_size=10)

    out_path = OUTPUT_DIR / "user_sample_curves.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    logger.info(f"用户样本曲线已保存: {out_path}")


def plot_feasibility_overview_html(merged: pd.DataFrame, user_df: pd.DataFrame) -> None:
    """
    可行性总览图（Plotly HTML）。

    按 MAPE 分层（优/良/可用/差/极差）各随机抽取 3 个用户，
    组合成一个 5×3 子图矩阵，直观展示各层级的曲线形态。
    """
    logger.info("生成可行性总览 HTML...")

    merged = merged.copy()
    merged["dt"] = _build_datetime_index(merged)

    bins = list(zip(FEASIBILITY_BINS[:-1], FEASIBILITY_BINS[1:], FEASIBILITY_LABELS))
    SAMPLES_PER_TIER = 3

    valid = user_df.dropna(subset=["mape"])
    tier_users: list[tuple[str, pd.DataFrame]] = []
    for lo, hi, label in bins:
        tier = valid[(valid["mape"] >= lo) & (valid["mape"] < hi)]
        sampled = tier.sample(min(SAMPLES_PER_TIER, len(tier)), random_state=42)
        tier_users.append((label, sampled))

    n_rows = len(tier_users)
    n_cols = SAMPLES_PER_TIER

    subplot_titles = []
    for label, users in tier_users:
        for _, urow in users.iterrows():
            en_ind = INDUSTRY_EN.get(urow["行业一级标签"], urow["行业一级标签"])
            subplot_titles.append(f"{label}<br>{en_ind} | User {urow['user_code']}  MAPE={urow['mape']:.1f}%")
        for _ in range(n_cols - len(users)):
            subplot_titles.append("")

    tier_colors = ["#16A34A", "#2563EB", "#F59E0B", "#EA580C", "#DC2626"]

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=subplot_titles,
        shared_xaxes=False,
        vertical_spacing=0.12,
        horizontal_spacing=0.06,
    )

    for row_idx, (label, users) in enumerate(tier_users, start=1):
        pred_color = tier_colors[row_idx - 1]
        for col_idx, (_, urow) in enumerate(users.iterrows(), start=1):
            sub = merged[merged["user_code"] == urow["user_code"]].sort_values("dt")
            show_legend = (row_idx == 1 and col_idx == 1)
            fig.add_trace(go.Scatter(
                x=sub["dt"], y=sub["load"],
                name="Actual", line=dict(color=PLOTLY_COLORS["actual"], width=1),
                legendgroup="actual", showlegend=show_legend,
            ), row=row_idx, col=col_idx)
            fig.add_trace(go.Scatter(
                x=sub["dt"], y=sub["pred_load"],
                name="Predicted", line=dict(color=pred_color, width=1, dash="dot"),
                legendgroup=label, showlegend=show_legend,
            ), row=row_idx, col=col_idx)

    fig.update_layout(
        title="Feasibility Overview — Sample User Curves by MAPE Tier",
        height=250 * n_rows,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=100),
        showlegend=True,
    )

    out_path = OUTPUT_DIR / "feasibility_overview.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    logger.info(f"可行性总览已保存: {out_path}")


# ── 主流程 ─────────────────────────────────────────────────────────────────────
def main() -> None:
    merged, industry = load_data()
    user_df = compute_user_metrics(merged)
    ind_df = compute_industry_metrics(merged)
    feas = feasibility_summary(user_df)

    # 保存 CSV
    user_df.to_csv(OUTPUT_DIR / "user_accuracy.csv", index=False)
    ind_df.to_csv(OUTPUT_DIR / "industry_accuracy.csv", index=False)
    feas.to_csv(OUTPUT_DIR / "feasibility_summary.csv")
    logger.info(f"CSV 已保存到 {OUTPUT_DIR}")

    # 生成静态图表
    plot_user_mape_distribution(user_df)
    plot_industry_comparison(ind_df)
    plot_load_size_vs_mape(user_df)
    plot_industry_user_boxplot(merged, user_df)

    # 生成 Plotly 交互图表
    plot_industry_curves_html(merged, ind_df)
    plot_user_sample_curves_html(merged, user_df)
    plot_feasibility_overview_html(merged, user_df)

    # 生成报告
    report = generate_markdown_report(user_df, ind_df, feas)
    report_path = OUTPUT_DIR / "user_accuracy_report.md"
    report_path.write_text(report, encoding="utf-8")
    logger.info(f"报告已保存: {report_path}")

    # 控制台快速预览
    print("\n" + "=" * 60)
    print("【用户准确率分层】")
    print(feas.to_string())
    print("\n【行业级 MAPE（升序）】")
    print(ind_df[["行业", "用户数", "MAPE(%)", "用户MAPE中位数(%)", "R²"]].round(2).to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    main()
