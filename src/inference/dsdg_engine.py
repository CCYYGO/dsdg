"""
DSDG 推理引擎：用户级预测 + 公司级分时聚合。

设计目标：
1) 复用训练好的 DSDG checkpoint，逐个用户进行 d 日预测；
2) 将所有用户 d 日分时预测值按小时求和，得到公司级负荷预测；
3) 支持单日与连续多日预测；
4) 推理时负荷历史严格使用 d-1 及之前数据，温度窗口与训练阶段保持一致。
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.dsdg_dataloader import dsdg_collate_fn
from src.models.dsdg import DSDGModel, ModelConfig
from src.utils.day_type import generate_day_type

logger = logging.getLogger(__name__)


def _map_day_type_group(day_type_code: int) -> str:
    """Map day_type code to fine-grained groups."""
    if day_type_code <= 5:
        return "Workday"
    if day_type_code == 6:
        return "Saturday"
    if day_type_code == 7:
        return "Sunday"
    return f"Holiday_{day_type_code}"


def _day_group_to_index(day_type_group: str) -> float:
    """Convert day_type_group to numeric index for calendar feature."""
    if day_type_group == "Workday":
        return 0.0
    if day_type_group == "Saturday":
        return 1.0
    if day_type_group == "Sunday":
        return 2.0
    if day_type_group.startswith("Holiday_"):
        try:
            code = int(day_type_group.split("_", maxsplit=1)[1])
            return float(3 + max(0, min(8, code - 8)))
        except ValueError:
            return 0.0
    return 0.0


@dataclass
class InferenceConfig:
    """
    推理配置。

    默认窗口与训练一致，避免训练/推理特征分布不一致：
    - 负荷历史 21 天
    - 温度历史 7 天
    - 预测长度 pred_len（默认 24）
    """

    load_history_days: int = 21
    temp_history_days: int = 7
    pred_len: int = 24
    min_history_hours: int = 24
    batch_size: int = 256
    device: str = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


class _InferenceDataset(Dataset):
    """
    推理数据集（保留 user_code）。

    与训练数据集的差异：
    - 不包含 target；
    - 额外保留 user_code，便于输出逐户预测明细。
    """

    def __init__(self, samples: List[Dict[str, Any]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        return {
            "user_code": sample["user_code"],
            "load_seq": torch.tensor(sample["load_seq"], dtype=torch.float32),
            "temp_seq": torch.tensor(sample["temp_seq"], dtype=torch.float32),
            "load_len": torch.tensor(sample["load_len"], dtype=torch.long),
            "temp_len": torch.tensor(sample["temp_len"], dtype=torch.long),
            "industry_id": torch.tensor(sample["industry_id"], dtype=torch.long),
            "calendar_feat": torch.tensor(sample["calendar_feat"], dtype=torch.float32),
            # (num_candidates, prototype_dim)
            "prototype_candidates": torch.tensor(sample["prototype_candidates"], dtype=torch.float32),
        }


def _inference_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    推理批次拼接函数。

    复用训练阶段 `dsdg_collate_fn`：
    - 塞入占位 `target_seq` 通过公共拼接逻辑，拼接后移除；
    - 单独返回 user_code 列表用于结果回填。
    """
    user_codes = [item["user_code"] for item in batch]
    tensor_batch = []
    for item in batch:
        tensor_batch.append(
            {
                "load_seq": item["load_seq"],
                "temp_seq": item["temp_seq"],
                "load_len": item["load_len"],
                "temp_len": item["temp_len"],
                "industry_id": item["industry_id"],
                "calendar_feat": item["calendar_feat"],
                "prototype_candidates": item["prototype_candidates"],
                "target_seq": torch.zeros(1, dtype=torch.float32),
            }
        )
    collated = dsdg_collate_fn(tensor_batch)
    collated.pop("target_seq")
    collated["user_code"] = user_codes
    return collated


class DSDGPortfolioEngine:
    """
    DSDG 组合预测引擎。

    输入：
    - 训练得到的 checkpoint
    - 训练 summary（含 model_config/data_config/industry_to_id）
    - 可选 AIPL 先验库

    输出：
    - 用户级预测明细
    - 公司级（售电公司代理用户）分时聚合预测
    """

    def __init__(
        self,
        data_dir: Path,
        checkpoint_path: Path,
        summary_path: Path,
        prototype_path: Optional[Path] = None,
        device: Optional[str] = None,
    ):
        self.data_dir = Path(data_dir)
        self.checkpoint_path = Path(checkpoint_path)
        self.summary_path = Path(summary_path)
        self.prototype_path = Path(prototype_path) if prototype_path else None

        # summary 用于恢复“训练时配置语义”，保证推理一致性。
        with open(self.summary_path, "r", encoding="utf-8") as file:
            self.summary = json.load(file)

        model_cfg = self.summary["model_config"]
        self.model = DSDGModel(ModelConfig(**model_cfg))
        # 先在 CPU 上加载权重，再迁移到目标 device。
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        self.model.load_state_dict(checkpoint["model_state_dict"])

        infer_device = device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.device = torch.device(infer_device)
        self.model.to(self.device)
        self.model.eval()

        data_cfg = self.summary.get("data_config", {})
        self.infer_config = InferenceConfig(
            load_history_days=int(data_cfg.get("load_history_days", 21)),
            temp_history_days=int(data_cfg.get("temp_history_days", 7)),
            pred_len=int(data_cfg.get("pred_len", model_cfg.get("pred_len", 24))),
            min_history_hours=int(data_cfg.get("min_history_hours", 24)),
            batch_size=int(data_cfg.get("batch_size", 256)),
            device=str(self.device),
        )

        # 行业索引必须与训练时 embedding 索引一致。
        mapping = self.summary.get("industry_to_id", {})
        self.industry_to_id = {str(k): int(v) for k, v in mapping.items()}
        self.prototype_map, self.prototype_bank, self.prototype_dim = self._load_prototype_bank()
        self.top_k = int(self.summary["model_config"].get("top_k", 3))
        self.merged = self._prepare_inference_frame()

    def forecast_portfolio_for_date(self, target_date: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        对指定 `target_date` 进行组合预测。

        这是单日便捷入口，内部复用区间预测逻辑。
        """
        return self.forecast_portfolio_for_range(target_date, target_date)

    def forecast_portfolio_for_range(
        self,
        start_date: str,
        end_date: str,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        对 `[start_date, end_date]` 区间内的每一天执行组合预测。

        过程：
        1) 对区间内每个 target_date，为每个用户构建 1 条推理样本；
        2) 批量前向得到每个用户 `pred_len` 小时预测；
        3) 将所有日期的逐户结果拼接；
        4) 按 `target_date + hour` 聚合得到公司级预测。
        """
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        if end_ts < start_ts:
            raise ValueError("end_date must be greater than or equal to start_date.")

        user_frames: List[pd.DataFrame] = []
        for target_ts in pd.date_range(start=start_ts, end=end_ts, freq="D"):
            target_date = target_ts.strftime("%Y-%m-%d")
            samples = self._build_inference_samples(target_date)
            if not samples:
                logger.warning("No valid user samples for inference on %s.", target_date)
                continue
            user_frames.append(self._forecast_user_samples(samples=samples, target_date=target_date))

        if not user_frames:
            raise ValueError("No valid user samples for the requested forecast range.")

        user_forecast_df = pd.concat(user_frames, ignore_index=True)
        portfolio_df = (
            user_forecast_df.groupby(["target_date", "hour"], as_index=False)["pred_load"]
            .sum()
            .rename(columns={"pred_load": "pred_load_sum"})
        )
        return user_forecast_df, portfolio_df

    def _forecast_user_samples(
        self,
        samples: List[Dict[str, Any]],
        target_date: str,
    ) -> pd.DataFrame:
        """对单个 `target_date` 的全量用户样本执行批量推理。"""
        dataset = _InferenceDataset(samples)
        loader = DataLoader(
            dataset,
            batch_size=self.infer_config.batch_size,
            shuffle=False,
            collate_fn=_inference_collate_fn,
        )

        rows: List[Dict[str, Any]] = []
        # 推理阶段关闭梯度，节省显存和计算。
        with torch.no_grad():
            for batch in loader:
                user_codes = batch["user_code"]
                model_inputs = {
                    "load_seq": batch["load_seq"].to(self.device),
                    "temp_seq": batch["temp_seq"].to(self.device),
                    "load_len": batch["load_len"].to(self.device),
                    "temp_len": batch["temp_len"].to(self.device),
                    "prototype_candidates": batch["prototype_candidates"].to(self.device),
                    "prototype_num": batch["prototype_num"].to(self.device),
                    "industry_id": batch["industry_id"].to(self.device),
                    "calendar_feat": batch["calendar_feat"].to(self.device),
                }
                pred, aux = self.model.forward_with_aux(**model_inputs)
                # 推理输出需还原到原始量纲（pred 为归一化空间）
                # 反归一化链：逆 affine（若有）→ 逆 z-score
                mean, std, weight, bias = aux["norm_stats"]
                if weight is not None and bias is not None:
                    pred = (pred - bias) / weight
                pred = pred * std.squeeze(-1) + mean.squeeze(-1)
                pred_np = pred.detach().cpu().numpy()

                # 逐户展开 (B, pred_len) 为明细表。
                for sample_idx, user_code in enumerate(user_codes):
                    for hour_idx in range(pred_np.shape[1]):
                        rows.append(
                            {
                                "user_code": str(user_code),
                                "target_date": target_date,
                                "hour": int(hour_idx),
                                "pred_load": float(pred_np[sample_idx, hour_idx]),
                            }
                        )

        return pd.DataFrame(rows)

    def _build_inference_samples(self, target_date: str) -> List[Dict[str, Any]]:
        """
        为所有代理用户构建推理样本。

        每个用户只构建 1 条样本（预测同一个 target_date）。
        """
        # 若 summary 缺失映射，回退为排序映射（可跑，但不保证与训练完全一致）。
        if not self.industry_to_id:
            unique_industries = sorted(self.merged["industry_name"].unique().tolist())
            self.industry_to_id = {name: idx for idx, name in enumerate(unique_industries)}
            logger.warning("industry_to_id not found in summary; fallback to sorted mapping.")

        target_ts = pd.Timestamp(target_date)
        target_end = target_ts + pd.Timedelta(hours=self.infer_config.pred_len)
        load_hist_start = target_ts - pd.Timedelta(days=self.infer_config.load_history_days)
        temp_hist_start = target_ts - pd.Timedelta(days=self.infer_config.temp_history_days)
        day_group = self._day_type_group(target_date)

        samples: List[Dict[str, Any]] = []
        # 遍历代理用户，逐个构造输入样本。
        for user_code, user_df in self.merged.groupby("user_code", sort=False):
            user_df = user_df.dropna(subset=["temp"]).set_index("date_time").sort_index()
            if user_df.empty:
                continue

            # 关键约束：负荷输入仅取 target_date 之前数据，温度窗口与训练阶段一致。
            load_hist = user_df.loc[
                (user_df.index >= load_hist_start) & (user_df.index < target_ts),
                "load",
            ]
            temp_hist = user_df.loc[
                (user_df.index >= temp_hist_start) & (user_df.index < target_end),
                "temp",
            ]
            if len(load_hist) < self.infer_config.min_history_hours:
                continue
            if len(temp_hist) < self.infer_config.min_history_hours:
                continue

            anchor = user_df.loc[user_df.index < target_ts]
            if anchor.empty:
                continue
            latest_row = anchor.iloc[-1]
            industry_name = str(latest_row["industry_name"])
            industry_id = self.industry_to_id.get(industry_name, self.industry_to_id.get("UNKNOWN", 0))

            # 为当前用户组装模型所需字段。
            samples.append(
                {
                    "user_code": str(user_code),
                    "load_seq": load_hist.values.astype(np.float32),
                    "temp_seq": temp_hist.values.astype(np.float32),
                    "load_len": int(len(load_hist)),
                    "temp_len": int(len(temp_hist)),
                    "industry_id": int(industry_id),
                    "calendar_feat": self._calendar_feature(target_date, day_group),
                    # (num_candidates, prototype_dim)
                    "prototype_candidates": self._resolve_prototype_candidates(industry_name, day_group),
                }
            )
        return samples

    def _prepare_inference_frame(self) -> pd.DataFrame:
        """读取并标准化推理所需的负荷、行业与温度明细。"""
        load_df = pd.read_feather(self.data_dir / "data_his_load.feather")
        industry_df = pd.read_feather(self.data_dir / "user_industry.feather")
        temp_df = pd.read_feather(self.data_dir / "temperature.feather")

        load_df["date_time"] = pd.to_datetime(load_df["date_time"])
        load_df["hour"] = load_df["hour"].astype(int)
        load_df["load"] = load_df["load"].astype(float)
        temp_df["date_time"] = pd.to_datetime(temp_df["date_time"])
        temp_df = temp_df.rename(columns={"TMP": "temp"})

        merged = (
            load_df.merge(industry_df, on="user_code", how="left")
            .merge(temp_df, on="date_time", how="left")
            .sort_values(["user_code", "date_time"])
        )
        merged["industry_name"] = merged["行业一级标签"].fillna("UNKNOWN").astype(str)
        return merged

    def _load_prototype_bank(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], int]:
        """
        加载 AIPL 原型库，同时构建按 day_type_group 分组的候选矩阵。

        返回：
        - prototype_map: {industry||day_type -> vector}
        - prototype_bank: {day_type_group -> (num_candidates, dim)}
        - prototype_dim: 原型向量维度
        """
        fallback_dim = int(self.summary["model_config"].get("prototype_dim", 24))
        if self.prototype_path is None:
            return {}, {}, fallback_dim
        if not self.prototype_path.exists():
            logger.warning("Prototype file not found at %s.", self.prototype_path)
            return {}, {}, fallback_dim

        with open(self.prototype_path, "r", encoding="utf-8") as file:
            raw = json.load(file)

        mapping: Dict[str, np.ndarray] = {}
        bank_lists: Dict[str, List[List[float]]] = {}
        dim = 0
        for proto in raw.values():
            industry = str(proto.get("industry", "UNKNOWN"))
            day_type = str(proto.get("day_type", "Workday"))
            vector = proto.get("prototype", [])
            if not isinstance(vector, list) or not vector:
                continue
            dim = len(vector)
            mapping[self._prototype_key(industry, day_type)] = np.asarray(vector, dtype=np.float32)
            bank_lists.setdefault(day_type, []).append(vector)

        if dim == 0:
            dim = fallback_dim
        bank = {
            day_type: np.array(protos, dtype=np.float32)
            for day_type, protos in bank_lists.items()
        }
        return mapping, bank, dim

    def _resolve_prototype_candidates(self, industry_name: str, day_group: str) -> np.ndarray:
        """
        获取同一 day_type_group 下的所有候选原型矩阵。

        返回 (num_candidates, prototype_dim)，与数据管线保持一致。
        """
        candidates = self.prototype_bank.get(day_group)
        if candidates is not None and len(candidates) > 0:
            return candidates

        key = self._prototype_key(industry_name, day_group)
        vector = self.prototype_map.get(key)
        if vector is not None:
            return vector.reshape(1, -1)

        return np.zeros((1, self.prototype_dim), dtype=np.float32)

    @staticmethod
    def _prototype_key(industry_name: str, day_group: str) -> str:
        return f"{industry_name}||{day_group}"

    @staticmethod
    def _day_type_group(date_value: str) -> str:
        code = generate_day_type(date_value)
        return _map_day_type_group(int(code))

    @staticmethod
    def _calendar_feature(target_date: str, day_group: str) -> np.ndarray:
        """
        构造推理阶段日历特征，保持与训练阶段同构。
        """
        ts = pd.Timestamp(target_date)
        day_of_week = ts.dayofweek
        month = ts.month
        day_of_year = ts.dayofyear
        is_weekend = 1.0 if day_of_week >= 5 else 0.0
        day_group_id = _day_group_to_index(day_group)
        return np.asarray(
            [
                float(day_of_week) / 6.0,
                float(month) / 12.0,
                is_weekend,
                day_group_id / 11.0,
                np.sin(2 * np.pi * day_of_year / 366.0),
                np.cos(2 * np.pi * day_of_year / 366.0),
            ],
            dtype=np.float32,
        )
