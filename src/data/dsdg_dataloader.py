"""
DSDG 小时级数据管线。

该模块负责把原始业务数据（用户负荷、温度、行业标签）切片成 DSDG 可直接训练的样本。

核心约束：
1) 预测目标为 d 日时，输入只允许使用 d-1 及之前数据，严格避免泄露；
2) 负荷窗口默认 21 天，温度窗口默认 7 天（均可配置）；
3) 支持变长序列，collate 时统一 padding，并保留真实长度供 GRU 使用；
4) 每个样本同时携带行业 embedding 索引、日历特征、AIPL 先验向量。
"""

import json
import hashlib
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.data.auditor import DataAuditor
from src.utils.day_type import generate_day_type

logger = logging.getLogger(__name__)


def _map_day_type_group(day_type_code: int) -> str:
    """
    映射 day_type 到细粒度分组标签。

    规则：
    - 0~5: Workday
    - 6: Saturday
    - 7: Sunday
    - 8~16: Holiday_<code>
    """
    if day_type_code <= 5:
        return "Workday"
    if day_type_code == 6:
        return "Saturday"
    if day_type_code == 7:
        return "Sunday"
    return f"Holiday_{day_type_code}"


def _day_group_to_index(day_type_group: str) -> float:
    """
    将 day_type_group 转为数值索引。

    编码：
    - Workday -> 0
    - Saturday -> 1
    - Sunday -> 2
    - Holiday_8..Holiday_16 -> 3..11
    """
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
class DSDGDataConfig:
    """
    DSDG 数据构建配置。

    说明：
    - 时间切分参数遵循成对 start/end 规则，保证可追踪和避免歧义；
    - `pred_len` 表示从 d 日 00:00 开始向后预测的小时数；
    - `min_history_hours` 用于过滤历史不足的用户样本。
    """

    train_start_date: str = "2023-01-01"
    train_end_date: str = "2024-06-01"
    val_start_date: str = "2024-06-01"
    val_end_date: str = "2024-07-01"
    test_start_date: str = "2024-07-01"
    test_end_date: Optional[str] = None
    load_history_days: int = 21
    temp_history_days: int = 7
    pred_len: int = 24
    min_history_hours: int = 24
    batch_size: int = 64
    num_workers: int = 0
    max_users: Optional[int] = None
    enable_sample_cache: bool = True
    cache_dir: Optional[str] = None
    cache_version: str = "v5"
    top_k_prototypes: int = 3
    industry_index_path: Optional[str] = None
    """行业→idx 映射 JSON 文件路径（由 build_industry_index 生成）。
    设置后从文件加载，完全跳过运行时推断，保证跨实验 embedding 索引稳定。
    未设置时自动按字母序推断，并在日志中打印映射以便后续固化。"""


class DSDGDataset(Dataset):
    """DSDG 样本数据集（训练/验证/测试共用）。"""

    def __init__(self, samples: List[Dict[str, Any]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        return {
            "load_seq": torch.tensor(sample["load_seq"], dtype=torch.float32),
            "temp_seq": torch.tensor(sample["temp_seq"], dtype=torch.float32),
            "load_len": torch.tensor(sample["load_len"], dtype=torch.long),
            "temp_len": torch.tensor(sample["temp_len"], dtype=torch.long),
            "industry_id": torch.tensor(sample["industry_id"], dtype=torch.long),
            "calendar_feat": torch.tensor(sample["calendar_feat"], dtype=torch.float32),
            # prototype_candidates: (num_candidates, prototype_dim)
            "prototype_candidates": torch.tensor(sample["prototype_candidates"], dtype=torch.float32),
            "target_seq": torch.tensor(sample["target_seq"], dtype=torch.float32),
        }


def dsdg_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    DSDG 的批处理拼接函数。

    关键点：
    - 序列字段（load_seq/temp_seq）使用 0 填充到同一长度；
    - 真实长度（load_len/temp_len）单独保留，用于 pack_padded_sequence；
    - prototype_candidates 形状为 (num_candidates, prototype_dim)，各样本候选数量可能
      不同（不同日类型的行业原型数量不同），pad 至 batch 内最大候选数后 stack 成
      (B, max_candidates, prototype_dim)，同时输出 prototype_num 记录各样本真实候选数。
    """

    load_seq = [item["load_seq"] for item in batch]
    temp_seq = [item["temp_seq"] for item in batch]

    load_padded = pad_sequence(load_seq, batch_first=True, padding_value=0.0)
    temp_padded = pad_sequence(temp_seq, batch_first=True, padding_value=0.0)

    cands = [item["prototype_candidates"] for item in batch]
    prototype_num = torch.tensor([c.shape[0] for c in cands], dtype=torch.long)
    max_cands = int(prototype_num.max().item())
    proto_dim = cands[0].shape[1]
    cands_padded = torch.zeros(len(batch), max_cands, proto_dim, dtype=torch.float32)
    for i, c in enumerate(cands):
        cands_padded[i, : c.shape[0], :] = c

    return {
        "load_seq": load_padded,
        "temp_seq": temp_padded,
        "load_len": torch.stack([item["load_len"] for item in batch]),
        "temp_len": torch.stack([item["temp_len"] for item in batch]),
        "industry_id": torch.stack([item["industry_id"] for item in batch]),
        "calendar_feat": torch.stack([item["calendar_feat"] for item in batch]),
        # (B, max_candidates, prototype_dim)
        "prototype_candidates": cands_padded,
        # (B,) 各样本真实候选数
        "prototype_num": prototype_num,
        "target_seq": torch.stack([item["target_seq"] for item in batch]),
    }


class DSDGDataModule:
    """
    DSDG 数据模块。

    对外暴露 `build_dataloaders()`，一次性产出 train/val/test 三个 DataLoader。
    """

    def __init__(
        self,
        data_dir: Path,
        config: DSDGDataConfig,
        prototype_path: Optional[Path] = None,
    ):
        self.data_dir = Path(data_dir)
        self.config = config
        self.prototype_path = Path(prototype_path) if prototype_path else None

        self.auditor = DataAuditor(self.data_dir)
        self._prototype_map: Dict[str, List[float]] = {}
        # day_type_group -> list of (num_candidates, prototype_dim) np.ndarray
        self._prototype_bank: Dict[str, np.ndarray] = {}
        self._industry_to_id: Dict[str, int] = self._load_industry_index()
        self._prototype_dim: int = 0

    @property
    def calendar_dim(self) -> int:
        """Calendar feature dimension."""
        return 6

    @property
    def num_industries(self) -> int:
        """Number of unique industries in mapping."""
        return len(self._industry_to_id)

    @property
    def prototype_dim(self) -> int:
        """Prototype feature dimension."""
        return self._prototype_dim

    @property
    def industry_to_id(self) -> Dict[str, int]:
        """Industry-to-index mapping used by embedding."""
        return dict(self._industry_to_id)

    def build_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        构建 train/val/test DataLoader。

        流程：
        1) 合并并标准化原始表结构；
        2) 加载 AIPL 先验库；
        3) 按时间切分构建样本；
        4) 通过统一 collate_fn 支持变长输入。
        """
        merged = self._prepare_merged_frame()
        self._load_prototypes()

        train_samples = self._get_split_samples(
            merged=merged,
            start_date=self.config.train_start_date,
            end_date=self.config.train_end_date,
        )
        val_samples = self._get_split_samples(
            merged=merged,
            start_date=self.config.val_start_date,
            end_date=self.config.val_end_date,
        )
        test_samples = self._get_split_samples(
            merged=merged,
            start_date=self.config.test_start_date,
            end_date=self.config.test_end_date,
        )

        logger.info(
            "DSDG samples built - train: %d, val: %d, test: %d",
            len(train_samples),
            len(val_samples),
            len(test_samples),
        )

        train_loader = DataLoader(
            DSDGDataset(train_samples),
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            collate_fn=dsdg_collate_fn,
        )
        val_loader = DataLoader(
            DSDGDataset(val_samples),
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=dsdg_collate_fn,
        )
        test_loader = DataLoader(
            DSDGDataset(test_samples),
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            collate_fn=dsdg_collate_fn,
        )
        return train_loader, val_loader, test_loader

    # ------------------------------------------------------------------
    # 行业索引
    # ------------------------------------------------------------------

    def _load_industry_index(self) -> Dict[str, int]:
        """
        从配置的 JSON 文件加载行业→idx 映射。

        文件不存在或未配置时返回空字典，后续由 _prepare_merged_frame 推断并填充。
        """
        if self.config.industry_index_path is None:
            return {}
        index_path = Path(self.config.industry_index_path)
        if not index_path.exists():
            logger.warning("industry_index_path 指定的文件不存在: %s，将退回自动推断。", index_path)
            return {}
        with open(index_path, "r", encoding="utf-8") as fh:
            mapping = json.load(fh)
        logger.info("从 %s 加载行业索引，共 %d 个行业。", index_path, len(mapping))
        return {str(k): int(v) for k, v in mapping.items()}

    # ------------------------------------------------------------------
    # 缓存层：内容指纹驱动
    # ------------------------------------------------------------------

    def _get_split_samples(
        self,
        merged: pd.DataFrame,
        start_date: str,
        end_date: Optional[str],
    ) -> List[Dict[str, Any]]:
        """
        获取一个时间区间的样本（优先命中内容缓存，未命中则重建）。

        缓存以"内容指纹"为标识，不绑定 split 名称。两个区间只要产出的真实
        target_date 范围和配置项完全相同，就会命中同一份缓存。
        """
        if self.config.enable_sample_cache:
            cached = self._load_cached_samples_if_available(start_date, end_date)
            if cached is not None:
                return cached
            logger.info(
                "No valid sample cache found for %s -> %s, rebuilding.",
                start_date,
                end_date,
            )

        samples = self._build_samples_for_range(
            merged=merged,
            start_date=start_date,
            end_date=end_date,
        )
        if self.config.enable_sample_cache:
            self._save_samples_to_cache(samples)
        return samples

    def _cache_root(self) -> Path:
        """返回缓存根目录。"""
        if self.config.cache_dir is not None:
            return Path(self.config.cache_dir)
        return self.data_dir / ".cache" / "dsdg_samples"

    def _extract_content_fingerprint_fields(
        self,
        samples: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        从已构建的 samples 中提取内容指纹字段。

        指纹反映数据的真实内容，而非构建意图：
        - actual_start_date / actual_end_date 来自 samples 中最早/最晚的 target_date，
          准确体现数据覆盖范围（受实际数据可用性裁剪后的结果）；
        - 配置项决定每条样本的序列长度，同样是内容的一部分。
        """
        if samples:
            target_dates = [s["target_date"] for s in samples]
            actual_start = min(target_dates)
            actual_end = max(target_dates)
        else:
            actual_start = ""
            actual_end = ""

        return {
            "actual_start_date": actual_start,
            "actual_end_date": actual_end,
            "load_history_days": self.config.load_history_days,
            "temp_history_days": self.config.temp_history_days,
            "pred_len": self.config.pred_len,
            "min_history_hours": self.config.min_history_hours,
            "max_users": self.config.max_users,
        }

    def _build_content_fingerprint(
        self,
        content_fp_fields: Dict[str, Any],
    ) -> str:
        """
        基于内容指纹字段计算 SHA256 摘要（取前16位）。

        cache_version 纳入哈希，格式升级后自动产生新文件名，避免误读旧缓存。
        """
        payload = {
            "content_fingerprint": content_fp_fields,
            "cache_version": self.config.cache_version,
        }
        payload_str = json.dumps(payload, ensure_ascii=True, sort_keys=True)
        return hashlib.sha256(payload_str.encode("utf-8")).hexdigest()[:16]

    def _load_cached_samples_if_available(
        self,
        start_date: str,
        end_date: Optional[str],
    ) -> Optional[List[Dict[str, Any]]]:
        """
        扫描 cache_root 中所有 pkl 文件，找到内容匹配的缓存并返回。

        匹配策略：
        1. cache_version 须一致；
        2. 所有配置项须完全相同；
        3. 缓存的 actual_start_date >= start_date，
           且 actual_end_date <= end_date（end_date=None 表示开放右端，不限制）。

        数据源固定，不检查文件属性。
        """
        cache_root = self._cache_root()
        if not cache_root.exists():
            return None

        pkl_files = list(cache_root.glob("*.pkl"))
        if not pkl_files:
            return None

        config_fields = {
            "load_history_days": self.config.load_history_days,
            "temp_history_days": self.config.temp_history_days,
            "pred_len": self.config.pred_len,
            "min_history_hours": self.config.min_history_hours,
            "max_users": self.config.max_users,
        }
        start_ts = pd.Timestamp(start_date).date()
        end_ts = pd.Timestamp(end_date).date() if end_date is not None else None

        for pkl_file in sorted(pkl_files):
            try:
                with open(pkl_file, "rb") as fh:
                    payload = pickle.load(fh)
            except Exception as exc:
                logger.warning("Failed to read cache file %s: %s", pkl_file, exc)
                continue

            if payload.get("cache_version") != self.config.cache_version:
                continue

            cached_fp = payload.get("content_fingerprint", {})

            # 配置项须完全一致
            config_match = all(cached_fp.get(k) == v for k, v in config_fields.items())
            if not config_match:
                continue

            # actual 日期范围须落在请求范围内
            cached_start_str = cached_fp.get("actual_start_date", "")
            cached_end_str = cached_fp.get("actual_end_date", "")
            if not cached_start_str or not cached_end_str:
                continue
            try:
                cached_start = pd.Timestamp(cached_start_str).date()
                cached_end = pd.Timestamp(cached_end_str).date()
            except Exception:
                continue

            if cached_start < start_ts:
                continue
            if end_ts is not None and cached_end > end_ts:
                continue

            samples = payload.get("samples")
            if not isinstance(samples, list):
                continue

            logger.info(
                "Loaded sample cache from %s (actual %s -> %s)",
                pkl_file,
                cached_start_str,
                cached_end_str,
            )
            return samples

        return None

    def _save_samples_to_cache(
        self,
        samples: List[Dict[str, Any]],
    ) -> None:
        """
        将 samples 以内容指纹为文件名保存到缓存目录。

        Payload 结构：
        - content_fingerprint: 内容指纹字段（actual 日期范围 + 配置项）
        - cache_version: 格式版本
        - samples: 样本列表
        """
        cache_root = self._cache_root()
        cache_root.mkdir(parents=True, exist_ok=True)

        fp_fields = self._extract_content_fingerprint_fields(samples)
        fp_hash = self._build_content_fingerprint(fp_fields)
        cache_file = cache_root / f"{fp_hash}.pkl"

        payload = {
            "content_fingerprint": fp_fields,
            "cache_version": self.config.cache_version,
            "samples": samples,
        }
        with open(cache_file, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(
            "Saved sample cache to %s (actual %s -> %s)",
            cache_file,
            fp_fields["actual_start_date"],
            fp_fields["actual_end_date"],
        )

    # ------------------------------------------------------------------
    # 数据准备
    # ------------------------------------------------------------------

    def _prepare_merged_frame(self) -> pd.DataFrame:
        """
        读取并合并负荷、行业、温度数据。

        输出 DataFrame 会补齐：
        - industry_name / industry_id（用于 embedding）；
        - day_type_group（用于选择 AIPL 原型和日历上下文）。
        """
        load_df = self.auditor.load_df.copy()
        industry_df = self.auditor.industry_df.copy()
        temp_df = pd.read_feather(self.data_dir / "temperature.feather")

        # 仅用于调试/快速实验：提前裁剪用户数量，可显著降低构样耗时。
        if self.config.max_users is not None:
            selected_users = sorted(industry_df["user_code"].astype(str).unique().tolist())[: self.config.max_users]
            load_df = load_df[load_df["user_code"].astype(str).isin(selected_users)].copy()
            industry_df = industry_df[industry_df["user_code"].astype(str).isin(selected_users)].copy()

        load_df["date_time"] = pd.to_datetime(load_df["date_time"])
        load_df["biz_date"] = pd.to_datetime(load_df["biz_date"]).dt.date
        load_df["hour"] = load_df["hour"].astype(int)
        load_df["load"] = load_df["load"].astype(float)

        temp_df["date_time"] = pd.to_datetime(temp_df["date_time"])
        temp_df = temp_df.rename(columns={"TMP": "temp"})
        temp_df["temp"] = temp_df["temp"].astype(float)

        merged = (
            load_df.merge(industry_df, on="user_code", how="left")
            .merge(temp_df, on="date_time", how="left")
            .sort_values(["user_code", "date_time"])
        )
        merged["industry_name"] = merged["行业一级标签"].fillna("UNKNOWN").astype(str)

        if self._industry_to_id:
            unknown_industries = set(merged["industry_name"].unique()) - set(self._industry_to_id)
            if unknown_industries:
                logger.warning(
                    "以下行业不在已加载的行业索引中，将映射为 -1（会导致 embedding 越界）: %s",
                    sorted(unknown_industries),
                )
        else:
            unique_industry = sorted(merged["industry_name"].unique().tolist())
            self._industry_to_id = {name: idx for idx, name in enumerate(unique_industry)}
            logger.info(
                "未配置 industry_index_path，已按字母序自动推断行业索引。"
                "建议运行 python -m src.data.build_industry_index 固化后设置 industry_index_path。\n%s",
                json.dumps(self._industry_to_id, ensure_ascii=False, indent=2),
            )
        merged["industry_id"] = merged["industry_name"].map(self._industry_to_id).fillna(-1).astype(int)

        # day_type 计算较重：按"唯一日期"计算一次，再映射回明细，避免逐行调用。
        unique_dates = merged["biz_date"].dropna().unique().tolist()
        day_group_map = {day: self._day_type_group(day) for day in unique_dates}
        merged["day_type_group"] = merged["biz_date"].map(day_group_map)

        return merged

    def _load_prototypes(self) -> None:
        """
        加载 AIPL 先验库，同时构建按 day_type_group 分组的候选原型矩阵。

        原型键格式统一为：`industry||day_type_group`。
        若先验文件缺失，则回退为全零向量，保证训练流程不中断。

        _prototype_bank[day_type_group] 存储该日类型下所有行业的原型向量堆叠成的矩阵
        (num_candidates, prototype_dim)，供模型侧 TopK 均值计算。
        """
        if self.prototype_path is None or not self.prototype_path.exists():
            logger.warning("Prototype file not found, fallback to zero vectors.")
            self._prototype_map = {}
            self._prototype_bank = {}
            self._prototype_dim = 24
            return

        with open(self.prototype_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        prototype_map: Dict[str, List[float]] = {}
        # day_type_group -> list of prototype arrays
        bank_lists: Dict[str, List[List[float]]] = {}
        dim = 0
        for value in data.values():
            industry = str(value.get("industry", "UNKNOWN"))
            day_type = str(value.get("day_type", "Workday"))
            prototype = value.get("prototype", [])
            if isinstance(prototype, list) and prototype:
                dim = len(prototype)
                key = self._prototype_key(industry, day_type)
                prototype_map[key] = prototype
                bank_lists.setdefault(day_type, []).append(prototype)

        self._prototype_map = prototype_map
        self._prototype_dim = dim if dim > 0 else 24
        self._prototype_bank = {
            day_type: np.array(protos, dtype=np.float32)
            for day_type, protos in bank_lists.items()
        }
        logger.info(
            "Loaded prototype bank: %d entries, %d day_type_groups",
            len(self._prototype_map),
            len(self._prototype_bank),
        )

    def _build_samples_for_range(
        self,
        merged: pd.DataFrame,
        start_date: str,
        end_date: Optional[str],
    ) -> List[Dict[str, Any]]:
        """
        为一个时间区间构建样本（按用户逐个展开）。

        关键约束：
        - 不会把历史窗口卡死在 split 的 start_date；
        - 对于 target_date=start_date 的样本，仍可使用 `start_date - history_days` 的历史。

        这里会做"最小必要范围裁剪"来提速：
        - 左边界：start_date - max(load_history_days, temp_history_days)，若数据不足则压缩；
        - 右边界：end_date + pred_len 小时（若 end_date 存在），若数据不足则压缩。
        """
        start = pd.Timestamp(start_date).date()
        end = pd.Timestamp(end_date).date() if end_date is not None else None

        lookback_days = max(self.config.load_history_days, self.config.temp_history_days)
        left_boundary_ts = pd.Timestamp(start_date) - pd.Timedelta(days=lookback_days)

        # 压缩到数据实际覆盖范围（若数据最早时间晚于理论左边界）
        data_min_ts = merged["date_time"].min()
        left_boundary_ts = max(left_boundary_ts, data_min_ts)

        split_merged = merged[merged["date_time"] >= left_boundary_ts]
        if end_date is not None:
            right_boundary_ts = pd.Timestamp(end_date) + pd.Timedelta(hours=self.config.pred_len)
            # 压缩到数据实际覆盖范围
            data_max_ts = merged["date_time"].max()
            right_boundary_ts = min(right_boundary_ts, data_max_ts + pd.Timedelta(hours=1))
            split_merged = split_merged[split_merged["date_time"] < right_boundary_ts]

        samples: List[Dict[str, Any]] = []
        grouped = split_merged.groupby("user_code", sort=False)
        total_users = int(split_merged["user_code"].nunique())
        if self.config.max_users is not None:
            total_users = min(total_users, self.config.max_users)

        user_iter = tqdm(
            grouped,
            total=total_users,
            desc=f"Building samples {start} -> {end if end is not None else 'open'}",
            leave=False,
        )
        for user_index, (_, user_df) in enumerate(user_iter):
            if self.config.max_users is not None and user_index >= self.config.max_users:
                break
            samples.extend(self._build_user_samples(user_df, start, end))

        return samples

    def _build_user_samples(
        self,
        user_df: pd.DataFrame,
        start: pd.Timestamp.date,
        end: Optional[pd.Timestamp.date],
    ) -> List[Dict[str, Any]]:
        """
        在用户时间轴上按日滚动生成样本。

        每个自然日尝试构造一条"预测 d 日"的样本，若历史或标签不足则跳过。
        """
        user_df = user_df.sort_values("date_time").copy()
        user_df = user_df.dropna(subset=["temp"])
        if user_df.empty:
            return []

        index = user_df.set_index("date_time")
        first_day = index.index.min().date()
        last_day = index.index.max().date()

        date_cursor = max(start, first_day)
        end_day = min(end, last_day) if end is not None else last_day

        # pred_len 会限制可作为"预测起点"的最晚日期，提前裁剪可减少无效循环。
        max_target_start_ts = index.index.max() - pd.Timedelta(hours=self.config.pred_len - 1)
        end_day = min(end_day, max_target_start_ts.date())
        if date_cursor > end_day:
            return []

        # 使用 date_range 生成每日预测起点，减少 while+Timestamp 的循环开销。
        target_dates = pd.date_range(start=date_cursor, end=end_day, freq="D")
        sample_iter = (self._build_one_sample(index, ts.date()) for ts in target_dates)
        return [sample for sample in sample_iter if sample is not None]

    def _build_one_sample(
        self,
        user_indexed: pd.DataFrame,
        target_date: pd.Timestamp.date,
    ) -> Optional[Dict[str, Any]]:
        """
        构建单条样本（目标为 `target_date`）。

        时间窗口定义：
        - 负荷历史：`[d-21天, d)`；
        - 温度序列：`[d-7天, d+pred_len小时)`，含预测日当天温度（可由订阅的温度预报获得，无泄露）；
        - 预测标签：`[d, d+pred_len小时)`。

        注意：负荷输入严格使用 `< d` 的历史数据；温度由于有预报数据源，
        可合法延伸至预测日全天，为模型提供更强的气象先验。
        """
        # d 日 00:00 作为预测起点
        target_start = pd.Timestamp(target_date)
        target_end = target_start + pd.Timedelta(hours=self.config.pred_len)
        history_end = target_start

        load_hist_start = history_end - pd.Timedelta(days=self.config.load_history_days)
        temp_hist_start = history_end - pd.Timedelta(days=self.config.temp_history_days)

        load_hist = user_indexed.loc[
            (user_indexed.index >= load_hist_start) & (user_indexed.index < history_end),
            "load",
        ]
        # 温度序列含历史 + 预测日当天（来自温度预报，不存在数据泄露）
        temp_hist = user_indexed.loc[
            (user_indexed.index >= temp_hist_start) & (user_indexed.index < target_end),
            "temp",
        ]
        target = user_indexed.loc[
            (user_indexed.index >= target_start) & (user_indexed.index < target_end),
            "load",
        ]

        # 标签长度不足（未来小时缺失）时，样本不可用。
        if len(target) < self.config.pred_len:
            return None
        # 历史过短会破坏序列建模稳定性，统一过滤。
        if len(load_hist) < self.config.min_history_hours:
            return None
        if len(temp_hist) < self.config.min_history_hours:
            return None

        # 在 d 之前找最近一条记录，提取行业等静态上下文。
        anchor = user_indexed.iloc[-1] if user_indexed.empty else user_indexed.iloc[0]
        history_anchor = user_indexed.loc[user_indexed.index < history_end]
        if history_anchor.empty:
            return None
        anchor = history_anchor.iloc[-1]

        industry_name = str(anchor["industry_name"])
        day_group = self._day_type_group(target_date)

        prototype_candidates = self._resolve_prototype_candidates(industry_name, day_group)
        calendar_feat = self._build_calendar_features(target_date, day_group)

        return {
            "load_seq": load_hist.values.astype(np.float32),
            "temp_seq": temp_hist.values.astype(np.float32),
            "load_len": int(len(load_hist)),
            "temp_len": int(len(temp_hist)),
            "industry_id": int(anchor["industry_id"]),
            "calendar_feat": calendar_feat.astype(np.float32),
            # (num_candidates, prototype_dim)：同一日类型下所有行业原型候选矩阵
            "prototype_candidates": prototype_candidates,
            "target_seq": target.values.astype(np.float32),
            "target_date": str(target_date),
        }

    def _resolve_prototype_candidates(
        self, industry_name: str, day_type_group: str
    ) -> np.ndarray:
        """
        获取同一 day_type_group 下的所有候选原型矩阵。

        优先返回 _prototype_bank[day_type_group]（所有行业该日类型的原型堆叠矩阵），
        供模型侧基于上下文向量计算相似度后执行 TopK 均值。

        若该日类型无任何原型（数据缺失），则回退到精确匹配单条向量；
        若仍无，则返回全零矩阵（1 条占位）。

        返回形状：(num_candidates, prototype_dim)
        """
        candidates = self._prototype_bank.get(day_type_group)
        if candidates is not None and len(candidates) > 0:
            return candidates

        # 回退：精确单键匹配
        key = self._prototype_key(industry_name, day_type_group)
        proto = self._prototype_map.get(key)
        if proto is not None:
            return np.asarray(proto, dtype=np.float32).reshape(1, -1)

        # 最终回退：全零占位
        return np.zeros((1, self._prototype_dim), dtype=np.float32)

    @staticmethod
    def _prototype_key(industry_name: str, day_type_group: str) -> str:
        """Generate prototype lookup key."""
        return f"{industry_name}||{day_type_group}"

    @staticmethod
    def _day_type_group(date_value: pd.Timestamp.date) -> str:
        """Map day_type code to custom groups: Workday/Saturday/Sunday/Holiday_x."""
        code = generate_day_type(str(date_value))
        return _map_day_type_group(int(code))

    @staticmethod
    def _build_calendar_features(
        target_date: pd.Timestamp.date,
        day_type_group: str,
    ) -> np.ndarray:
        """
        构造数值化日历特征。

        设计原则：
        - 离散特征（weekday/month/day_type）做归一化编码；
        - 周期特征（day_of_year）使用 sin/cos，保留周期连续性。
        """
        ts = pd.Timestamp(target_date)
        day_of_week = ts.dayofweek
        month = ts.month
        day_of_year = ts.dayofyear
        is_weekend = 1.0 if day_of_week >= 5 else 0.0
        # day_type_group 使用细粒度分组索引，按 0~11 归一化到 [0,1]。
        day_group_id = _day_group_to_index(day_type_group)
        sin_doy = np.sin(2 * np.pi * day_of_year / 366.0)
        cos_doy = np.cos(2 * np.pi * day_of_year / 366.0)
        return np.asarray(
            [
                float(day_of_week) / 6.0,
                float(month) / 12.0,
                is_weekend,
                day_group_id / 11.0,
                sin_doy,
                cos_doy,
            ],
            dtype=np.float32,
        )
