"""
行业索引构建工具。

从 user_industry.feather 中读取所有行业，按字母序生成稳定的 industry→idx 映射，
并持久化到 data/industry_index.json，供 DSDGDataConfig.industry_index_path 引用。

Usage:
    python -m src.data.build_industry_index
    python -m src.data.build_industry_index --data-dir /path/to/data --output /path/to/output.json
"""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path(__file__).parents[2] / "data"
DEFAULT_OUTPUT = DEFAULT_DATA_DIR / "industry_index.json"


def build_industry_index(data_dir: Path, output_path: Path) -> dict[str, int]:
    """
    从 user_industry.feather 构建并持久化行业→idx 映射。

    Args:
        data_dir: 数据目录，须包含 user_industry.feather。
        output_path: 输出 JSON 文件路径。

    Returns:
        构建好的 industry→idx 映射字典。
    """
    industry_path = data_dir / "user_industry.feather"
    if not industry_path.exists():
        raise FileNotFoundError(f"找不到行业数据文件: {industry_path}")

    industry_df = pd.read_feather(industry_path)
    industry_names = (
        industry_df["行业一级标签"]
        .fillna("UNKNOWN")
        .astype(str)
        .unique()
        .tolist()
    )
    industry_names = sorted(set(industry_names) | {"UNKNOWN"})
    index = {name: idx for idx, name in enumerate(industry_names)}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)

    logger.info("行业索引已写入 %s，共 %d 个行业：", output_path, len(index))
    for name, idx in index.items():
        logger.info("  %2d  %s", idx, name)

    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="构建并持久化行业→idx 索引文件")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"数据目录（默认: {DEFAULT_DATA_DIR}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"输出 JSON 路径（默认: {DEFAULT_OUTPUT}）",
    )
    args = parser.parse_args()
    build_industry_index(args.data_dir, args.output)


if __name__ == "__main__":
    main()
