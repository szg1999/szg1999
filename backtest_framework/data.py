"""
data.py - 数据模块
------------------
职责：加载/获取行情数据，并返回统一格式的 DataFrame。

统一列：date, open, high, low, close, volume
date 列为 pandas.DatetimeIndex，且已按时间升序排列。
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def _ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    """把 DataFrame 规范成统一的列名与类型。"""
    df = df.copy()
    # 统一列名为小写
    df.columns = [str(c).strip().lower() for c in df.columns]

    # 常见同义词映射
    rename_map = {
        "datetime": "date",
        "timestamp": "date",
        "time": "date",
        "adj close": "close",
        "adjusted close": "close",
    }
    df.rename(columns=rename_map, inplace=True)

    required = ["date", "open", "high", "low", "close", "volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"数据缺少必要列: {col}，实际列: {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 缺失值用前向填充 + 后向填充，避免 NaN 影响回测
    df[["open", "high", "low", "close"]] = (
        df[["open", "high", "low", "close"]].ffill().bfill()
    )
    df["volume"] = df["volume"].fillna(0)
    return df[required]


def load_csv(path: str | os.PathLike) -> pd.DataFrame:
    """从本地 CSV 加载行情数据。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到数据文件: {p}")
    df = pd.read_csv(p)
    return _ensure_schema(df)


def download_yahoo(
    symbol: str,
    start: str,
    end: str,
    *,
    cache_dir: str | os.PathLike = "./data_cache",
) -> pd.DataFrame:
    """
    从 Yahoo Finance 下载行情，优先使用本地缓存。
    如果没装 yfinance，会抛出带提示的错误。
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{symbol.upper()}_{start}_{end}.csv"

    if cache_file.exists():
        return load_csv(cache_file)

    try:
        import yfinance as yf  # type: ignore
    except ImportError as e:
        raise ImportError(
            "缺少依赖 yfinance，请先运行：pip install yfinance"
        ) from e

    df = yf.download(symbol, start=start, end=end, progress=False)
    if df is None or df.empty:
        raise ValueError(f"yfinance 返回空数据，请检查标的代码与时间区间：{symbol} {start}-{end}")

    # yfinance 新返回有时是 MultiIndex，这里压扁成普通列
    df = df.reset_index()
    df = _ensure_schema(df)
    df.to_csv(cache_file, index=False)
    return df


def slice_by_date(df: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    """按日期区间切片。"""
    df = df.copy()
    if start is not None:
        df = df[df["date"] >= pd.to_datetime(start)]
    if end is not None:
        df = df[df["date"] <= pd.to_datetime(end)]
    df.reset_index(drop=True, inplace=True)
    return df
