"""
strategy.py - 策略模块
----------------------
策略 = 「每根 K 线看完之后告诉我要调多少仓位」。

设计要点：
1. Strategy 基类只定义两个方法：init() 和 on_bar()。
2. on_bar() 返回目标仓位比例（0~1 表示做多占总资金的比例，-1~0 表示做空）。
3. 所有指标计算一律使用截至「今日收盘」能拿到的数据，避免未来函数。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


@dataclass
class Position:
    """目标仓位。

    target_ratio: 目标仓位占总资产比例，正数做多，负数做空。
        例如 1.0 = 全仓做多，0.5 = 半仓，0 = 空仓，-0.5 = 半仓做空。
    """

    target_ratio: float


class Strategy:
    """策略基类。所有具体策略继承它并实现 on_bar。"""

    name: str = "Strategy"

    def init(self, df: pd.DataFrame) -> None:
        """回测开始前调用，可用于预计算指标。"""
        pass

    def on_bar(self, i: int, df: pd.DataFrame) -> Position:
        """每根 K 线调用一次。

        i: 当前 K线索引（从 0 开始）。调用方保证索引合法。
        df: 全量行情（只读）。策略自己只用 df.iloc[: i+1] 的部分。
        返回 Position(target_ratio=...)。
        """
        raise NotImplementedError


# ---------------- 工具函数（避免未来函数） ----------------

def sma_until(values: np.ndarray, i: int, window: int) -> float | None:
    """到第 i 根为止（含 i）的 window 日简单均线。"""
    if i + 1 < window:
        return None
    return float(np.mean(values[i - window + 1 : i + 1]))


# ---------------- 具体策略 ----------------

class BuyAndHoldStrategy(Strategy):
    """买入并持有：第一天全仓，之后一直不动。"""

    name = "BuyAndHold"

    def on_bar(self, i: int, df: pd.DataFrame) -> Position:
        return Position(target_ratio=1.0 if i >= 0 else 0.0)


class DualMAStrategy(Strategy):
    """双均线策略：
    - 短线金叉长线 -> 全仓做多
    - 短线死叉长线 -> 空仓
    仅在 ma_slow 已经可以计算之后再发出信号。
    """

    name = "DualMA"

    def __init__(self, fast: int = 5, slow: int = 20) -> None:
        if fast <= 0 or slow <= 0 or fast >= slow:
            raise ValueError("参数必须满足 0 < fast < slow")
        self.fast = fast
        self.slow = slow

    def init(self, df: pd.DataFrame) -> None:
        # 提前把均线算好，on_bar 里直接查，避免每次 O(window)
        close = df["close"].to_numpy(dtype=float)
        s = pd.Series(close)
        self.ma_fast_ = s.rolling(self.fast).mean().to_numpy()
        self.ma_slow_ = s.rolling(self.slow).mean().to_numpy()

    def on_bar(self, i: int, df: pd.DataFrame) -> Position:
        if i < 1 or np.isnan(self.ma_slow_[i]) or np.isnan(self.ma_fast_[i]):
            return Position(target_ratio=0.0)
        if np.isnan(self.ma_slow_[i - 1]) or np.isnan(self.ma_fast_[i - 1]):
            return Position(target_ratio=0.0)
        prev_diff = self.ma_fast_[i - 1] - self.ma_slow_[i - 1]
        cur_diff = self.ma_fast_[i] - self.ma_slow_[i]
        # 金叉：短线从下往上穿长线
        if prev_diff <= 0 < cur_diff:
            return Position(target_ratio=1.0)
        # 死叉：短线从上往下穿长线
        if cur_diff < 0 <= prev_diff:
            return Position(target_ratio=0.0)
        # 其他情况保持原仓位：用 NaN 表示「不调仓」
        return Position(target_ratio=KEEP_POSITION)


class MomentumStrategy(Strategy):
    """动量策略：

    - 过去 lookback 天收益率 >= threshold -> 全仓做多
    - 否则 -> 空仓
    """

    name = "Momentum"

    def __init__(self, lookback: int = 20, threshold: float = 0.0) -> None:
        self.lookback = lookback
        self.threshold = threshold

    def on_bar(self, i: int, df: pd.DataFrame) -> Position:
        if i < self.lookback:
            return Position(target_ratio=0.0)
        closes = df["close"].to_numpy(dtype=float)
        ret = closes[i] / closes[i - self.lookback] - 1.0
        if ret >= self.threshold:
            return Position(target_ratio=1.0)
        return Position(target_ratio=0.0)


# 为 NaN 的「保持不变」提供一个常量，便于引擎判断
KEEP_POSITION = float("nan")


def is_keep(p: Position) -> bool:
    return np.isnan(p.target_ratio)
