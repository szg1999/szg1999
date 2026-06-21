"""
backtest.py - 回测引擎
----------------------
核心流程：
1. 遍历每一天（每根 K 线）；
2. 向策略请求目标仓位；
3. 用「次日开盘价」撮合，把仓位从当前调到目标；
4. 记录每日总资产、持仓、现金、交易。

为什么用次日开盘价：
    策略在当日收盘后才能确认当日 K 线，交易只能在下一个交易日执行。
    这样可以避免未来函数，回测结果更贴近实盘。

输出：BacktestResult，含 equity_curve、trades、daily_bars 等，便于 metrics 模块使用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from .strategy import Strategy, is_keep


@dataclass
class Trade:
    date: pd.Timestamp
    side: str  # "BUY" / "SELL"
    price: float
    shares: float  # 正数买入、负数卖出
    commission: float
    note: str = ""


@dataclass
class BacktestResult:
    equity: pd.DataFrame  # 列：date, cash, shares, close, position_value, total, benchmark_total
    trades: List[Trade] = field(default_factory=list)
    commission_rate: float = 0.0
    initial_cash: float = 1_000_000.0


class BacktestEngine:
    """一个简单的按日回测引擎。

    参数：
        initial_cash:   初始资金
        commission_rate: 每次交易按成交金额收取的费率（0.0003 即万三）
        allow_short:    是否允许做空
        round_lot:      每手股数（A股 100，回测可以设为 1 便于连续化）
    """

    def __init__(
        self,
        initial_cash: float = 1_000_000.0,
        commission_rate: float = 0.0003,
        allow_short: bool = False,
        round_lot: int = 1,
    ) -> None:
        if initial_cash <= 0:
            raise ValueError("initial_cash 必须为正")
        if commission_rate < 0:
            raise ValueError("commission_rate 不能为负")
        self.initial_cash = initial_cash
        self.commission_rate = commission_rate
        self.allow_short = allow_short
        self.round_lot = int(round_lot)

    def run(self, df: pd.DataFrame, strategy: Strategy) -> BacktestResult:
        if df is None or df.empty:
            raise ValueError("行情数据为空")

        n = len(df)
        closes = df["close"].to_numpy(dtype=float)
        opens = df["open"].to_numpy(dtype=float)
        dates = pd.to_datetime(df["date"]).to_list()

        # 先让策略预计算
        strategy.init(df)

        # 账户状态
        cash = float(self.initial_cash)
        shares = 0.0  # 持股数

        equity_rows: List[dict] = []
        trades: List[Trade] = []

        for i in range(n):
            # 1. 先按今日收盘价更新当日总资产（仅供展示）
            position_value = shares * closes[i]
            total = cash + position_value

            equity_rows.append(
                {
                    "date": dates[i],
                    "cash": cash,
                    "shares": shares,
                    "close": closes[i],
                    "position_value": position_value,
                    "total": total,
                }
            )

            # 2. 向策略请求目标仓位
            pos = strategy.on_bar(i, df)
            if is_keep(pos) or pos is None:
                continue  # 保持不变，跳过调仓

            target_ratio = float(pos.target_ratio)
            if not self.allow_short and target_ratio < 0:
                target_ratio = 0.0
            target_ratio = float(np.clip(target_ratio, -1.0, 1.0))

            # 3. 用「次日开盘价」撮合
            if i + 1 >= n:
                continue  # 已是最后一天，没有下一个交易日可执行
            trade_price = float(opens[i + 1])
            if trade_price <= 0:
                continue

            # 目标市值 = 总资产 * 目标比例
            target_value = total * target_ratio
            target_shares = target_value / trade_price

            # 按手取整（对做多向下取整，做空向上取整，使摩擦更小）
            if target_shares > 0:
                target_shares = float(int(target_shares / self.round_lot) * self.round_lot)
            elif target_shares < 0:
                target_shares = -float(int(-target_shares / self.round_lot) * self.round_lot)
            else:
                target_shares = 0.0

            delta = target_shares - shares
            if abs(delta) < 1e-9:
                continue  # 没有调仓需求

            notional = delta * trade_price  # 正数：买入，负数：卖出
            commission = abs(notional) * self.commission_rate

            # 做多时现金要够，不够则扣掉手续费后尽可能买
            if delta > 0 and notional + commission > cash + 1e-9:
                # 按可用现金重算最大可买
                max_notional = cash - commission
                if max_notional <= 0:
                    continue
                affordable_shares = max_notional / trade_price
                affordable_shares = float(int(affordable_shares / self.round_lot) * self.round_lot)
                if affordable_shares <= 0:
                    continue
                delta = affordable_shares
                notional = delta * trade_price
                commission = abs(notional) * self.commission_rate

            cash -= notional + commission
            shares += delta

            trades.append(
                Trade(
                    date=dates[i + 1],
                    side="BUY" if delta > 0 else "SELL",
                    price=trade_price,
                    shares=delta,
                    commission=commission,
                )
            )

        # 构造 equity DataFrame，并加上 benchmark（买入并持有）
        equity = pd.DataFrame(equity_rows)
        if not equity.empty:
            first_close = float(equity["close"].iloc[0])
            benchmark_shares = (self.initial_cash / first_close) if first_close > 0 else 0.0
            equity["benchmark_total"] = benchmark_shares * equity["close"]

        return BacktestResult(
            equity=equity,
            trades=trades,
            commission_rate=self.commission_rate,
            initial_cash=self.initial_cash,
        )
