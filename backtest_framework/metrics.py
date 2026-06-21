"""
metrics.py - 绩效指标
----------------------
基于净值曲线计算常用指标：
    - 累计收益率、年化收益率（CAGR）
    - 年化波动率
    - 夏普比率（Sharpe）
    - 卡玛比率（Calmar）
    - 最大回撤（Max Drawdown）
    - 胜率（按交易）
    - 平均盈亏比
    - 超额收益（相对 benchmark）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

from .backtest import BacktestResult, Trade


@dataclass
class Performance:
    total_return: float
    annual_return: float
    annual_vol: float
    sharpe: float
    max_drawdown: float
    max_drawdown_start: pd.Timestamp | None
    max_drawdown_peak: pd.Timestamp | None
    max_drawdown_end: pd.Timestamp | None
    calmar: float
    n_days: int
    n_trades: int
    win_rate: float
    profit_loss_ratio: float
    benchmark_total_return: float
    excess_return: float
    raw: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            "========== 回测绩效 ==========",
            f"交易天数       : {self.n_days}",
            f"交易次数       : {self.n_trades}",
            f"累计收益率     : {self.total_return:+.2%}",
            f"年化收益率     : {self.annual_return:+.2%}",
            f"年化波动率     : {self.annual_vol:.2%}",
            f"夏普比率       : {self.sharpe:.2f}",
            f"最大回撤       : {self.max_drawdown:.2%}",
            f"卡玛比率       : {self.calmar:.2f}",
            f"胜率           : {self.win_rate:.2%}",
            f"平均盈亏比     : {self.profit_loss_ratio:.2f}",
            f"基准累计收益   : {self.benchmark_total_return:+.2%}",
            f"超额收益       : {self.excess_return:+.2%}",
        ]
        return "\n".join(lines)


def _returns(series: pd.Series) -> pd.Series:
    return series.pct_change().fillna(0.0)


def _cagr(series: pd.Series) -> float:
    if len(series) < 2:
        return 0.0
    first = float(series.iloc[0])
    last = float(series.iloc[-1])
    if first <= 0 or last <= 0:
        return 0.0
    days = (series.index[-1] - series.index[0]).days
    if days <= 0:
        return 0.0
    return (last / first) ** (365.0 / days) - 1.0


def _max_drawdown(series: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None, pd.Timestamp | None]:
    """返回 (最大回撤比例, 起点, 峰值, 终点)。"""
    if series is None or series.empty:
        return 0.0, None, None, None
    # 滚动最高净值
    cummax = series.cummax()
    drawdown = series / cummax - 1.0
    idx_min = int(np.argmin(drawdown.to_numpy()))
    mdd = float(drawdown.iloc[idx_min])
    if mdd >= 0:
        return 0.0, None, None, None
    peak = series.index[int(np.argmax(cummax.iloc[: idx_min + 1].to_numpy()))]
    # 起点：该峰值之前第一个与 peak 相同净值的点（这里就取 peak 本身作为起点）
    start = peak
    end = series.index[idx_min]
    return mdd, start, peak, end


def compute_performance(result: BacktestResult) -> Performance:
    eq = result.equity.set_index("date").sort_index()
    total = eq["total"]
    bench = eq["benchmark_total"]

    ret = _returns(total)
    n_days = int((eq.index[-1] - eq.index[0]).days) if len(eq) > 1 else 0

    annual_ret = _cagr(total)
    annual_vol = float(ret.std() * np.sqrt(252)) if len(ret) > 1 else 0.0
    sharpe = annual_ret / annual_vol if annual_vol > 1e-12 else 0.0

    mdd, dd_start, dd_peak, dd_end = _max_drawdown(total)
    calmar = annual_ret / (-mdd) if mdd < -1e-12 else 0.0

    # 胜率 & 盈亏比（按交易逐笔）
    win_rate, pl_ratio = _trade_stats(result.trades)

    total_return = (float(total.iloc[-1]) / float(total.iloc[0])) - 1.0 if len(total) > 1 else 0.0
    benchmark_total_return = (float(bench.iloc[-1]) / float(bench.iloc[0])) - 1.0 if len(bench) > 1 else 0.0

    return Performance(
        total_return=total_return,
        annual_return=annual_ret,
        annual_vol=annual_vol,
        sharpe=sharpe,
        max_drawdown=mdd,
        max_drawdown_start=dd_start,
        max_drawdown_peak=dd_peak,
        max_drawdown_end=dd_end,
        calmar=calmar,
        n_days=len(eq),
        n_trades=len(result.trades),
        win_rate=win_rate,
        profit_loss_ratio=pl_ratio,
        benchmark_total_return=benchmark_total_return,
        excess_return=total_return - benchmark_total_return,
    )


def _trade_stats(trades: list[Trade]) -> tuple[float, float]:
    """逐笔交易的胜率与盈亏比（用简单的「相邻买卖配对」近似）。"""
    if not trades:
        return 0.0, 0.0

    # 用「累计股数变化 = 每次交易 shares」的方式做 P&L 近似：
    # 更严谨的方式是按策略的开平仓配对；这里给一个简单的版本：
    # 当累计持股从 0 开始，经过若干笔后回到 0，视为一次完整的回合。
    wins = 0
    losses = 0
    profit_sum = 0.0
    loss_sum = 0.0

    cost_basis = 0.0  # 当前持仓平均成本
    pos = 0.0
    for t in trades:
        new_pos = pos + t.shares
        if pos * new_pos >= 0 and abs(new_pos) > abs(pos):
            # 加仓（继续建仓）或从 0 新建仓位
            total_cost = cost_basis * abs(pos) + t.price * abs(t.shares)
            pos = new_pos
            cost_basis = total_cost / abs(pos) if abs(pos) > 1e-9 else 0.0
            continue
        # 减仓 / 平仓 / 反向开仓：对被减掉的部分计算盈亏
        closed = abs(t.shares)
        if pos > 0:
            # 平仓部分 = (卖出价 - 成本) * 量
            pnl = (t.price - cost_basis) * closed
        elif pos < 0:
            pnl = (cost_basis - t.price) * closed
        else:
            pnl = 0.0

        if pnl > 0:
            wins += 1
            profit_sum += pnl
        elif pnl < 0:
            losses += 1
            loss_sum += -pnl

        pos = new_pos
        cost_basis = t.price if abs(pos) > 1e-9 else 0.0

    total = wins + losses
    win_rate = wins / total if total > 0 else 0.0
    pl_ratio = (profit_sum / wins) / (loss_sum / losses) if (wins > 0 and losses > 0) else 0.0
    return win_rate, pl_ratio


def plot_equity(result: BacktestResult, out_path: str = "equity_curve.png") -> None:
    """画净值曲线 + 回撤曲线。需要 matplotlib。"""
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as e:
        raise ImportError("缺少 matplotlib，请先运行 pip install matplotlib") from e

    eq = result.equity.set_index("date").sort_index()

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    ax.plot(eq.index, eq["total"] / float(eq["total"].iloc[0]), label="Strategy")
    ax.plot(eq.index, eq["benchmark_total"] / float(eq["benchmark_total"].iloc[0]), label="Benchmark", ls="--")
    ax.set_title("Equity Curve (Normalized)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    cummax = eq["total"].cummax()
    dd = eq["total"] / cummax - 1.0
    ax2.fill_between(eq.index, dd, 0, color="red", alpha=0.25)
    ax2.set_title("Drawdown")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
