"""
main.py - 完整回测示例
----------------------
演示流程：
1. 读取行情（优先 CSV，没有就从 Yahoo 下载）
2. 实例化策略 & 引擎
3. 跑回测 → 打印绩效 → 画净值曲线

使用：
    python main.py --symbol AAPL --start 2015-01-01 --end 2024-01-01 --strategy dual_ma
    python main.py --csv path/to/sh000001.csv --strategy momentum --cash 200000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 确保从本仓库目录内的包能被导入
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backtest_framework import data
from backtest_framework.backtest import BacktestEngine
from backtest_framework.metrics import compute_performance, plot_equity
from backtest_framework.strategy import (
    BuyAndHoldStrategy,
    DualMAStrategy,
    MomentumStrategy,
    Strategy,
)


STRATEGIES = {
    "buy_hold": lambda: BuyAndHoldStrategy(),
    "dual_ma": lambda: DualMAStrategy(fast=5, slow=20),
    "momentum": lambda: MomentumStrategy(lookback=20, threshold=0.0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一个简单的量化回测演示")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--symbol", help="Yahoo Finance 标的代码，例如 AAPL / 600519.SS")
    src.add_argument("--csv", help="本地行情 CSV，需包含 date/open/high/low/close/volume")

    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2024-01-01")
    parser.add_argument("--strategy", choices=list(STRATEGIES), default="dual_ma")
    parser.add_argument("--cash", type=float, default=1_000_000.0)
    parser.add_argument("--commission", type=float, default=0.0003)
    parser.add_argument("--round_lot", type=int, default=1)
    parser.add_argument("--allow_short", action="store_true")
    parser.add_argument("--plot", type=str, default="equity_curve.png")
    return parser.parse_args()


def load_market(args: argparse.Namespace):
    if args.csv:
        df = data.load_csv(args.csv)
        return data.slice_by_date(df, args.start, args.end)
    df = data.download_yahoo(args.symbol, args.start, args.end)
    return df


def main() -> None:
    args = parse_args()
    df = load_market(args)
    if df.empty:
        print("没有可用的行情数据")
        sys.exit(1)

    strategy: Strategy = STRATEGIES[args.strategy]()
    engine = BacktestEngine(
        initial_cash=args.cash,
        commission_rate=args.commission,
        round_lot=args.round_lot,
        allow_short=args.allow_short,
    )

    print(f"标的: {args.symbol or args.csv} | 区间: {args.start} → {args.end} | 策略: {strategy.name}")
    print(f"初始资金: {args.cash:,.2f} | 费率: {args.commission:.4%}")

    result = engine.run(df, strategy)
    perf = compute_performance(result)
    print()
    print(perf.summary())
    print()
    print(f"前 10 笔交易 (共 {len(result.trades)} 笔):")
    for t in result.trades[:10]:
        print(
            f"  {t.date.date()}  {t.side:<4}  数量={t.shares:>10.2f}  "
            f"价格={t.price:>10.2f}  手续费={t.commission:>10.2f}"
        )

    try:
        plot_equity(result, args.plot)
        print(f"\n净值图已保存到 {args.plot}")
    except Exception as e:
        print(f"(画图失败: {e})")


if __name__ == "__main__":
    main()
