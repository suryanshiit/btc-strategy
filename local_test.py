"""
local_test.py — Run the full pipeline with synthetic BTC-like data.
Use this to validate everything locally before deploying.
"""

import numpy as np
import pandas as pd
from strategy import (
    add_features, compute_thresholds,
    grid_search_for_best_scheme, simulate_strategy,
    calculate_sharpe, calculate_sortino, calculate_win_rate,
    calculate_net_profit, build_equity_curve, calculate_max_drawdown,
    FEATURE_COLS,
)
import json, os
from datetime import datetime, timezone, timedelta

def generate_fake_ohlcv(n=600, start_price=60000, seed=42):
    """Geometric Brownian Motion BTC-like price series."""
    rng = np.random.default_rng(seed)
    dt, mu, sigma = 1/24, 0.0002, 0.015
    log_returns = (mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*rng.standard_normal(n)
    closes = start_price * np.exp(np.cumsum(log_returns))
    noise  = lambda s: 1 + rng.uniform(-s, s, n)
    highs  = closes * noise(0.008)
    lows   = closes * noise(0.008)
    opens  = closes * noise(0.005)
    volume = rng.uniform(800, 3000, n)
    base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    times = [base_time + timedelta(hours=i) for i in range(n)]
    df = pd.DataFrame({
        "open_time": times, "open": opens, "high": highs,
        "low": lows, "close": closes, "volume": volume,
    }).set_index("open_time")
    print(f"[Fake Data] {n} candles | price range ${closes.min():.0f}–${closes.max():.0f}")
    return df

def main():
    import time
    t0 = time.time()

    raw_df = generate_fake_ohlcv(n=600)
    df     = add_features(raw_df.copy())
    print(f"[Features] Shape: {df.shape}")

    pct_change = (df["close"] - df["open"]) / df["open"]
    a, b = compute_thresholds(pct_change)
    print(f"[Thresholds] a={a:.6f}, b={b:.6f}")

    print("[Grid Search] Testing window combinations ...")
    best_backW, best_forW, best_scheme, best_mlp_scheme = grid_search_for_best_scheme(
        df, [3, 5, 8], [3, 5], a, b
    )
    print(f"[Grid Search] Best backW={best_backW}, forW={best_forW}")

    if best_mlp_scheme is None:
        print("No valid scheme found.")
        return

    trading_labels = best_mlp_scheme
    close_prices   = df["close"].iloc[:len(trading_labels)]
    df_trade       = df.iloc[:len(trading_labels)].reset_index(drop=True)

    label_counts = {l: trading_labels.count(l) for l in ["Buy","Sell","Hold"]}
    print(f"[Labels] {label_counts}")

    trade_returns = [
        (close_prices.iloc[i] - close_prices.iloc[i-1]) / close_prices.iloc[i-1]
        for i in range(1, len(trading_labels))
        if trading_labels[i-1] == "Buy"
    ]

    sharpe     = calculate_sharpe(np.array(trade_returns))
    sortino    = calculate_sortino(trading_labels, close_prices)
    win_rate   = calculate_win_rate(trading_labels)
    net_profit = calculate_net_profit(df_trade, trading_labels)
    equity_curve = build_equity_curve(trading_labels, close_prices)
    max_dd     = calculate_max_drawdown(equity_curve)

    print(f"\n{'─'*45}")
    print(f"  Sharpe Ratio   : {sharpe:.4f}")
    if not np.isnan(sortino):
        print(f"  Sortino Ratio  : {sortino:.4f}")
    print(f"  Win Rate       : {win_rate:.2f}%")
    print(f"  Net Profit     : ${net_profit:,.2f}")
    print(f"  Max Drawdown   : {max_dd*100:.2f}%")
    print(f"  Trade Bars     : {len(trade_returns)}")
    print(f"{'─'*45}\n")

    btc_benchmark = [
        round(10000 * (close_prices.iloc[i] / close_prices.iloc[0]), 2)
        for i in range(len(close_prices))
    ]

    print("[Monte Carlo] Running 20 simulations ...")
    sim_results = simulate_strategy(df, best_backW, best_forW, a, b, num_simulations=20)
    mc_profits  = [r["net_profit"] for r in sim_results]
    mc_mean     = float(np.mean(mc_profits)) if mc_profits else 0.0
    mc_std      = float(np.std(mc_profits))  if mc_profits else 0.0
    print(f"[Monte Carlo] mean=${mc_mean:,.2f} | std=${mc_std:,.2f} | runs={len(mc_profits)}")

    timestamps = df["open_time"].tolist() if "open_time" in df.columns else list(range(len(df)))
    recent_signals = [
        {
            "time":   str(timestamps[i]) if i < len(timestamps) else str(i),
            "close":  round(float(close_prices.iloc[i]), 2),
            "signal": trading_labels[i],
        }
        for i in range(max(0, len(trading_labels)-20), len(trading_labels))
    ]

    results = {
        "meta": {
            "symbol": "BTCUSDT (synthetic)", "interval": "1h",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "candles_used": len(df), "elapsed_sec": round(time.time()-t0, 1),
        },
        "params": {
            "best_backW": best_backW, "best_forW": best_forW,
            "threshold_a": round(a, 6), "threshold_b": round(b, 6),
        },
        "metrics": {
            "sharpe_ratio":  round(sharpe, 4),
            "sortino_ratio": round(sortino, 4) if not np.isnan(sortino) else None,
            "win_rate":      round(win_rate, 2),
            "net_profit":    round(net_profit, 2),
            "max_drawdown":  round(max_dd, 4),
        },
        "equity_curve":  equity_curve[::4],
        "btc_benchmark": btc_benchmark[::4],
        "monte_carlo": {
            "mean": mc_mean, "std": mc_std,
            "upper1": mc_mean+mc_std,    "lower1": mc_mean-mc_std,
            "upper2": mc_mean+2*mc_std,  "lower2": mc_mean-2*mc_std,
            "runs": mc_profits,
        },
        "recent_signals": recent_signals,
    }

    os.makedirs("data", exist_ok=True)
    with open("data/results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ data/results.json written ({results['meta']['elapsed_sec']}s)")
    print("   Serve from project root: python -m http.server 8080")
    print("   Then visit: http://localhost:8080/frontend/")

if __name__ == "__main__":
    main()
