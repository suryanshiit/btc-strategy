"""
BTC MLP Trading Strategy — Nested Walk-Forward Validated
Trains on past data, validates on intermediate data, tests strictly on holdout future bars.
Result JSON structure remains strictly unaltered.
"""

import os, json, time
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from collections import Counter
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.under_sampling import RandomUnderSampler
from binance.client import Client

SYMBOL   = "BTCUSDT"
INTERVAL = "1h"
LOOKBACK = "365 days ago UTC"

# ── Data Fetching ─────────────────────────────────────────────────────────────

def fetch_binance_ohlcv(symbol, interval, lookback):
    API_KEY    = os.environ.get("BINANCE_API_KEY", "")
    API_SECRET = os.environ.get("BINANCE_API_SECRET", "")
    client = Client(API_KEY, API_SECRET)
    print(f"[Binance] Fetching {symbol} {interval} from {lookback} ...")
    raw = client.get_historical_klines(symbol, interval, lookback)
    df = pd.DataFrame(raw, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","quote_asset_volume","num_trades",
        "taker_buy_base","taker_buy_quote","ignore"
    ])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open","high","low","close","volume"]:
        df[col] = df[col].astype(float)
    df.set_index("open_time", inplace=True)
    df = df[["open","high","low","close","volume"]]
    df.dropna(inplace=True)
    print(f"[Binance] {len(df)} candles fetched.")
    return df

# ── Feature Engineering ───────────────────────────────────────────────────────

def add_features(df):
    c = df["close"].copy()
    h = df["high"].copy()
    l = df["low"].copy()
    v = df["volume"].copy()

    # Bollinger Bands
    df["20_MA"]      = c.rolling(20).mean()
    df["20_std"]     = c.rolling(20).std()
    df["upper_band"] = df["20_MA"] + 2 * df["20_std"]
    df["lower_band"] = df["20_MA"] - 2 * df["20_std"]
    df["UBB"]        = (c - df["upper_band"]) / (df["upper_band"] + 1e-9)
    df["LBB"]        = (c - df["lower_band"]) / (df["lower_band"] + 1e-9)
    df["BBW"]        = (df["upper_band"] - df["lower_band"]) / (df["20_MA"] + 1e-9)
    df["BB_pos"]     = (c - df["lower_band"]) / (df["upper_band"] - df["lower_band"] + 1e-9)

    # RSI
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["RSI"]      = 100 - 100 / (1 + rs)
    df["RSI_norm"] = (df["RSI"] - 50) / 50

    # Stochastic RSI
    rsi_min = df["RSI"].rolling(14).min()
    rsi_max = df["RSI"].rolling(14).max()
    df["StochRSI"] = (df["RSI"] - rsi_min) / (rsi_max - rsi_min + 1e-9)

    # ATR
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1)
    df["ATR"]      = tr.rolling(14).mean()
    df["ATR_norm"] = df["ATR"] / (c + 1e-9)

    # Ultimate Oscillator
    bp = c - l
    def uo_period(n):
        return bp.rolling(n).sum() / (tr.rolling(n).sum() + 1e-9)
    df["ULTOSC_norm"] = ((100 * (4*uo_period(7) + 2*uo_period(14) + uo_period(28)) / 7) - 50) / 50

    # Momentum
    for lag in [1, 3, 6, 12, 24]:
        df[f"ret_{lag}h"] = c.pct_change(lag)

    # Z-Score
    df["Z_Score"] = (c - c.rolling(20).mean()) / (c.rolling(20).std() + 1e-9)

    # EMA deviations
    for span in [9, 21, 50, 100, 200]:
        ema = c.ewm(span=span, adjust=False).mean()
        df[f"ema_dev_{span}"] = (c - ema) / (ema + 1e-9)

    # EMA crossovers
    ema9  = c.ewm(span=9,  adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    df["cross_9_21"]  = (ema9  > ema21).astype(int)
    df["cross_21_50"] = (ema21 > ema50).astype(int)

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd_line"]      = (ema12 - ema26) / (c + 1e-9)
    df["signal_line"]    = df["macd_line"].ewm(span=9, adjust=False).mean()
    df["macd_histogram"] = df["macd_line"] - df["signal_line"]

    # Volume
    df["vol_ratio"] = v / (v.rolling(20).mean() + 1e-9)
    df["vol_trend"] = v.ewm(span=5).mean() / (v.ewm(span=20).mean() + 1e-9)

    # Candle anatomy
    candle_range      = (h - l).replace(0, np.nan)
    df["body_ratio"]  = (c - df["open"]).abs() / candle_range
    df["upper_wick"]  = (h - c.clip(lower=df["open"])) / candle_range
    df["lower_wick"]  = (c.clip(upper=df["open"]) - l) / candle_range

    df.dropna(inplace=True)
    df.reset_index(inplace=True)
    return df

FEATURE_COLS = [
    "UBB","LBB","BBW","BB_pos",
    "RSI_norm","StochRSI","ATR_norm","ULTOSC_norm",
    "ret_1h","ret_3h","ret_6h","ret_12h","ret_24h",
    "Z_Score",
    "ema_dev_9","ema_dev_21","ema_dev_50","ema_dev_100","ema_dev_200",
    "cross_9_21","cross_21_50",
    "macd_line","signal_line","macd_histogram",
    "vol_ratio","vol_trend",
    "body_ratio","upper_wick","lower_wick",
]

# ── Labeling ──────────────────────────────────────────────────────────────────

def compute_thresholds(percentage):
    pct = percentage.dropna()
    return np.percentile(pct, 75), np.percentile(pct, 99)

def labeling_algorithm(closePs, backW, forW, a, f=0.001):
    smoothed = pd.Series(closePs.values).ewm(span=backW, min_periods=backW).mean()
    labels = []
    for i in range(len(smoothed) - forW):
        R = ((1 - f) * smoothed.iloc[i + forW] - (1 + f) * smoothed.iloc[i]) / smoothed.iloc[i]
        if abs(R) > a:
            labels.append("Buy" if R > 0 else "Sell")
        else:
            labels.append("Hold")
    return labels

# ── Walk-Forward Engine ───────────────────────────────────────────────────────

def walk_forward_predict(df, backW, forW, a, n_splits=5, min_train_bars=500):
    n = len(df)
    test_size = (n - min_train_bars) // n_splits

    if test_size < 20:
        return None 

    all_predictions = [None] * n   

    for fold in range(n_splits):
        train_end  = min_train_bars + fold * test_size
        test_start = train_end
        test_end   = train_end + test_size if fold < n_splits - 1 else n

        if train_end >= n or test_start >= n:
            break

        train_df = df.iloc[:train_end].copy()
        test_df  = df.iloc[test_start:test_end].copy()

        close_train   = train_df["close"]
        labels_train  = labeling_algorithm(close_train, backW, forW, a)
        end_idx       = len(train_df) - forW
        features_train = train_df[FEATURE_COLS][:end_idx].values
        labels_numeric = np.array([
            1 if l == "Buy" else -1 if l == "Sell" else 0
            for l in labels_train
        ])

        counter = Counter(labels_numeric)
        if len(counter) < 3:  # Ensure all 3 classes exist before resampling
            continue
            
        # FIX: Delegate balancing fully to Imblearn to prevent ValueError on edge case counts
        sampler = RandomUnderSampler(sampling_strategy='not minority', random_state=42)
        
        try:
            f_res, l_res = sampler.fit_resample(features_train, labels_numeric)
        except ValueError:
            continue # Skip fold if classes are too heavily skewed to resample

        scaler   = StandardScaler()
        f_scaled = scaler.fit_transform(f_res)

        mlp = MLPClassifier(
            hidden_layer_sizes=(16, 8),
            activation="relu",
            solver="adam",
            # FIX: Removed learning_rate="adaptive" as it throws an error in sklearn >= 1.3 with adam
            alpha=0.1,                   
            max_iter=300,
            random_state=42,
            early_stopping=False,        
        )
        mlp.fit(f_scaled, l_res)

        test_features = test_df[FEATURE_COLS].values
        test_scaled   = scaler.transform(test_features)
        test_preds    = mlp.predict(test_scaled)

        for i, idx in enumerate(range(test_start, min(test_end, n))):
            p = test_preds[i] if i < len(test_preds) else 0
            all_predictions[idx] = "Buy" if p == 1 else "Sell" if p == -1 else "Hold"

        buy_n  = sum(1 for p in test_preds if p == 1)
        sell_n = sum(1 for p in test_preds if p == -1)
        print(f"  Fold {fold+1}/{n_splits}: train={train_end} bars | test={test_end-test_start} bars | Buy={buy_n} Sell={sell_n}")

    return all_predictions

# ── Nested Grid Search ────────────────────────────────────────────────────────

def grid_search_for_best_scheme(df, available_backW, available_forW, a, b):
    best_val_sharpe = -float("inf")
    best_backW = best_forW = None
    best_predictions = None

    n = len(df)
    min_train_bars = 400
    n_splits = 5
    test_size = (n - min_train_bars) // n_splits
    val_end_idx = min_train_bars + 3 * test_size

    for backW in available_backW:
        for forW in available_forW:
            print(f"[Grid] backW={backW} forW={forW} ...")
            preds = walk_forward_predict(df, backW, forW, a, n_splits=n_splits, min_train_bars=min_train_bars)

            if preds is None:
                continue

            close_prices = df["close"]
            val_returns = []
            for i in range(1, val_end_idx):
                if preds[i-1] == "Buy" and preds[i] is not None and preds[i-1] is not None:
                    ret = (close_prices.iloc[i] - close_prices.iloc[i-1]) / close_prices.iloc[i-1]
                    val_returns.append(ret)

            if len(val_returns) < 10:
                print(f"  -> skipped (only {len(val_returns)} trade bars in Val zone)")
                continue

            val_sharpe = calculate_sharpe(np.array(val_returns))
            buy_count = sum(1 for i in range(val_end_idx) if preds[i] == "Buy")
            print(f"  -> Validation Sharpe={val_sharpe:.3f} | trade bars={len(val_returns)} | Buy signals={buy_count}")

            if val_sharpe > best_val_sharpe:
                best_val_sharpe  = val_sharpe
                best_backW       = backW
                best_forW        = forW
                best_predictions = preds

    if best_predictions is not None:
        for i in range(val_end_idx):
            best_predictions[i] = None

    return best_backW, best_forW, best_predictions

# ── Metrics ───────────────────────────────────────────────────────────────────

def calculate_sharpe(returns, annualise_factor=8736):
    if len(returns) < 2 or np.std(returns) == 0:
        return 0.0
    return float((np.mean(returns) / np.std(returns)) * np.sqrt(annualise_factor))

def calculate_sortino(labels, close_prices, annualise_factor=8736):
    returns = []
    for i in range(1, len(labels)):
        if labels[i-1] == "Buy":
            ret = (close_prices.iloc[i] - close_prices.iloc[i-1]) / close_prices.iloc[i-1]
            returns.append(ret)
    if not returns:
        return float("nan")
    downside = [r for r in returns if r < 0]
    
    # FIX: Prevent OverflowError if downside std is exactly 0 
    # (otherwise it divides by 0, returns infinity, and crashes the JSON rounder)
    if not downside or np.std(downside) == 0:
        return float("nan")
        
    return float((np.mean(returns) / np.std(downside)) * np.sqrt(annualise_factor))

def calculate_win_rate(labels):
    valid = [l for l in labels if l is not None]
    total = len(valid)
    return (valid.count("Buy") / total * 100) if total else 0.0

def calculate_net_profit(close_prices, labels, initial_investment=10000):
    cash   = initial_investment
    held   = 0.0
    in_pos = False
    for i, label in enumerate(labels):
        if label is None:
            continue
        price = close_prices.iloc[i]
        if label == "Buy" and not in_pos:
            held, cash, in_pos = cash / price, 0.0, True
        elif label == "Sell" and in_pos:
            cash, held, in_pos = held * price, 0.0, False
    final = close_prices.iloc[len(labels)-1]
    return cash + held * final - initial_investment

def build_equity_curve(close_prices, labels, initial=10000):
    cash   = initial
    held   = 0.0
    in_pos = False
    curve  = []
    for i, label in enumerate(labels):
        price = close_prices.iloc[i]
        if label == "Buy" and not in_pos:
            held, cash, in_pos = cash / price, 0.0, True
        elif label == "Sell" and in_pos:
            cash, held, in_pos = held * price, 0.0, False
        curve.append(round(cash + held * price, 2))
    return curve

def calculate_max_drawdown(equity_curve):
    arr   = np.array(equity_curve, dtype=float)
    peaks = np.maximum.accumulate(arr)
    dd    = (arr - peaks) / np.where(peaks == 0, 1, peaks)
    return float(np.min(dd))

# ── Monte Carlo ───────────────────────────────────────────────────────────────

def simulate_strategy(df, best_backW, best_forW, a, b, num_simulations=15):
    results = []
    close_prices = df["close"]
    
    n = len(df)
    min_train_bars = 400
    n_splits = 5
    test_size = (n - min_train_bars) // n_splits
    val_end_idx = min_train_bars + 3 * test_size

    for i in range(num_simulations):
        a_s = a * (1 + np.random.uniform(-0.1, 0.1))
        preds = walk_forward_predict(df, best_backW, best_forW, a_s, n_splits=5, min_train_bars=min_train_bars)
        if preds is None:
            continue
            
        for j in range(val_end_idx):
            preds[j] = None
            
        net = calculate_net_profit(close_prices, preds)
        results.append({"net_profit": net})
        print(f"  MC run {i+1}/{num_simulations}: net=${net:,.0f}")
    return results

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()

    raw_df = fetch_binance_ohlcv(SYMBOL, INTERVAL, LOOKBACK)
    df     = add_features(raw_df.copy())
    print(f"[Features] {df.shape[0]} rows x {len(FEATURE_COLS)} features")

    pct_change = (df["close"] - df["open"]) / df["open"]
    a, b = compute_thresholds(pct_change)
    print(f"[Thresholds] a={a:.6f}, b={b:.6f}")

    print("\n[Grid Search] Nested Walk-forward evaluation (Val vs Test Holdout) ...")
    best_backW, best_forW, best_preds = grid_search_for_best_scheme(
        df, [3, 5, 8], [3, 5], a, b
    )

    if best_preds is None:
        print("No valid scheme found.")
        return

    print(f"\n[Best] backW={best_backW}, forW={best_forW}")

    close_prices = df["close"]
    oos_mask     = [p is not None for p in best_preds]
    oos_labels   = [p if p is not None else "Hold" for p in best_preds]

    oos_returns = [
        (close_prices.iloc[i] - close_prices.iloc[i-1]) / close_prices.iloc[i-1]
        for i in range(1, len(best_preds))
        if best_preds[i-1] == "Buy" and best_preds[i] is not None
    ]

    sharpe     = calculate_sharpe(np.array(oos_returns))
    sortino    = calculate_sortino(oos_labels, close_prices)
    win_rate   = calculate_win_rate(best_preds)
    net_profit = calculate_net_profit(close_prices, oos_labels)
    equity     = build_equity_curve(close_prices, oos_labels)
    max_dd     = calculate_max_drawdown(equity)
    btc_bench  = [round(10000 * close_prices.iloc[i] / close_prices.iloc[0], 2)
                  for i in range(len(close_prices))]

    oos_start  = next((i for i, p in enumerate(best_preds) if p is not None), 0)

    print(f"\n{'─'*50}")
    print(f"  Sharpe (Holdout OOS) : {sharpe:.4f}   <- strict, unseen test data")
    if not np.isnan(sortino):
        print(f"  Sortino (Holdout)    : {sortino:.4f}")
    print(f"  Win Rate             : {win_rate:.2f}%")
    print(f"  Net Profit           : ${net_profit:,.2f}")
    print(f"  Max Drawdown         : {max_dd*100:.2f}%")
    print(f"  OOS trade bars       : {len(oos_returns)}")
    print(f"  OOS start bar        : {oos_start} / {len(df)}")
    print(f"{'─'*50}\n")

    print("[Monte Carlo] Running OOS simulations ...")
    sim_results = simulate_strategy(df, best_backW, best_forW, a, b, num_simulations=15)
    mc_profits  = [r["net_profit"] for r in sim_results]
    mc_mean     = float(np.mean(mc_profits)) if mc_profits else 0.0
    mc_std      = float(np.std(mc_profits))  if mc_profits else 0.0

    timestamps = df["open_time"].tolist() if "open_time" in df.columns else list(range(len(df)))
    recent_signals = [
        {
            "time":   str(timestamps[i]) if i < len(timestamps) else str(i),
            "close":  round(float(close_prices.iloc[i]), 2),
            "signal": best_preds[i] or "—",
        }
        for i in range(max(0, len(best_preds)-20), len(best_preds))
    ]

    results = {
        "meta": {
            "symbol":       SYMBOL,
            "interval":     INTERVAL,
            "updated_at":   datetime.now(timezone.utc).isoformat(),
            "candles_used": len(df),
            "oos_bars":     sum(oos_mask),
            "elapsed_sec":  round(time.time() - t0, 1),
            "note":         "Sharpe is strictly OUT-OF-SAMPLE (nested walk-forward validated).",
        },
        "params": {
            "best_backW":  best_backW,
            "best_forW":   best_forW,
            "threshold_a": round(a, 6),
            "threshold_b": round(b, 6),
            "n_folds":     5,
        },
        "metrics": {
            "sharpe_ratio":  round(sharpe, 4),
            "sortino_ratio": round(sortino, 4) if not np.isnan(sortino) else None,
            "win_rate":      round(win_rate, 2),
            "net_profit":    round(net_profit, 2),
            "max_drawdown":  round(max_dd, 4),
            "oos_trade_bars": len(oos_returns),
        },
        "equity_curve":  equity[::4],
        "btc_benchmark": btc_bench[::4],
        "monte_carlo": {
            "mean": mc_mean, "std": mc_std,
            "upper1": mc_mean + mc_std,   "lower1": mc_mean - mc_std,
            "upper2": mc_mean + 2*mc_std, "lower2": mc_mean - 2*mc_std,
            "runs": mc_profits,
        },
        "recent_signals": recent_signals,
    }

    os.makedirs("data", exist_ok=True)
    with open("data/results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"✅ data/results.json written ({results['meta']['elapsed_sec']}s)")
    print(f"   Holdout Sharpe={sharpe:.3f} | Win Rate={win_rate:.1f}% | Net Profit=${net_profit:.2f}")

if __name__ == "__main__":
    main()