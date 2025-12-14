import os
import pandas as pd
from rsi import compute_rsi, detect_rsi_divergences, label_signals_in_df, simulate_trades
from trend_detection import detect_trend
import matplotlib.pyplot as plt


def execute_pipeline(csv_path='XAUUSD_1.csv', timeframe='4h', tp_rr=3, risk_pct=0.005, sl_pct=None,
                     min_rsi_peak=65, max_rsi_trough=35, min_distance=20, risk_per_trade=None,
                     initial_equity=10000, out_dir='exports'):
    """
    Pipeline:
    - load CSV, resample to `timeframe`
    - compute OHLC_4, RSI, detect divergences
    - detect trend (SMA method) on same timeframe
    - filter signals by trend: take bullish only in up trend, bearish only in down trend
    - compute TP/SL using RR ratio (TP = RR * SL)
    - simulate trades (entry next open), save trades to CSV and produce equity curve PNG

    Parameters:
    - risk_pct: legacy parameter used as sl_pct if sl_pct not provided (kept for backward compatibility)
    - sl_pct: price stop-loss percent (e.g., 0.005 for 0.5%)
    - risk_per_trade: fraction of equity to risk per trade (e.g., 0.01 for 1% of equity). If None, fallback to 0.01.
    - initial_equity: starting capital for position sizing
    """
    # Backward compatibility: if risk_per_trade not given, fall back to risk_pct
    if risk_per_trade is None:
        risk_per_trade = risk_pct if risk_pct is not None else 0.01

    # determine sl (price percent)
    sl_price_pct = sl_pct if sl_pct is not None else risk_pct
    if sl_price_pct is None:
        sl_price_pct = 0.005

    tp_price_pct = tp_rr * sl_price_pct

    df = pd.read_csv(csv_path)
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], errors='coerce')
        df = df.dropna(subset=['time']).set_index('time')
    else:
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            pass

    # Resample
    df_tf = df.resample(timeframe).agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
    df_tf['OHLC_4'] = df_tf[['open','high','low','close']].mean(axis=1)

    # RSI
    df_tf = compute_rsi(df_tf, period=21, price_col='OHLC_4', rsi_col='rsi')

    # detect divergences
    signals = detect_rsi_divergences(df_tf, price_col='OHLC_4', rsi_col='rsi', left=3, right=3,
                                     min_rsi_peak=min_rsi_peak, max_rsi_trough=max_rsi_trough, min_distance=min_distance)

    # detect trend
    df_trend = detect_trend(df_tf, price_col='OHLC_4', sma_short=50, sma_long=200, slope_window=20)

    # Filter signals by trend at the signal index (use p_idx[1])
    filtered_signals = []
    for s in signals:
        idx = s['p_idx'][1]
        try:
            trend_label = df_trend['trend'].iat[idx]
        except Exception:
            trend_label = df_trend['trend'].iloc[max(0, idx-1)]
        if s['type'] == 'bullish' and trend_label == 'up':
            filtered_signals.append(s)
        if s['type'] == 'bearish' and trend_label == 'down':
            filtered_signals.append(s)

    # Label df
    df_tf = label_signals_in_df(df_tf, filtered_signals, sig_col='rsi_divergence', price_col='OHLC_4')

    # simulate trades with these SL/TP in percent (simulate_trades takes tp/sl as fraction of entry)
    trades_df, summary = simulate_trades(df_tf, filtered_signals, price_col='OHLC_4', entry_mode='next_open', tp=tp_price_pct, sl=sl_price_pct, max_hold=48)

    # If no trades, ensure exports dir exists and save empty CSV
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, 'trades_rsi.csv')

    if trades_df.empty:
        trades_df.to_csv(out_csv, index=False)
        return trades_df, summary

    # Compute position sizing and equity curve
    trades_sorted = trades_df.sort_values('entry_idx').reset_index(drop=True)

    # Map entry/exit indices to timestamps from df_tf index if possible
    try:
        trades_sorted['entry_time'] = trades_sorted['entry_idx'].apply(lambda i: df_tf.index[int(i)])
        trades_sorted['exit_time'] = trades_sorted['exit_idx'].apply(lambda i: df_tf.index[int(i)])
    except Exception:
        # if mapping fails, leave as-is
        trades_sorted['entry_time'] = None
        trades_sorted['exit_time'] = None

    equity = initial_equity
    equity_curve = []
    equity_list = []
    for i, row in trades_sorted.iterrows():
        entry = row['entry_price']
        exit = row['exit_price']
        typ = row['type']
        # sl level (price) depending on type
        if typ == 'bullish':
            sl_price = entry * (1 - sl_price_pct)
            risk_per_unit = entry - sl_price
            pnl_per_unit = exit - entry
        else:
            sl_price = entry * (1 + sl_price_pct)
            risk_per_unit = sl_price - entry
            pnl_per_unit = entry - exit

        # avoid division by zero
        if risk_per_unit <= 0:
            units = 0
        else:
            risk_amount = equity * risk_per_trade
            units = risk_amount / risk_per_unit

        monetary_pnl = units * pnl_per_unit
        equity += monetary_pnl
        equity_list.append(equity)
        trades_sorted.loc[i, 'units'] = units
        trades_sorted.loc[i, 'monetary_pnl'] = monetary_pnl
        trades_sorted.loc[i, 'equity_after'] = equity

    # save trades with sizing
    trades_sorted.to_csv(out_csv, index=False)

    # save equity curve plot
    plt.figure(figsize=(10,5))
    plt.plot(trades_sorted['exit_idx'], trades_sorted['equity_after'], marker='o')
    plt.xlabel('Exit Index (bar)')
    plt.ylabel('Equity')
    plt.title('Equity Curve')
    plt.grid(True)
    equity_png = os.path.join(out_dir, 'equity_curve.png')
    plt.savefig(equity_png, dpi=150)
    plt.close()

    print('Filtered signals:', len(filtered_signals))
    print('Trade simulation summary:', summary)
    print('Trades saved to', out_csv)
    print('Equity curve saved to', equity_png)

    return trades_sorted, summary


if __name__ == '__main__':
    execute_pipeline()
