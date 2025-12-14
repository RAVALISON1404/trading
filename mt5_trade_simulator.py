import argparse
import os
import sys
import pandas as pd
import numpy as np

try:
    import MetaTrader5 as mt5
except Exception:
    mt5 = None

from rsi import compute_rsi, detect_rsi_divergences, label_signals_in_df, simulate_trades
from trend_detection import detect_trend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle


def load_from_mt5(symbol, timeframe, count=10000):
    if mt5 is None:
        raise RuntimeError('MetaTrader5 package not available')
    if not mt5.initialize():
        raise RuntimeError('Failed to initialize MT5')
    try:
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            raise RuntimeError('No data returned from MT5')
        df = pd.DataFrame(rates)
        if 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df = df.set_index('time')
        return df
    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass


def load_from_csv(path):
    df = pd.read_csv(path)
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], errors='coerce')
        df = df.dropna(subset=['time']).set_index('time')
    else:
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            pass
    return df


def prepare_signals(df, timeframe_pd='5T', use_higher_tf='1H', min_rsi_bars=20, min_rsi_peak=55, max_rsi_trough=45, min_distance=12):
    """Prépare df_tf (resampled) et retourne df_tf et la liste des signaux filtrés par trend_htf."""
    if timeframe_pd is None:
        df_tf = df.copy()
    else:
        df_tf = df.resample(timeframe_pd).agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
    # require minimum number of bars to compute RSI/divergences
    if len(df_tf) < min_rsi_bars:
        print(f'Not enough bars for RSI/divergence detection: have {len(df_tf)}, need {min_rsi_bars}')
        df_tf['OHLC_4'] = df_tf[['open','high','low','close']].mean(axis=1)
        return df_tf, []
    df_tf['OHLC_4'] = df_tf[['open','high','low','close']].mean(axis=1)
    df_tf = compute_rsi(df_tf, period=21, price_col='OHLC_4', rsi_col='rsi')

    signals = detect_rsi_divergences(df_tf, price_col='OHLC_4', rsi_col='rsi', left=3, right=3,
                                     min_rsi_peak=min_rsi_peak, max_rsi_trough=max_rsi_trough, min_distance=min_distance)

    if use_higher_tf is not None:
        df_htf = df.resample(use_higher_tf).agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
        df_htf['OHLC_4'] = df_htf[['open','high','low','close']].mean(axis=1)
        df_htf = detect_trend(df_htf, price_col='OHLC_4', sma_short=50, sma_long=200, slope_window=20)
        trend_for_tf = []
        htf_index = df_htf.index
        for t in df_tf.index:
            pos = htf_index.searchsorted(t)
            if pos == 0:
                trend_for_tf.append('neutral')
            else:
                trend_for_tf.append(df_htf['trend'].iat[pos-1])
        df_tf['trend_htf'] = trend_for_tf
    else:
        df_tf['trend_htf'] = 'neutral'

    filtered = []
    for s in signals:
        idx = s['p_idx'][1]
        try:
            trend_label = df_tf['trend_htf'].iat[idx]
        except Exception:
            trend_label = 'neutral'
        if s['type'] == 'bullish' and trend_label == 'up':
            filtered.append(s)
        if s['type'] == 'bearish' and trend_label == 'down':
            filtered.append(s)

    return df_tf, filtered


def connect_mt5():
    if mt5 is None:
        raise RuntimeError('MetaTrader5 python package not installed')
    if not mt5.initialize():
        raise RuntimeError('Could not initialize MT5 (ensure terminal is running)')
    return True


def compute_lots_from_risk(symbol, account_balance, risk_per_trade, entry_price, sl_price, symbol_info):
    # risk amount in account currency
    risk_amount = account_balance * risk_per_trade
    risk_per_unit = abs(entry_price - sl_price)
    if risk_per_unit <= 0:
        return 0.0
    units = risk_amount / risk_per_unit  # units in base currency (e.g., BTC)
    # convert units to lots using contract size
    contract_size = getattr(symbol_info, 'trade_contract_size', None) or getattr(symbol_info, 'contract_size', 1)
    lots = units / contract_size
    # adjust to lot step
    lot_step = symbol_info.volume_step if hasattr(symbol_info, 'volume_step') else getattr(symbol_info, 'lot_step', 0.01)
    min_lot = symbol_info.volume_min if hasattr(symbol_info, 'volume_min') else getattr(symbol_info, 'min_lot', 0.01)
    max_lot = symbol_info.volume_max if hasattr(symbol_info, 'volume_max') else getattr(symbol_info, 'max_lot', 100)
    # round down to nearest lot_step
    if lot_step > 0:
        lots = np.floor(lots / lot_step) * lot_step
    lots = max(min_lot, min(max_lot, lots))
    return float(lots)


def place_market_order(symbol, order_type, volume, sl_price=None, tp_price=None, deviation=20, magic=0, comment='auto'):
    # order_type: 'buy' or 'sell'
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise RuntimeError(f'Cannot get tick for {symbol}')
    price = tick.ask if order_type == 'buy' else tick.bid
    mt_type = mt5.ORDER_TYPE_BUY if order_type == 'buy' else mt5.ORDER_TYPE_SELL
    request = {
        'action': mt5.TRADE_ACTION_DEAL,
        'symbol': symbol,
        'volume': volume,
        'type': mt_type,
        'price': price,
        'sl': sl_price if sl_price is not None else 0.0,
        'tp': tp_price if tp_price is not None else 0.0,
        'deviation': deviation,
        'magic': magic,
        'comment': comment,
        'type_filling': mt5.ORDER_FILLING_FOK if hasattr(mt5, 'ORDER_FILLING_FOK') else mt5.ORDER_FILLING_IOC
    }
    result = mt5.order_send(request)
    return result


def simulate_on_dataframe(df, timeframe_pd='5T', use_higher_tf='1H', tp_rr=3, sl_pct=0.005, min_rsi_bars=20, min_rsi_peak=55, max_rsi_trough=45, min_distance=12, risk_per_trade=0.01, initial_equity=10000, out_dir='exports'):
    os.makedirs(out_dir, exist_ok=True)

    # Resample to target timeframe if needed (data may already be that timeframe)
    if timeframe_pd is None:
        df_tf = df.copy()
    else:
        df_tf = df.resample(timeframe_pd).agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
    df_tf['OHLC_4'] = df_tf[['open','high','low','close']].mean(axis=1)

    # require minimum bars for RSI
    if len(df_tf) < min_rsi_bars:
        print(f'Not enough bars for RSI in simulate_on_dataframe: have {len(df_tf)}, need {min_rsi_bars}. No trades will be generated.')
        trades_df = pd.DataFrame()
        summary = {'n_trades': 0}
        out_csv = os.path.join(out_dir, 'mt5_trades.csv')
        trades_df.to_csv(out_csv, index=False)
        return trades_df, summary
    # RSI on target timeframe
    df_tf = compute_rsi(df_tf, period=21, price_col='OHLC_4', rsi_col='rsi')

    # detect divergences on target timeframe
    signals = detect_rsi_divergences(df_tf, price_col='OHLC_4', rsi_col='rsi', left=3, right=3,
                                     min_rsi_peak=min_rsi_peak, max_rsi_trough=max_rsi_trough, min_distance=min_distance)

    # detect trend on a higher timeframe (default 1H): resample original df to higher tf
    if use_higher_tf is not None:
        df_htf = df.resample(use_higher_tf).agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
        df_htf['OHLC_4'] = df_htf[['open','high','low','close']].mean(axis=1)
        df_htf = detect_trend(df_htf, price_col='OHLC_4', sma_short=50, sma_long=200, slope_window=20)
        # map trend back to df_tf by nearest higher tf timestamp
        # create a series indexed by df_tf index of trend
        trend_for_tf = []
        htf_index = df_htf.index
        for t in df_tf.index:
            # find last htf timestamp <= t
            pos = htf_index.searchsorted(t)
            if pos == 0:
                trend_for_tf.append('neutral')
            else:
                trend_for_tf.append(df_htf['trend'].iat[pos-1])
        df_tf['trend_htf'] = trend_for_tf
    else:
        df_tf['trend_htf'] = 'neutral'

    # Filter signals by trend
    filtered = []
    for s in signals:
        idx = s['p_idx'][1]
        try:
            trend_label = df_tf['trend_htf'].iat[idx]
        except Exception:
            trend_label = 'neutral'
        if s['type'] == 'bullish' and trend_label == 'up':
            filtered.append(s)
        if s['type'] == 'bearish' and trend_label == 'down':
            filtered.append(s)

    # label df
    df_tf = label_signals_in_df(df_tf, filtered, sig_col='rsi_divergence', price_col='OHLC_4')

    # simulate trades
    trades_df, summary = simulate_trades(df_tf, filtered, price_col='OHLC_4', entry_mode='next_open', tp=tp_rr*sl_pct, sl=sl_pct, max_hold=48)

    # Filter out TIMEOUT trades: keep only SL and TP
    if not trades_df.empty:
        trades_df = trades_df[trades_df['result'].isin(['TP','SL'])].reset_index(drop=True)
        # recompute summary based on filtered trades
        if trades_df.empty:
            summary = {'n_trades': 0}
        else:
            summary = {
                'n_trades': len(trades_df),
                'win_rate': (trades_df['pnl'] > 0).mean(),
                'avg_pnl': trades_df['pnl'].mean(),
                'total_pnl': trades_df['pnl'].sum()
            }

    # if empty, save and return
    out_csv = os.path.join(out_dir, 'mt5_trades.csv')
    if trades_df.empty:
        trades_df.to_csv(out_csv, index=False)
        print('No trades detected (after filtering TIMEOUT). Saved empty CSV to', out_csv)
        return trades_df, summary

    # map entry/exit time
    try:
        trades_df['entry_time'] = trades_df['entry_idx'].apply(lambda i: df_tf.index[int(i)])
        trades_df['exit_time'] = trades_df['exit_idx'].apply(lambda i: df_tf.index[int(i)])
    except Exception:
        trades_df['entry_time'] = None
        trades_df['exit_time'] = None

    # position sizing and equity
    trades = trades_df.sort_values('entry_idx').reset_index(drop=True)
    equity = initial_equity
    rows = []
    for _, tr in trades.iterrows():
        entry = tr['entry_price']
        exitp = tr['exit_price']
        typ = tr['type']
        if typ == 'bullish':
            sl_price = entry*(1-sl_pct)
            risk_per_unit = entry - sl_price
            pnl_per_unit = exitp - entry
        else:
            sl_price = entry*(1+sl_pct)
            risk_per_unit = sl_price - entry
            pnl_per_unit = entry - exitp
        if risk_per_unit <= 0:
            units = 0.0
        else:
            units = (equity * risk_per_trade) / risk_per_unit
        monetary = units * pnl_per_unit
        equity += monetary
        row = tr.to_dict()
        row.update({'units': units, 'monetary_pnl': monetary, 'equity_after': equity})
        rows.append(row)
    trades_out = pd.DataFrame(rows)
    # mark trend_ok: check df_tf trend_htf at entry index
    trend_ok_list = []
    for r in rows:
        try:
            entry_idx = int(r.get('entry_idx'))
            trend_label = df_tf['trend_htf'].iat[entry_idx]
            typ = r.get('type')
            if (typ == 'bullish' and trend_label == 'up') or (typ == 'bearish' and trend_label == 'down'):
                trend_ok_list.append(True)
            else:
                trend_ok_list.append(False)
        except Exception:
            trend_ok_list.append(False)
    trades_out['trend_ok'] = trend_ok_list
    trades_out.to_csv(out_csv, index=False)
    # Export simulated positions summary for easy inspection
    sim_pos_csv = os.path.join(out_dir, 'sim_positions.csv')
    cols = ['entry_time','exit_time','type','entry_price','exit_price','result','pnl','units','monetary_pnl','equity_after']
    try:
        trades_out.to_csv(sim_pos_csv, columns=[c for c in cols if c in trades_out.columns], index=False)
    except Exception:
        # fallback to full export
        trades_out.to_csv(sim_pos_csv, index=False)

    # plot trades
    fig, (ax_p, ax_r) = plt.subplots(2, 1, sharex=True, figsize=(14, 8), gridspec_kw={'height_ratios': [3, 1]})
    times = mdates.date2num(df_tf.index)
    o = df_tf['open'].values
    h = df_tf['high'].values
    l = df_tf['low'].values
    c = df_tf['close'].values
    width = float(np.median(np.diff(times)) * 0.7) if len(times) > 1 else 0.02
    ax_p.vlines(times, l, h, color='black', linewidth=0.4)
    up_mask = c >= o
    ax_p.bar(times[up_mask], c[up_mask] - o[up_mask], bottom=o[up_mask], width=width, color='#2ca02c', edgecolor='black', linewidth=0.2)
    ax_p.bar(times[~up_mask], o[~up_mask] - c[~up_mask], bottom=c[~up_mask], width=width, color='#d62728', edgecolor='black', linewidth=0.2)
    ax_p.plot(times, df_tf['OHLC_4'], color='black', linewidth=0.6, alpha=0.6)
    ax_p.set_ylabel('Price')

    ax_r.plot(times, df_tf['rsi'], color='royalblue')
    ax_r.axhline(70, color='gray', linestyle='--')
    ax_r.axhline(30, color='gray', linestyle='--')

    color_map = {'TP': 'green', 'SL': 'red', 'TIMEOUT': 'orange'}
    for _, tr in trades_out.iterrows():
        # determine numeric times for plotting
        try:
            xe_dt = pd.to_datetime(tr.get('entry_time')) if tr.get('entry_time') is not None else None
            xx_dt = pd.to_datetime(tr.get('exit_time')) if tr.get('exit_time') is not None else None
            xe = mdates.date2num(xe_dt) if xe_dt is not None else None
            xx = mdates.date2num(xx_dt) if xx_dt is not None else None
        except Exception:
            xe = xx = None

        # fallback to indices if timestamps are missing
        if xe is None or xx is None:
            try:
                ie = int(tr['entry_idx'])
                ix = int(tr['exit_idx'])
                xe = times[ie]
                xx = times[ix]
            except Exception:
                # skip if cannot map
                continue
        else:
            ie = (np.abs(times - xe)).argmin()
            ix = (np.abs(times - xx)).argmin()

        ye = df_tf['OHLC_4'].iat[ie]
        yx = df_tf['OHLC_4'].iat[ix]
        clr = color_map.get(tr.get('result', ''), 'purple')

        # determine side marker for entry
        side = (tr.get('type') or '').lower()
        if side == 'bullish' or side == 'long':
            entry_marker = '^'
            entry_color = 'green'
        else:
            entry_marker = 'v'
            entry_color = 'red'

        # plot entry marker (triangle up for long, down for short)
        ax_p.scatter([xe], [ye], s=120, marker=entry_marker, facecolor=entry_color, edgecolor='black', linewidth=0.8, zorder=6)
        ax_p.annotate('Long' if entry_marker == '^' else 'Short', xy=(xe, ye), xytext=(0, 8 if entry_marker == '^' else -12), textcoords='offset points', ha='center', color='white', fontsize=8, fontweight='bold')

        # plot exit marker (colored by result)
        ax_p.scatter([xx], [yx], s=100, marker='X', color=clr, zorder=7, edgecolor='black')
        ax_p.annotate('Exit', xy=(xx, yx), xytext=(0, -10), textcoords='offset points', ha='center', color='white', fontsize=8, fontweight='bold')

        # Draw TradingView-style SL/TP rectangle
        try:
            # determine sl and tp prices for the trade from trades_out row
            sl_price = tr.get('sl_price') if 'sl_price' in tr else None
        except Exception:
            sl_price = None
        try:
            tp_price = tr.get('tp_price') if 'tp_price' in tr else None
        except Exception:
            tp_price = None
        # If sl/tp not present in row, attempt to compute from entry and configured sl/rr
        entry_price_for_calc = None
        try:
            entry_price_for_calc = float(tr.get('entry_price')) if tr.get('entry_price') is not None else None
        except Exception:
            entry_price_for_calc = None
        if (sl_price is None or tp_price is None) and entry_price_for_calc is not None:
            sl_price = sl_price if sl_price is not None else (entry_price_for_calc * (1 - sl_pct) if side == 'bullish' else entry_price_for_calc * (1 + sl_pct))
            tp_price = tp_price if tp_price is not None else (entry_price_for_calc * (1 + sl_pct * tp_rr) if side == 'bullish' else entry_price_for_calc * (1 - sl_pct * tp_rr))

        # ensure numeric
        try:
            sl_price = float(sl_price)
            tp_price = float(tp_price)
        except Exception:
            sl_price = None
            tp_price = None

        if sl_price is not None and tp_price is not None:
            # rectangle coords: x from xe - pad to xx + pad, y from min(sl,tp) to max(sl,tp)
            pad = max(0.5 * width, 0.0001)
            x_left = min(xe, xx) - pad
            x_width = abs(xx - xe) + 2 * pad
            y_bot = min(sl_price, tp_price)
            y_top = max(sl_price, tp_price)
            rect_color = 'green' if side in ('bullish','long') else 'red'
            rect_alpha = 0.12
            rect = Rectangle((x_left, y_bot), x_width, y_top - y_bot, facecolor=rect_color, edgecolor=rect_color, alpha=rect_alpha, zorder=3)
            ax_p.add_patch(rect)

            # Annotate target and stop with small boxes (like TradingView)
            # Target text at top center
            try:
                amount = tr.get('monetary_pnl') if 'monetary_pnl' in tr else None
            except Exception:
                amount = None
            rr = None
            try:
                # compute RR as distance tp-entry / entry-sl
                if side in ('bullish','long'):
                    rr = (tp_price - tr.get('entry_price')) / (tr.get('entry_price') - sl_price) if (tr.get('entry_price') - sl_price) != 0 else None
                else:
                    rr = (tr.get('entry_price') - tp_price) / (sl_price - tr.get('entry_price')) if (sl_price - tr.get('entry_price')) != 0 else None
            except Exception:
                rr = None
            # Top label
            top_label = f"Target: {tp_price:.5f}" if tp_price is not None else 'Target'
            ax_p.text(x_left + x_width/2, y_top, top_label, ha='center', va='bottom', fontsize=8, color='white', bbox=dict(facecolor=rect_color, alpha=0.85, boxstyle='round,pad=0.3'), zorder=10)
            # Bottom label
            bot_label = f"Stop: {sl_price:.5f}" if sl_price is not None else 'Stop'
            ax_p.text(x_left + x_width/2, y_bot, bot_label, ha='center', va='top', fontsize=8, color='white', bbox=dict(facecolor=rect_color, alpha=0.85, boxstyle='round,pad=0.3'), zorder=10)

            # Do not display Open P&L or qty (user requested only positions displayed)
            # If later you want the Open P&L label, re-enable here
            # Open P&L / Qty box near middle of rectangle
#             qty = tr.get('units') if 'units' in tr else None
#             pnl_text = f"Open P&L: {tr.get('monetary_pnl'):.2f}, Qty: {qty:.3f}, RR: {rr:.2f}" if (amount is not None and qty is not None and rr is not None) else None
#             if pnl_text:
#                 ax_p.text(x_left + x_width/2, (y_top + y_bot)/2, pnl_text, ha='center', va='center', fontsize=8, color='white', bbox=dict(facecolor='black', alpha=0.6, boxstyle='round,pad=0.3'), zorder=11)

        # line from entry to exit
        ax_p.plot([xe, xx], [ye, yx], color=clr, linewidth=1.2, alpha=0.9, zorder=5)

        # annotate RSI with small markers for entry/exit using same colors
        re = df_tf['rsi'].iat[ie]
        rx = df_tf['rsi'].iat[ix]
        ax_r.scatter([xe], [re], color=entry_color, s=40, marker=entry_marker, edgecolor='black', zorder=7)
        ax_r.scatter([xx], [rx], color=clr, s=30, edgecolor='black', zorder=7)
        ax_r.plot([xe, xx], [re, rx], color=clr, linewidth=1.2, alpha=0.9)

    ax_p.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_p.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    fig.autofmt_xdate()
    plt.tight_layout()
    out_png = os.path.join(out_dir, 'mt5_trades_chart.png')
    plt.savefig(out_png, dpi=150)
    plt.close()

    # equity curve
    plt.figure(figsize=(10,5))
    plt.plot(trades_out['exit_time'].astype(str) if 'exit_time' in trades_out.columns else trades_out['exit_idx'], trades_out['equity_after'], marker='o')
    plt.xlabel('Exit Time')
    plt.ylabel('Equity')
    plt.title('Equity Curve')
    plt.grid(True)
    out_eq = os.path.join(out_dir, 'mt5_equity_curve.png')
    plt.savefig(out_eq, dpi=150)
    plt.close()

    print('Saved trades to', out_csv)
    print('Saved chart to', out_png)
    print('Saved equity curve to', out_eq)
    # print trend compliance summary
    if not trades_out.empty:
        n = len(trades_out)
        n_trend_ok = trades_out['trend_ok'].sum()
        print(f'Trades respecting trend: {n_trend_ok}/{n} ({100.0 * n_trend_ok / n:.1f}%)')
    return trades_out, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', default='DOTUSD')
    parser.add_argument('--mt5-timeframe', type=int, default=(mt5.TIMEFRAME_H1),
                        help='MT5 timeframe constant (ignored with --csv)')
    parser.add_argument('--timeframe-pd', default='1T', help='pandas resample alias when using CSV (e.g. 1T for 1 minute)')
    parser.add_argument('--start', type=str, default=None, help='Start date/time (ISO) to filter data, e.g. 2025-12-13 or 2025-12-13T00:00')
    parser.add_argument('--end', type=str, default=None, help='End date/time (ISO) to filter data, e.g. 2025-12-13 or 2025-12-13T23:59')
    parser.add_argument('--csv', default=None, help='use local CSV instead of MT5')
    parser.add_argument('--count', type=int, default=10000)
    parser.add_argument('--tp-rr', type=float, default=3.0)
    parser.add_argument('--sl-pct', type=float, default=0.005)
    parser.add_argument('--min-confirm-bars', type=int, default=3, help='Minimum number of bars between divergence pivot and entry to consider signal valid')
    parser.add_argument('--min-rsi-bars', type=int, default=20, help='Minimum number of bars required for RSI to be considered valid')
    parser.add_argument('--min-rsi-peak', type=float, default=55)
    parser.add_argument('--max-rsi-trough', type=float, default=45)
    parser.add_argument('--min-distance', type=int, default=12)
    parser.add_argument('--risk-per-trade', type=float, default=0.005)
    parser.add_argument('--initial-equity', type=float, default=10000)
    parser.add_argument('--out', default='exports')
    # live trading flags
    parser.add_argument('--live', action='store_true', help='Enable live order sending to MT5 (demo)')
    parser.add_argument('--confirm', action='store_true', help='Actually send orders (must be used with --live)')
    parser.add_argument('--lot-size', type=float, default=None, help='Force a lot size instead of calculating from risk')
    parser.add_argument('--deviation', type=int, default=20, help='Allowed price deviation in points')
    parser.add_argument('--magic', type=int, default=0, help='Magic number for orders')

    args = parser.parse_args()

    if args.csv:
        df = load_from_csv(args.csv)
        tf_pd = args.timeframe_pd
    else:
        try:
            df = load_from_mt5(args.symbol, args.mt5_timeframe, count=args.count)
            # map MT5 timeframe constant to pandas resample alias so simulation uses the correct timeframe
            if mt5 is not None:
                if args.mt5_timeframe == mt5.TIMEFRAME_M1:
                    tf_pd = '1T'
                elif args.mt5_timeframe == getattr(mt5, 'TIMEFRAME_M5', None):
                    tf_pd = '5T'
                elif args.mt5_timeframe == getattr(mt5, 'TIMEFRAME_M15', None):
                    tf_pd = '15T'
                elif args.mt5_timeframe == getattr(mt5, 'TIMEFRAME_H1', None):
                    tf_pd = '1H'
                else:
                    tf_pd = args.timeframe_pd
            else:
                tf_pd = args.timeframe_pd
        except Exception as e:
            print('Error loading from MT5:', e)
            print('You can use --csv path to run simulation from a CSV file instead.')
            sys.exit(1)

    # apply optional start/end filtering to the raw dataframe (before resampling)
    if args.start or args.end:
        try:
            start = pd.to_datetime(args.start) if args.start else None
            end = pd.to_datetime(args.end) if args.end else None
            if start is not None and end is not None:
                df = df.loc[(df.index >= start) & (df.index <= end)]
            elif start is not None:
                df = df.loc[df.index >= start]
            elif end is not None:
                df = df.loc[df.index <= end]
            if df.empty:
                print('No data in the requested date range after filtering. Please check --start/--end values.')
                sys.exit(1)
        except Exception as e:
            print('Failed to apply start/end filter:', e)
            sys.exit(1)

    # prepare signals (pass min_rsi_bars)
    df_tf, filtered_signals = prepare_signals(df, timeframe_pd=tf_pd, use_higher_tf='1h', min_rsi_bars=args.min_rsi_bars, min_rsi_peak=args.min_rsi_peak, max_rsi_trough=args.max_rsi_trough, min_distance=args.min_distance)

    # if not live, run existing simulation flow
    if not args.live:
        trades, summary = simulate_on_dataframe(df, timeframe_pd=tf_pd, use_higher_tf='1h', tp_rr=args.tp_rr, sl_pct=args.sl_pct, min_rsi_bars=args.min_rsi_bars,
                                                min_rsi_peak=args.min_rsi_peak, max_rsi_trough=args.max_rsi_trough, min_distance=args.min_distance,
                                                risk_per_trade=args.risk_per_trade, initial_equity=args.initial_equity, out_dir=args.out)
        print('Summary:', summary)
        return

    # Live order path
    if args.live:
        if mt5 is None:
            print('MT5 python package not available; cannot place live orders.')
            sys.exit(1)
        # connect
        try:
            connect_mt5()
        except Exception as e:
            print('MT5 connect error:', e)
            sys.exit(1)

        # select symbol
        if not mt5.symbol_select(args.symbol, True):
            print('Failed to select symbol', args.symbol)

        # get account info
        acc = mt5.account_info()
        if acc is None:
            print('Failed to get account info; aborting')
            mt5.shutdown()
            sys.exit(1)
        balance = acc.balance
        print('Account balance:', balance)

        # get symbol info
        sym_info = mt5.symbol_info(args.symbol)
        if sym_info is None:
            print('Symbol info not found for', args.symbol)
            mt5.shutdown()
            sys.exit(1)

        # Decide which signals to act on: here we act on latest signals (you can refine)
        print(f'Found {len(filtered_signals)} filtered signals. Preparing orders...')
        planned = []
        for s in filtered_signals:
            typ = s['type']
            p_idx_entry = s['p_idx'][1] + 1
            if p_idx_entry >= len(df_tf):
                print('Skipping signal with no next bar available (index)', p_idx_entry)
                continue
            entry_price = df_tf['open'].iat[p_idx_entry]
            if typ == 'bullish':
                sl_price = entry_price * (1 - args.sl_pct)
                tp_price = entry_price * (1 + args.tp_rr * args.sl_pct)
                order_type = 'buy'
            else:
                sl_price = entry_price * (1 + args.sl_pct)
                tp_price = entry_price * (1 - args.tp_rr * args.sl_pct)
                order_type = 'sell'

            if args.lot_size is not None:
                lots = args.lot_size
            else:
                lots = compute_lots_from_risk(args.symbol, balance, args.risk_per_trade, entry_price, sl_price, sym_info)

            planned.append({'type': order_type, 'lots': lots, 'entry_price': entry_price, 'sl': sl_price, 'tp': tp_price, 'p_idx_entry': p_idx_entry})

        # print planned orders
        for p in planned:
            print(p)

        if not args.confirm:
            print('Dry run (no orders sent). Use --confirm with --live to actually place orders.')
            mt5.shutdown()
            return

        # send orders
        for p in planned:
            try:
                res = place_market_order(args.symbol, p['type'], p['lots'], sl_price=p['sl'], tp_price=p['tp'], deviation=args.deviation, magic=args.magic, comment='auto')
                print('Order send result:', res)
            except Exception as e:
                print('Order failed:', e)

        mt5.shutdown()


if __name__ == '__main__':
    main()
