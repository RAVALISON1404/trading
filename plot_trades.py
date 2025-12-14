import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches


def load_and_resample(csv_path='XAUUSD_1.csv', timeframe='4h'):
    df = pd.read_csv(csv_path)
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], errors='coerce')
        df = df.dropna(subset=['time']).set_index('time')
    else:
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            pass
    df_tf = df.resample(timeframe).agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
    df_tf['OHLC_4'] = df_tf[['open','high','low','close']].mean(axis=1)
    return df_tf


def plot_trades_on_chart(csv_path='XAUUSD_1.csv', trades_csv='exports/trades_rsi.csv', timeframe='4h', outpath='exports/trades_on_chart.png'):
    # load data
    df = load_and_resample(csv_path, timeframe=timeframe)

    # compute RSI if not present
    if 'rsi' not in df.columns:
        # basic RSI 21
        delta = df['OHLC_4'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        period = 21
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()
        avg_gain = avg_gain.combine_first(gain.ewm(alpha=1/period, adjust=False).mean())
        avg_loss = avg_loss.combine_first(loss.ewm(alpha=1/period, adjust=False).mean())
        rs = avg_gain / avg_loss
        df['rsi'] = 100 - (100 / (1 + rs))

    # load trades
    trades = pd.read_csv(trades_csv)
    if trades.empty:
        print('No trades to plot (empty CSV).')
        return None

    # map indices to datetimes in resampled df
    # prefer timestamps if present
    df = df.reset_index()
    times = pd.to_datetime(df['time'])
    times_num = mdates.date2num(times)

    # helper to get x,y from either timestamp columns or idx
    def get_xy_from_trade_row(tr):
        # try entry_time first
        if 'entry_time' in tr and pd.notna(tr['entry_time']):
            try:
                t_e = pd.to_datetime(tr['entry_time'])
                x_e = mdates.date2num(t_e)
                # find closest index in times_num
                idx_e = (np.abs(times_num - x_e)).argmin()
                y_e = df.loc[idx_e,'OHLC_4']
                return x_e, y_e, idx_e
            except Exception:
                pass
        # fallback to entry_idx
        idx_e = int(tr['entry_idx'])
        x_e = times_num[idx_e]
        y_e = df.loc[idx_e,'OHLC_4']
        return x_e, y_e, idx_e

    fig, (ax_p, ax_r) = plt.subplots(2,1,sharex=True,figsize=(14,8), gridspec_kw={'height_ratios':[3,1]})

    # plot OHLC_4 as line + candles
    # simple candles via bar
    o = df['open'].values
    h = df['high'].values
    l = df['low'].values
    c = df['close'].values
    x = times_num
    width = np.median(np.diff(x)) * 0.7 if len(x)>1 else 0.02
    ax_p.vlines(x, l, h, color='black', linewidth=0.5)
    up = c >= o
    ax_p.bar(x[up], c[up]-o[up], bottom=o[up], width=width, color='#2ca02c', edgecolor='black', linewidth=0.3)
    ax_p.bar(x[~up], o[~up]-c[~up], bottom=c[~up], width=width, color='#d62728', edgecolor='black', linewidth=0.3)
    ax_p.plot(x, df['OHLC_4'], color='black', linewidth=0.7, alpha=0.6)
    ax_p.set_ylabel('Price')
    ax_p.set_title('Trades on Price chart')

    # RSI
    ax_r.plot(x, df['rsi'], color='royalblue')
    ax_r.axhline(70, color='gray', linestyle='--')
    ax_r.axhline(30, color='gray', linestyle='--')
    ax_r.set_ylabel('RSI')
    ax_r.set_ylim(-5,105)

    # plot trades markers
    colors = {'TP':'green','SL':'red','TIMEOUT':'orange'}
    for _, tr in trades.iterrows():
        x_e, y_e, e_idx = get_xy_from_trade_row(tr)
        ax_p.scatter([x_e],[y_e], s=80, facecolor='white', edgecolor='blue', linewidth=1.2, zorder=6)
        ax_p.annotate('E', xy=(x_e,y_e), xytext=(0,8), textcoords='offset points', ha='center', color='blue', fontsize=9, fontweight='bold')

        # exit
        if 'exit_time' in tr and pd.notna(tr['exit_time']):
            t_x = pd.to_datetime(tr['exit_time'])
            x_x = mdates.date2num(t_x)
            idx_x = (np.abs(times_num - x_x)).argmin()
            y_x = df.loc[idx_x,'OHLC_4']
        else:
            idx_x = int(tr['exit_idx'])
            x_x = times_num[idx_x]
            y_x = df.loc[idx_x,'OHLC_4']

        res = tr.get('result','')
        clr = colors.get(res, 'purple')
        ax_p.scatter([x_x],[y_x], s=80, color=clr, zorder=7, edgecolor='black')
        ax_p.annotate('X', xy=(x_x,y_x), xytext=(0,-10), textcoords='offset points', ha='center', color='white', fontsize=9, fontweight='bold')

        # connect entry->exit on price
        ax_p.plot([x_e,x_x],[y_e,y_x], color=clr, linewidth=1.8, alpha=0.9, zorder=5)

        # on RSI plot connect corresponding RSI points
        # find indices for RSI mapping
        r_e = df.loc[e_idx,'rsi']
        # for exit, find nearest index idx_x
        r_x = df.loc[idx_x,'rsi']
        ax_r.scatter([x_e,x_x],[r_e,r_x], color=clr, s=50, zorder=7, edgecolor='black')
        ax_r.plot([x_e,x_x],[r_e,r_x], color=clr, linewidth=1.8, alpha=0.9)

    # formatting
    ax_p.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_p.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    fig.autofmt_xdate()
    plt.tight_layout()

    os.makedirs(os.path.dirname(outpath) or '.', exist_ok=True)
    plt.savefig(outpath, dpi=150)
    plt.close(fig)
    print('Saved trade chart to', outpath)
    return outpath


if __name__ == '__main__':
    out = plot_trades_on_chart(csv_path='XAUUSD_1.csv', trades_csv='exports/trades_rsi.csv', timeframe='4h', outpath='exports/trades_on_chart.png')
    print('Done', out)
