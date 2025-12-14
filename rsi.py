import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import plotly.io as pio
from matplotlib.collections import LineCollection
from plotly.subplots import make_subplots


def compute_rsi(df, period=14, price_col='close', rsi_col='rsi'):
    delta = df[price_col].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    avg_gain = avg_gain.combine_first(gain.ewm(alpha=1/period, adjust=False).mean())
    avg_loss = avg_loss.combine_first(loss.ewm(alpha=1/period, adjust=False).mean())
    rs = avg_gain / avg_loss
    df[rsi_col] = 100 - (100 / (1 + rs))
    return df


def _find_swings(series, left=3, right=3):
    highs, lows = [], []
    n = len(series)
    for i in range(left, n - right):
        window = series.iloc[i - left:i + right + 1]
        center = series.iloc[i]
        if center == window.max() and window.eq(center).sum() == 1:
            highs.append(i)
        if center == window.min() and window.eq(center).sum() == 1:
            lows.append(i)
    return highs, lows


def detect_rsi_divergences(df, price_col='close', rsi_col='rsi', left=3, right=3,
                           min_rsi_peak=65, max_rsi_trough=35, min_distance=20):
    """
    Detecte divergences RSI avec filtrage pour réduire le bruit.
    - min_rsi_peak : seuil minimum pour considérer un sommet RSI comme significatif (pour bearish)
    - max_rsi_trough : seuil maximum pour considérer un creux RSI comme significatif (pour bullish)
    - min_distance : distance minimale (en barres) entre signaux conservés du même type

    Retourne une liste de dicts {'type','p_idx':(i1,i2),'r_idx':(i1,i2),'price_vals','rsi_vals'}
    """
    highs, lows = _find_swings(df[price_col], left=left, right=right)
    raw_signals = []

    # bearish: price higher highs, rsi lower highs
    for i in range(len(highs) - 1):
        i1, i2 = highs[i], highs[i + 1]
        p1, p2 = df[price_col].iat[i1], df[price_col].iat[i2]
        r1, r2 = df[rsi_col].iat[i1], df[rsi_col].iat[i2]
        if p2 > p1 and r2 < r1 and max(r1, r2) >= min_rsi_peak:
            raw_signals.append({'type': 'bearish', 'p_idx': (i1, i2), 'r_idx': (i1, i2), 'price_vals': (p1, p2), 'rsi_vals': (r1, r2)})

    # bullish: price lower lows, rsi higher lows
    for i in range(len(lows) - 1):
        i1, i2 = lows[i], lows[i + 1]
        p1, p2 = df[price_col].iat[i1], df[price_col].iat[i2]
        r1, r2 = df[rsi_col].iat[i1], df[rsi_col].iat[i2]
        if p2 < p1 and r2 > r1 and min(r1, r2) <= max_rsi_trough:
            raw_signals.append({'type': 'bullish', 'p_idx': (i1, i2), 'r_idx': (i1, i2), 'price_vals': (p1, p2), 'rsi_vals': (r1, r2)})

    # Trier par index et filtrer les signaux trop proches du même type
    raw_signals.sort(key=lambda s: s['p_idx'][1])
    filtered = []
    last_index_for_type = {'bullish': -9999, 'bearish': -9999}
    for s in raw_signals:
        typ = s['type']
        idx = s['p_idx'][1]
        if idx - last_index_for_type[typ] >= min_distance:
            filtered.append(s)
            last_index_for_type[typ] = idx
    return filtered


def _plot_candles(ax, df, color_up='green', color_down='red'):
    """Trace des chandeliers OHLC simples sur l'axe donné, en utilisant des collections vectorisées pour la performance."""
    times = pd.to_datetime(df['time']) if 'time' in df.columns else pd.to_datetime(df.index)
    times_num = mdates.date2num(times)
    o = df['open'].values
    h = df['high'].values
    l = df['low'].values
    c = df['close'].values

    # width as a fraction of the median bar spacing
    if len(times_num) > 1:
        dx = np.median(np.diff(times_num))
    else:
        dx = 1.0 / 24.0
    candle_width = dx * 0.7

    # wicks as vertical lines (vectorized)
    ax.vlines(times_num, l, h, color='black', linewidth=0.5, zorder=0)

    # bodies using bar (vectorized) - split up by up/down for coloring
    up_mask = c >= o
    down_mask = ~up_mask

    if np.any(up_mask):
        ax.bar(times_num[up_mask], c[up_mask] - o[up_mask], bottom=o[up_mask], width=candle_width,
               align='center', color=color_up, edgecolor='black', linewidth=0.3, zorder=1)
    if np.any(down_mask):
        ax.bar(times_num[down_mask], o[down_mask] - c[down_mask], bottom=c[down_mask], width=candle_width,
               align='center', color=color_down, edgecolor='black', linewidth=0.3, zorder=1)

    # set x-axis to show dates
    ax.xaxis_date()


def plot_rsi_divergences(df, price_col='OHLC_4', rsi_col='rsi', signals=None, outpath='rsi_divergences.png',
                         title='Prix et divergences RSI', annotate=True, max_annotations=6):
    if signals is None:
        signals = []

    # prepare times for plotting
    times = pd.to_datetime(df['time']) if 'time' in df.columns else pd.to_datetime(df.index)
    times_num = mdates.date2num(times)

    fig, (ax_p, ax_r) = plt.subplots(2, 1, sharex=True, figsize=(14, 8), gridspec_kw={'height_ratios': [3, 1]})

    # background and grid like TradingView
    ax_p.set_facecolor('#ffffff')
    ax_p.grid(axis='y', linestyle='--', alpha=0.3)
    ax_r.set_facecolor('#f8f9fb')
    ax_r.grid(axis='y', linestyle='--', alpha=0.3)

    # Candles (if columns exist) otherwise simple line
    if {'open', 'high', 'low', 'close'}.issubset(df.columns):
        _plot_candles(ax_p, df)
        # also plot a thin line with OHLC_4 to help eye
        ax_p.plot(times_num, df[price_col], color='black', lw=0.7, alpha=0.6)
    else:
        ax_p.plot(times_num, df[price_col], color='black', lw=1)

    ax_p.set_title(title)
    ax_p.set_ylabel('Price')

    # RSI plot
    ax_r.plot(times_num, df[rsi_col], color='tab:blue', lw=1.6)
    ax_r.fill_between(times_num, 70, 100, color='#ffcccc', alpha=0.25)
    ax_r.fill_between(times_num, 0, 30, color='#ccffdd', alpha=0.25)
    ax_r.axhline(70, color='gray', lw=0.8, linestyle='--')
    ax_r.axhline(30, color='gray', lw=0.8, linestyle='--')
    ax_r.set_ylabel('RSI')
    ax_r.set_ylim(-5, 105)

    colors_map = {'bullish': '#2ca02c', 'bearish': '#d62728'}

    # Vectoriser le tracé des signaux
    price_segments = []
    rsi_segments = []
    seg_colors = []
    price_pts_x = []
    price_pts_y = []
    rsi_pts_x = []
    rsi_pts_y = []
    pts_colors = []

    last_plotted_idx = {'bullish': -9999, 'bearish': -9999}
    for s in signals:
        typ = s['type']
        p_i1, p_i2 = s['p_idx']
        r_i1, r_i2 = s['r_idx']
        c = colors_map.get(typ, '#9467bd')

        # skip if too close to previous of same type (defensive)
        if p_i2 - last_plotted_idx[typ] < 4:
            continue

        x1, x2 = times_num[p_i1], times_num[p_i2]
        y1_p, y2_p = df[price_col].iat[p_i1], df[price_col].iat[p_i2]
        y1_r, y2_r = df[rsi_col].iat[r_i1], df[rsi_col].iat[r_i2]

        price_segments.append([(x1, y1_p), (x2, y2_p)])
        rsi_segments.append([(x1, y1_r), (x2, y2_r)])
        seg_colors.append(c)

        # points (both ends)
        price_pts_x.extend([x1, x2])
        price_pts_y.extend([y1_p, y2_p])
        rsi_pts_x.extend([x1, x2])
        rsi_pts_y.extend([y1_r, y2_r])
        pts_colors.extend([c, c])

        last_plotted_idx[typ] = p_i2

    # ajouter segments en une seule opération
    if price_segments:
        lc_price = LineCollection(price_segments, colors=seg_colors, linewidths=2.0, alpha=0.9, zorder=4)
        ax_p.add_collection(lc_price)
        ax_p.scatter(price_pts_x, price_pts_y, c=pts_colors, s=40, edgecolors='black', linewidths=0.3, zorder=5)

        lc_rsi = LineCollection(rsi_segments, colors=seg_colors, linewidths=2.0, alpha=0.9, zorder=5)
        ax_r.add_collection(lc_rsi)
        ax_r.scatter(rsi_pts_x, rsi_pts_y, c=pts_colors, s=40, edgecolors='black', linewidths=0.3, zorder=6)

    # annotations : limiter le coût en n'affichant que les derniers max_annotations signaux
    if annotate and price_segments:
        # récupérer indices des signaux à annoter (les derniers)
        # on annotera le deuxième point de chaque segment (indice 1 dans la paire)
        n = len(price_segments)
        to_annot = range(max(0, n - max_annotations), n)
        for idx in to_annot:
            c = seg_colors[idx]
            (x1, y1p), (x2, y2p) = price_segments[idx]
            (_, y1r), (_, y2r) = rsi_segments[idx]
            typ = 'bullish' if c == colors_map['bullish'] else 'bearish'
            badge_text = 'Bull' if typ == 'bullish' else 'Bear'
            # RSI badge (petit)
            ax_r.annotate(badge_text, xy=(x2, y2r), xytext=(0, 6 if typ == 'bullish' else -6),
                          textcoords='offset points', color='white', fontsize=8, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.3', fc=c, ec='none', alpha=0.95),
                          horizontalalignment='center', zorder=7)
            # price badge
            ax_p.annotate(badge_text, xy=(x2, y2p), xytext=(0, 10 if typ == 'bullish' else -12),
                          textcoords='offset points', color='white', fontsize=8, fontweight='bold',
                          bbox=dict(boxstyle='round,pad=0.3', fc=c, ec='none', alpha=0.95),
                          horizontalalignment='center', zorder=8)

    # final formatting: dates on x axis (réutiliser le même locator)
    locator = mdates.AutoDateLocator()
    ax_p.xaxis.set_major_locator(locator)
    ax_p.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Image saved to {outpath}")


def plot_rsi_divergences_interactive(df, price_col='OHLC_4', rsi_col='rsi', signals=None,
                                     outpath='rsi_divergences_interactive.html', title='Prix et divergences RSI',
                                     max_annotations=6):
    """
    Tracé interactif avec Plotly : chandeliers (ou ligne), RSI en dessous, segments et badges limités.
    Sauvegarde en HTML (zoom/pan/hover natifs).
    """
    if signals is None:
        signals = []

    # x axis : utiliser l'index datetime ou la colonne 'time'
    times = pd.to_datetime(df['time']) if 'time' in df.columns else pd.to_datetime(df.index)
    x = times

    # préparer figure avec 2 rangées (candles + rsi)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                        vertical_spacing=0.02, specs=[[{"secondary_y": False}], [{"secondary_y": False}]])

    # Candles ou ligne
    if {'open', 'high', 'low', 'close'}.issubset(df.columns):
        fig.add_trace(go.Candlestick(x=x,
                                     open=df['open'],
                                     high=df['high'],
                                     low=df['low'],
                                     close=df['close'],
                                     name='OHLC'), row=1, col=1)
        # ligne fine OHLC_4 pour repère
        if price_col in df.columns:
            fig.add_trace(go.Scatter(x=x, y=df[price_col], name=price_col, line=dict(color='black', width=1), opacity=0.6), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=x, y=df[price_col], name=price_col, line=dict(color='black', width=1)), row=1, col=1)

    # RSI
    fig.add_trace(go.Scatter(x=x, y=df[rsi_col], name='RSI', line=dict(color='royalblue', width=1.6)), row=2, col=1)
    # zones RSI
    fig.add_shape(type="rect", xref="x", yref="y2", x0=x.min(), x1=x.max(), y0=70, y1=100,
                  fillcolor="#ffcccc", opacity=0.25, layer="below", row=2, col=1)
    fig.add_shape(type="rect", xref="x", yref="y2", x0=x.min(), x1=x.max(), y0=0, y1=30,
                  fillcolor="#ccffdd", opacity=0.25, layer="below", row=2, col=1)
    # seuils
    fig.add_hline(y=70, line=dict(color='gray', dash='dash'), row=2, col=1)
    fig.add_hline(y=30, line=dict(color='gray', dash='dash'), row=2, col=1)

    colors_map = {'bullish': '#2ca02c', 'bearish': '#d62728'}

    # tracer segments/rsi en mode vectorisé (un trace par segment -> rapide en Plotly)
    seg_traces = []
    rsi_traces = []
    annotations = []
    last_plotted_idx = {'bullish': -9999, 'bearish': -9999}
    kept_segments = []  # pour limiter annotations
    for s in signals:
        typ = s['type']
        p_i1, p_i2 = s['p_idx']
        r_i1, r_i2 = s['r_idx']
        c = colors_map.get(typ, '#9467bd')

        # skip si trop proche
        if p_i2 - last_plotted_idx[typ] < 4:
            continue

        t1, t2 = x[p_i1], x[p_i2]
        y1_p, y2_p = df[price_col].iat[p_i1], df[price_col].iat[p_i2]
        y1_r, y2_r = df[rsi_col].iat[r_i1], df[rsi_col].iat[r_i2]

        # segment price
        seg_traces.append(go.Scatter(x=[t1, t2], y=[y1_p, y2_p], mode='lines+markers',
                                     line=dict(color=c, width=2), marker=dict(size=6, color=c),
                                     name=f'{typ} price', hoverinfo='text',
                                     text=[f'price {y1_p:.4f}', f'price {y2_p:.4f}'],
                                     showlegend=False))
        # segment rsi
        rsi_traces.append(go.Scatter(x=[t1, t2], y=[y1_r, y2_r], mode='lines+markers',
                                     line=dict(color=c, width=2), marker=dict(size=6, color=c),
                                     name=f'{typ} rsi', hoverinfo='text',
                                     text=[f'rsi {y1_r:.2f}', f'rsi {y2_r:.2f}'],
                                     showlegend=False))
        kept_segments.append({'t2': t2, 'y2p': y2_p, 'y2r': y2_r, 'color': c, 'type': typ})
        last_plotted_idx[typ] = p_i2

    # ajouter traces en une seule boucle
    for tr in seg_traces:
        fig.add_trace(tr, row=1, col=1)
    for tr in rsi_traces:
        fig.add_trace(tr, row=2, col=1)

    # annotations limitées aux derniers max_annotations segments
    if kept_segments:
        for seg in kept_segments[-max_annotations:]:
            badge_text = 'Bull' if seg['type'] == 'bullish' else 'Bear'
            # annotation RSI
            annotations.append(dict(x=seg['t2'], y=seg['y2r'], xref='x', yref='y2',
                                    text=badge_text, showarrow=False, font=dict(color='white', size=10),
                                    bgcolor=seg['color'], opacity=0.95, align='center', borderpad=4))
            # annotation price (placer un peu au dessus/en dessous)
            yoff = 0.0
            annotations.append(dict(x=seg['t2'], y=seg['y2p'], xref='x', yref='y',
                                    text=badge_text, showarrow=False, font=dict(color='white', size=10),
                                    bgcolor=seg['color'], opacity=0.95, align='center', borderpad=4))

    fig.update_layout(title=title, hovermode='x unified',
                      xaxis=dict(rangeslider=dict(visible=False)),
                      template='plotly_white', height=800)

    # appliquer annotations si existantes
    if annotations:
        fig.update_layout(annotations=annotations)

    # axes RSI limits
    fig.update_yaxes(range=[-5, 105], row=2, col=1)

    # sauvegarder en HTML interactif
    pio.write_html(fig, outpath, include_plotlyjs='cdn', full_html=True)
    print(f"Interactive HTML saved to {outpath}")


def label_signals_in_df(df, signals, sig_col='rsi_divergence', price_col='OHLC_4'):
    """
    Ajoute/écrit une colonne dans le DataFrame pour marquer les signaux détectés.
    - Pour chaque signal on écrit sur l'index correspondant au second point (p_idx[1]) :
      {'type','price','rsi'}
    Retourne le DataFrame modifié (copie légère : modifie en place mais retourne df).
    """
    if sig_col not in df.columns:
        df[sig_col] = None
    for s in signals:
        typ = s['type']
        p_idx = s['p_idx'][1]
        # si l'index est datetime (index), on garde cet index
        try:
            idx_label = df.index[p_idx]
        except Exception:
            # fallback si index non-conforme
            idx_label = p_idx
        df.at[idx_label, sig_col] = {'type': typ, 'price': s['price_vals'][1], 'rsi': s['rsi_vals'][1]}
    return df


def simulate_trades(df, signals, price_col='close', entry_mode='next_open', tp=0.01, sl=0.005, max_hold=48):
    """
    Simulation basique de trades pour évaluer les signaux :
    - entry_mode : 'next_open' (entrée au open de la barre suivante) ou 'entry_price' (utilise price_col value at signal)
    - tp, sl : take-profit / stop-loss en pourcentage (0.01 = 1%)
    - max_hold : nombre maximal de barres pour garder la position

    Retourne DataFrame des trades et quelques métriques simples.
    """
    trades = []
    n = len(df)
    for s in signals:
        typ = s['type']
        p_idx = s['p_idx'][1]
        # déterminer index d'entrée
        entry_idx = p_idx + 1 if entry_mode == 'next_open' else p_idx
        if entry_idx >= n:
            continue
        # récupérer prix d'entrée
        if entry_mode == 'next_open' and 'open' in df.columns:
            entry_price = df['open'].iat[entry_idx]
        else:
            entry_price = df[price_col].iat[entry_idx]

        # calculer niveaux tp/sl
        if typ == 'bullish':
            tp_level = entry_price * (1 + tp)
            sl_level = entry_price * (1 - sl)
        else:
            tp_level = entry_price * (1 - tp)
            sl_level = entry_price * (1 + sl)

        # parcours des barres suivantes jusqu'à max_hold
        exit_price = None
        exit_idx = None
        result = None
        for j in range(entry_idx, min(n, entry_idx + max_hold)):
            high = df['high'].iat[j] if 'high' in df.columns else df[price_col].iat[j]
            low = df['low'].iat[j] if 'low' in df.columns else df[price_col].iat[j]
            close = df[price_col].iat[j]
            # vérifier hit TP/SL par range intra-bar
            if typ == 'bullish':
                if low <= sl_level:
                    exit_price = sl_level
                    exit_idx = j
                    result = 'SL'
                    break
                if high >= tp_level:
                    exit_price = tp_level
                    exit_idx = j
                    result = 'TP'
                    break
            else:
                # bearish
                if high >= sl_level:
                    exit_price = sl_level
                    exit_idx = j
                    result = 'SL'
                    break
                if low <= tp_level:
                    exit_price = tp_level
                    exit_idx = j
                    result = 'TP'
                    break
        # si pas de TP/SL atteint, on ferme au close de la dernière barre
        if exit_price is None:
            exit_idx = min(n-1, entry_idx + max_hold - 1)
            exit_price = df[price_col].iat[exit_idx]
            result = 'TIMEOUT'

        # p&l en pourcentage (direction aware)
        if typ == 'bullish':
            pnl = (exit_price / entry_price) - 1.0
        else:
            pnl = (entry_price / exit_price) - 1.0

        trades.append({
            'signal_idx': p_idx,
            'entry_idx': entry_idx,
            'exit_idx': exit_idx,
            'type': typ,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'result': result,
            'pnl': pnl
        })

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        summary = {'n_trades': 0}
    else:
        summary = {
            'n_trades': len(trades_df),
            'win_rate': (trades_df['pnl'] > 0).mean(),
            'avg_pnl': trades_df['pnl'].mean(),
            'total_pnl': trades_df['pnl'].sum()
        }
    return trades_df, summary


# --- Exemple d'utilisation ---
if __name__ == '__main__':
    # charger le CSV et créer OHLC_4
    df = pd.read_csv('XAUUSD_1.csv')

    # s'assurer que 'time' est converti si besoin et le passer en index pour resample
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], errors='coerce')
        df = df.dropna(subset=['time'])
        df = df.set_index('time')
    else:
        # si pas de colonne time, on suppose que l'index est déjà datetime
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            pass

    # Resample en H1 (1 heure) — garde le CSV source intact, on travaille sur une vue resamplée
    timeframe = '4h'
    df_h1 = df.resample(timeframe).agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last'
    }).dropna(subset=['open', 'close'])  # enlever barres incomplètes

    # reconstruire OHLC_4 sur le timeframe H1
    df_h1['OHLC_4'] = df_h1[['open', 'high', 'low', 'close']].mean(axis=1)

    # calculer RSI et détecter divergences sur H1
    df_h1 = compute_rsi(df_h1, period=21, price_col='OHLC_4', rsi_col='rsi')
    signals = detect_rsi_divergences(df_h1, price_col='OHLC_4', rsi_col='rsi', left=3, right=3,
                                     min_rsi_peak=65, max_rsi_trough=35, min_distance=20)

    # tracer et sauvegarder interactif (utilise df_h1 resamplé)
    plot_rsi_divergences_interactive(df_h1, price_col='OHLC_4', rsi_col='rsi', signals=signals,
                                     outpath='rsi_divergences_h1.html', title='RSI divergences H1', max_annotations=6)

    # --- Exemple d'annotation et simulation de trades ---
    # noter les signaux dans le DataFrame (ajoute une colonne 'rsi_divergence' par exemple)
    df_h1 = label_signals_in_df(df_h1, signals, sig_col='rsi_divergence', price_col='OHLC_4')

    # simuler des trades basiques à partir des signaux détectés
    trades_df, summary = simulate_trades(df_h1, signals, price_col='OHLC_4', entry_mode='next_open',
                                         tp=0.01, sl=0.005, max_hold=48)

    # afficher un résumé des trades simulés
    print("Trade Simulation Summary:")
    print(summary)
