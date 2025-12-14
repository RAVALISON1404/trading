import argparse
import os

import pandas as pd

try:
    import MetaTrader5 as mt5
except Exception:
    mt5 = None

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Output, Input


def connect_mt5(terminal_path=None, login=None, password=None, server=None):
    if mt5 is None:
        raise RuntimeError('MetaTrader5 package not installed')
    if terminal_path:
        ok = mt5.initialize(path=terminal_path)
    else:
        ok = mt5.initialize()
    if not ok:
        raise RuntimeError(f'mt5.initialize failed: {mt5.last_error()}')
    if login is not None:
        try:
            if server is not None:
                mt5.login(login, password, server)
            else:
                mt5.login(login, password)
        except Exception:
            pass
    return True


def get_bars_df(symbol, timeframe, count=500):
    # timeframe is MT5 constant, e.g., mt5.TIMEFRAME_M5
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.set_index('time')
    return df


def compute_rsi_series(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def build_figure(df, symbol, positions_df=None, orders_df=None):
    # df must contain open, high, low, close index time
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.03)
    if df.empty:
        fig.add_annotation(text='No data for symbol', xref='paper', yref='paper', showarrow=False)
        return fig

    fig.add_trace(go.Candlestick(x=df.index, open=df['open'], high=df['high'], low=df['low'], close=df['close'], name='Price'), row=1, col=1)

    # RSI
    rsi = compute_rsi_series(df['close'], period=21)
    fig.add_trace(go.Scatter(x=df.index, y=rsi, mode='lines', line=dict(color='royalblue'), name='RSI'), row=2, col=1)
    fig.add_hline(y=70, line=dict(color='gray', dash='dash'), row=2, col=1)
    fig.add_hline(y=30, line=dict(color='gray', dash='dash'), row=2, col=1)

    # annotate positions
    if positions_df is not None and not positions_df.empty:
        for _, p in positions_df.iterrows():
            side = p.get('type', None) or ('long' if p.get('volume', 0) > 0 else 'short')
            price = p.get('price_open') if 'price_open' in p else (p.get('price', None) or p.get('entry_price'))
            t = p.get('time') if 'time' in p else None
            if t is None and 'time' in p and not pd.isna(p['time']):
                t = pd.to_datetime(p['time'])
            # if no time, use last bar
            if t is None:
                t = df.index[-1]
            color = 'green' if side in ('long','buy','BUY','buy') else 'red'
            marker = dict(color=color, size=12, symbol='arrow-up' if color=='green' else 'arrow-down')
            fig.add_trace(go.Scatter(x=[t], y=[price], mode='markers+text', marker=marker, text=[side], textposition='top center', name=f'pos_{side}'), row=1, col=1)

    # annotate executed orders from order_log
    if orders_df is not None and not orders_df.empty:
        for _, o in orders_df.iterrows():
            ts = o.get('timestamp')
            try:
                t = pd.to_datetime(ts)
            except Exception:
                t = None
            price = o.get('entry_price')
            result = o.get('retcode')
            order_id = o.get('order_id')
            color = 'blue'
            fig.add_trace(go.Scatter(x=[t or df.index[-1]], y=[price or df['close'].iloc[-1]], mode='markers', marker=dict(color=color,size=8), name=f'order:{order_id}'), row=1, col=1)

    fig.update_layout(xaxis_rangeslider_visible=False, title=f'{symbol} live chart')
    fig.update_yaxes(title_text='Price', row=1, col=1)
    fig.update_yaxes(title_text='RSI', row=2, col=1)
    return fig


def build_positions_df_from_mt5(symbol):
    # returns pandas DataFrame of current positions for symbol
    try:
        pos = mt5.positions_get(symbol=symbol)
    except Exception:
        pos = None
    if not pos:
        return pd.DataFrame()
    rows = []
    for p in pos:
        d = p._asdict() if hasattr(p, '_asdict') else dict(p)
        # try to normalize time fields
        if 'time' in d and d['time'] is not None:
            try:
                d['time'] = pd.to_datetime(d['time'], unit='s')
            except Exception:
                pass
        rows.append(d)
    return pd.DataFrame(rows)


def read_order_log():
    path = os.path.join('exports','order_log.csv')
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=['timestamp'], low_memory=False)
    return df


def run_dashboard(symbols, timeframe, poll, terminal_path=None, login=None, password=None, server=None):
    if mt5 is None:
        raise RuntimeError('MetaTrader5 not installed; dashboard requires MT5')

    connect_mt5(terminal_path=terminal_path, login=login, password=password, server=server)

    app = Dash(__name__)
    app.layout = html.Div([
        html.H3('MT5 Live Dashboard - price and RSI'),
        dcc.Dropdown(id='symbol-dropdown', options=[{'label':s,'value':s} for s in symbols], value=symbols[0] if symbols else None),
        dcc.Graph(id='live-graph'),
        dcc.Interval(id='interval-component', interval=int(poll*1000), n_intervals=0)
    ], style={'width':'95%','margin':'auto'})

    @app.callback(Output('live-graph','figure'), Input('interval-component','n_intervals'), Input('symbol-dropdown','value'))
    def update_graph(n, symbol):
        if symbol is None:
            return go.Figure()
        df = get_bars_df(symbol, timeframe, count=500)
        if df.empty:
            return go.Figure()
        positions_df = build_positions_df_from_mt5(symbol)
        orders_df = read_order_log()
        fig = build_figure(df, symbol, positions_df=positions_df, orders_df=orders_df)
        return fig

    app.run_server(debug=False, port=8050)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbols', type=str, default='BTCUSD', help='Comma-separated symbols to show')
    parser.add_argument('--timeframe', type=int, default=(mt5.TIMEFRAME_M5 if mt5 is not None else 5))
    parser.add_argument('--poll', type=float, default=10.0, help='seconds between refresh')
    parser.add_argument('--terminal-path', type=str, default=None)
    parser.add_argument('--login', type=int, default=None)
    parser.add_argument('--password', type=str, default=None)
    parser.add_argument('--server', type=str, default=None)
    args = parser.parse_args()

    symbols = [s.strip() for s in args.symbols.split(',') if s.strip()]
    run_dashboard(symbols, args.timeframe, args.poll, terminal_path=args.terminal_path, login=args.login, password=args.password, server=args.server)
