import sys
import time
import argparse
import pandas as pd
from datetime import datetime
import numpy as np
import os

try:
    import MetaTrader5 as mt5
except Exception:
    mt5 = None

from rsi import compute_rsi, detect_rsi_divergences
from trend_detection import detect_trend


def ensure_mt5():
    if mt5 is None:
        raise RuntimeError('MetaTrader5 package not installed. Install it to run live trading.')
    if not mt5.initialize():
        raise RuntimeError('Failed to initialize MT5. Start the terminal and try again.')
    return True


def get_latest_bars(symbol, timeframe, count=500):
    # Assumes MT5 is initialized
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None:
        return None
    df = pd.DataFrame(rates)
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df = df.set_index('time')
    return df


def compute_ohlc4(df):
    df['OHLC_4'] = df[['open', 'high', 'low', 'close']].mean(axis=1)
    return df


def plan_order_from_signal(df_tf, signal, sl_pct, tp_rr, risk_per_trade, account_balance, symbol_info, force_lots=None):
    # plan an order for the given signal using df_tf (resampled series)
    p_idx_entry = signal['p_idx'][1] + 1
    if p_idx_entry >= len(df_tf):
        return None
    entry_price = df_tf['open'].iat[p_idx_entry]
    typ = signal['type']
    if typ == 'bullish':
        sl_price = entry_price * (1 - sl_pct)
        tp_price = entry_price * (1 + tp_rr * sl_pct)
        order_type = 'buy'
    else:
        sl_price = entry_price * (1 + sl_pct)
        tp_price = entry_price * (1 - tp_rr * sl_pct)
        order_type = 'sell'

    # compute lots from risk or use forced
    if force_lots is not None:
        lots = float(force_lots)
    else:
        # compute units -> lots similar to compute_lots_from_risk in other script
        risk_amount = account_balance * risk_per_trade
        risk_per_unit = abs(entry_price - sl_price)
        if risk_per_unit <= 0:
            return None
        units = risk_amount / risk_per_unit
        contract_size = getattr(symbol_info, 'trade_contract_size', None) or getattr(symbol_info, 'contract_size', 1)
        lots = units / contract_size
        # respect volume step/min/max
        lot_step = symbol_info.volume_step if hasattr(symbol_info, 'volume_step') else getattr(symbol_info, 'lot_step', 0.01)
        min_lot = symbol_info.volume_min if hasattr(symbol_info, 'volume_min') else getattr(symbol_info, 'min_lot', 0.01)
        max_lot = symbol_info.volume_max if hasattr(symbol_info, 'volume_max') else getattr(symbol_info, 'max_lot', 100)
        if lot_step > 0:
            lots = np.floor(lots / lot_step) * lot_step
        lots = max(min_lot, min(max_lot, lots))
    return {
        'order_type': order_type,
        'entry_price': entry_price,
        'sl_price': sl_price,
        'tp_price': tp_price,
        'lots': float(lots),
        'p_idx_entry': p_idx_entry
    }


def send_market_order(symbol, order_type, lots, sl_price=None, tp_price=None, deviation=20, magic=0, comment='auto'):
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        raise RuntimeError('Cannot get tick for symbol')
    price = tick.ask if order_type == 'buy' else tick.bid
    mt_type = mt5.ORDER_TYPE_BUY if order_type == 'buy' else mt5.ORDER_TYPE_SELL
    request = {
        'action': mt5.TRADE_ACTION_DEAL,
        'symbol': symbol,
        'volume': lots,
        'type': mt_type,
        'price': price,
        'sl': sl_price if sl_price is not None else 0.0,
        'tp': tp_price if tp_price is not None else 0.0,
        'deviation': deviation,
        'magic': magic,
        'comment': comment,
        'type_filling': mt5.ORDER_FILLING_IOC if hasattr(mt5, 'ORDER_FILLING_IOC') else mt5.ORDER_FILLING_FOK
    }
    result = mt5.order_send(request)
    return result


def log_order_response(symbol, plan, result):
    """Enregistre la réponse d'un order_send dans exports/order_log.csv pour audit.
    plan: dict contenant entry_price, sl_price, tp_price, lots, order_type
    result: objet retourné par mt5.order_send
    """
    out_dir = 'exports'
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, 'order_log.csv')
    # extraire champs en toute sécurité
    try:
        retcode = getattr(result, 'retcode', None)
    except Exception:
        retcode = None
    try:
        comment = getattr(result, 'comment', None)
    except Exception:
        comment = None
    # order/deal may be in attributes or keys
    order_id = None
    deal_id = None
    try:
        order_id = getattr(result, 'order', None)
    except Exception:
        try:
            order_id = result.get('order')
        except Exception:
            order_id = None
    try:
        deal_id = getattr(result, 'deal', None)
    except Exception:
        try:
            deal_id = result.get('deal')
        except Exception:
            deal_id = None
    row = {
        'timestamp': datetime.utcnow().isoformat(),
        'symbol': symbol,
        'order_type': plan.get('order_type') if plan else None,
        'lots': plan.get('lots') if plan else None,
        'entry_price': plan.get('entry_price') if plan else None,
        'sl_price': plan.get('sl_price') if plan else None,
        'tp_price': plan.get('tp_price') if plan else None,
        'retcode': retcode,
        'order_id': order_id,
        'deal_id': deal_id,
        'comment': comment,
        'raw': str(result)
    }
    df_row = pd.DataFrame([row])
    if not os.path.exists(out_csv):
        df_row.to_csv(out_csv, index=False)
    else:
        df_row.to_csv(out_csv, index=False, header=False, mode='a')


def confirm_and_log(symbol, plan, result, wait_seconds=2):
    """Après order_send, vérifie la présence d'une position pour le symbole et enregistre confirmation."""
    out_dir = 'exports'
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, 'order_confirm_log.csv')

    # basic extraction
    order_id = getattr(result, 'order', None) if result is not None else None
    deal_id = getattr(result, 'deal', None) if result is not None else None
    retcode = getattr(result, 'retcode', None) if result is not None else None

    # small wait for the broker to register the position
    time.sleep(wait_seconds)

    confirmed = False
    pos_info = None
    try:
        positions = mt5.positions_get(symbol=symbol)
    except Exception:
        positions = None
    if positions:
        # check if any position volume roughly matches planned lots
        for p in positions:
            try:
                p_dict = p._asdict() if hasattr(p, '_asdict') else dict(p)
            except Exception:
                p_dict = dict(p)
            vol = p_dict.get('volume') or p_dict.get('volume', 0)
            # compare volumes with some tolerance
            if plan and 'lots' in plan and vol is not None:
                if abs(vol - plan['lots']) <= max(0.0001, 0.1 * plan['lots']):
                    confirmed = True
                    pos_info = p_dict
                    break
            else:
                # if no plan, any position counts
                confirmed = True
                pos_info = p_dict
                break

    row = {
        'timestamp': datetime.utcnow().isoformat(),
        'symbol': symbol,
        'order_id': order_id,
        'deal_id': deal_id,
        'retcode': retcode,
        'planned_lots': plan.get('lots') if plan else None,
        'confirmed': bool(confirmed),
        'pos_info': str(pos_info)
    }
    df_row = pd.DataFrame([row])
    if not os.path.exists(out_csv):
        df_row.to_csv(out_csv, index=False)
    else:
        df_row.to_csv(out_csv, index=False, header=False, mode='a')

    return confirmed


def connect_mt5(terminal_path=None, login=None, password=None, server=None):
    """Initialise MT5 with optional terminal_path and optionally log in to account.
    Returns account_info on success.
    Raises RuntimeError on failure.
    """
    if mt5 is None:
        raise RuntimeError('MetaTrader5 package not installed. Install it to run live trading.')

    # initialise with explicit terminal if provided
    if terminal_path:
        ok = mt5.initialize(path=terminal_path)
    else:
        ok = mt5.initialize()
    if not ok:
        last_error = mt5.last_error()
        raise RuntimeError(f'mt5.initialize() failed: {last_error}')

    # if login provided, try to login
    if login is not None:
        try:
            if server is not None:
                logged = mt5.login(login, password, server)
            else:
                # some builds allow mt5.login(login, password)
                logged = mt5.login(login, password)
        except Exception as e:
            logged = False
        if not logged:
            # continue but warn; account_info may be None
            print('Warning: mt5.login() failed or returned False. Check credentials/server.')

    # fetch account info and terminal info for diagnostics
    term = mt5.terminal_info()
    acc = mt5.account_info()
    print('MT5 terminal:', getattr(term, 'path', None), 'build:', getattr(term, 'build', None))
    if acc is None:
        print('No account info available. Are you logged in on the terminal?')
        # keep the connection open but caller should check acc and abort if necessary
        return None
    print('Connected account:', acc.login, 'server:', acc.server, 'balance:', acc.balance, 'trade_allowed:', acc.trade_allowed)
    return acc


def get_available_crypto_usd_symbols(prefixes=None):
    """Return a list of symbols from MT5 market that look like crypto/USD pairs.
    It queries mt5.symbols_get() and filters names containing 'USD' and one of common crypto tickers or 'BTC','ETH', etc.
    """
    if mt5 is None:
        return []
    all_syms = mt5.symbols_get()
    names = [s.name for s in all_syms]
    # common crypto substrings to look for
    tokens = prefixes or ['BTC','ETH','LTC','XRP','DOGE','ADA','SOL','BCH','LINK','DOT','UNI','XLM', 'AVAX', 'TRX', 'ATOM', 'MATIC', 'BNB']
    result = []
    for n in names:
        if 'USD' not in n.upper():
            continue
        for t in tokens:
            if t.upper() in n.upper():
                result.append(n)
                break
    # deduplicate & sort
    return sorted(list(dict.fromkeys(result)))


def live_loop(symbol, timeframe, sl_pct, tp_rr, risk_per_trade, force_lots, poll_seconds, confirm, terminal_path=None, login=None, password=None, server=None, max_bars=500):
    # initialize and optionally login
    acc = connect_mt5(terminal_path=terminal_path, login=login, password=password, server=server)
    if acc is None:
        print('Aborting: no account info available. Ensure MT5 terminal is logged in.')
        try:
            mt5.shutdown()
        except Exception:
            pass
        return
    # safety: require non-zero balance for live trading to avoid mistaken connection
    if getattr(acc, 'balance', 0.0) == 0.0:
        print('Account balance is 0.0 — aborting to avoid unintended live trades. Please log into a funded demo account.')
        try:
            mt5.shutdown()
        except Exception:
            pass
        return
    if not mt5.symbol_select(symbol, True):
        print('Failed to select symbol in MT5. Ensure symbol exists in Market Watch.')
        return
    sym_info = mt5.symbol_info(symbol)
    if sym_info is None:
        print('Symbol info not found for', symbol)
        return
    account_info = mt5.account_info()
    if account_info is None:
        print('Unable to get account info')
        return
    print('Connected. Account balance:', account_info.balance)

    try:
        while True:
            # get latest M5 bars
            df = get_latest_bars(symbol, timeframe, max_bars)
            if df is None or df.empty:
                print('No bars, retrying...')
                time.sleep(poll_seconds)
                continue
            df = compute_ohlc4(df)
            # compute RSI
            df = compute_rsi(df, period=21, price_col='OHLC_4', rsi_col='rsi')
            # detect signals
            signals = detect_rsi_divergences(df, price_col='OHLC_4', rsi_col='rsi', left=3, right=3, min_rsi_peak=55, max_rsi_trough=45, min_distance=12)
            # compute trend on H1
            df_htf = df.resample('1h').agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
            df_htf['OHLC_4'] = df_htf[['open','high','low','close']].mean(axis=1)
            df_htf = detect_trend(df_htf, price_col='OHLC_4', sma_short=50, sma_long=200, slope_window=20)
            # map trend to df
            htf_index = df_htf.index
            trend_for_tf = []
            for t in df.index:
                pos = htf_index.searchsorted(t)
                if pos == 0:
                    trend_for_tf.append('neutral')
                else:
                    trend_for_tf.append(df_htf['trend'].iat[pos-1])
            df['trend_htf'] = trend_for_tf

            # filter signals by trend
            filtered = []
            for s in signals:
                idx = s['p_idx'][1]
                if idx < 0 or idx >= len(df):
                    continue
                if s['type'] == 'bullish' and df['trend_htf'].iat[idx] == 'up':
                    filtered.append(s)
                if s['type'] == 'bearish' and df['trend_htf'].iat[idx] == 'down':
                    filtered.append(s)

            if not filtered:
                # print('.', end='', flush=True)
                time.sleep(poll_seconds)
                continue

            # act on the latest filtered signal(s)
            for sig in filtered:
                plan = plan_order_from_signal(df, sig, sl_pct, tp_rr, risk_per_trade, account_info.balance, sym_info, force_lots)
                if plan is None:
                    continue
                print('Planned order:', plan)
                # show existing positions
                positions = mt5.positions_get(symbol=symbol)
                if positions is None:
                    positions = []
                print('Existing positions count:', len(positions))
                # if there's already an open position for this symbol, skip to avoid duplicates
                if len(positions) > 0:
                    print('Skipping order: existing position(s) found for', symbol)
                    continue
                if not confirm:
                    print('Dry run mode (no order sent). Use --confirm to place orders.')
                    continue
                # send order
                try:
                    res = send_market_order(symbol, plan['order_type'], plan['lots'], sl_price=plan['sl_price'], tp_price=plan['tp_price'], deviation=20)
                    print('Order send result:', res)
                    log_order_response(symbol, plan, res)
                    confirm_and_log(symbol, plan, res)
                except Exception as e:
                    print('Order failed:', e)

            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print('Stopping live loop...')
    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass


def live_multi_loop(symbols, timeframe, sl_pct, tp_rr, risk_per_trade, force_lots, poll_seconds, confirm, terminal_path=None, login=None, password=None, server=None, max_bars=500, max_open_per_symbol=1):
    # initialize and optionally login once
    acc = connect_mt5(terminal_path=terminal_path, login=login, password=password, server=server)
    if acc is None:
        print('Aborting: no account info available. Ensure MT5 terminal is logged in.')
        try:
            mt5.shutdown()
        except Exception:
            pass
        return
    if getattr(acc, 'balance', 0.0) == 0.0:
        print('Account balance is 0.0 — aborting to avoid unintended live trades. Please log into a funded demo account.')
        try:
            mt5.shutdown()
        except Exception:
            pass
        return

    print('Connected. Account balance:', acc.balance)

    # ensure symbols are selected
    for s in symbols:
        mt5.symbol_select(s, True)

    try:
        while True:
            for symbol in symbols:
                try:
                    # check current open positions for symbol
                    positions = mt5.positions_get(symbol=symbol)
                    if positions is None:
                        positions = []
                    if len(positions) >= max_open_per_symbol:
                        # skip trading this symbol until free
                        # print(f"Skipping {symbol}: already {len(positions)} open positions")
                        continue

                    # fetch bars and compute indicators
                    df = get_latest_bars(symbol, timeframe, max_bars)
                    if df is None or df.empty:
                        # no data for this symbol
                        continue
                    df = compute_ohlc4(df)
                    df = compute_rsi(df, period=21, price_col='OHLC_4', rsi_col='rsi')

                    # detect signals and trend
                    signals = detect_rsi_divergences(df, price_col='OHLC_4', rsi_col='rsi', left=3, right=3, min_rsi_peak=55, max_rsi_trough=45, min_distance=12)
                    df_htf = df.resample('1h').agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
                    df_htf['OHLC_4'] = df_htf[['open','high','low','close']].mean(axis=1)
                    df_htf = detect_trend(df_htf, price_col='OHLC_4', sma_short=50, sma_long=200, slope_window=20)
                    # map trend
                    htf_index = df_htf.index
                    trend_for_tf = []
                    for t in df.index:
                        pos = htf_index.searchsorted(t)
                        if pos == 0:
                            trend_for_tf.append('neutral')
                        else:
                            trend_for_tf.append(df_htf['trend'].iat[pos-1])
                    df['trend_htf'] = trend_for_tf

                    # filter
                    filtered = []
                    for s in signals:
                        idx = s['p_idx'][1]
                        if idx < 0 or idx >= len(df):
                            continue
                        if s['type'] == 'bullish' and df['trend_htf'].iat[idx] == 'up':
                            filtered.append(s)
                        if s['type'] == 'bearish' and df['trend_htf'].iat[idx] == 'down':
                            filtered.append(s)

                    if not filtered:
                        continue

                    # pick the latest signal only to avoid floods
                    sig = filtered[-1]
                    plan = plan_order_from_signal(df, sig, sl_pct, tp_rr, risk_per_trade, acc.balance, mt5.symbol_info(symbol), force_lots)
                    if plan is None:
                        continue
                    print(f'[{symbol}] Planned order:', plan)
                    positions = mt5.positions_get(symbol=symbol)
                    if positions is None:
                        positions = []
                    print(f'[{symbol}] Existing positions count:', len(positions))
                    if len(positions) >= max_open_per_symbol:
                        print(f'[{symbol}] Skipping: existing positions >= {max_open_per_symbol}')
                        continue
                    if not confirm:
                        print(f'[{symbol}] Dry run (no order sent). Use --confirm to place orders.')
                        continue

                    # send order
                    try:
                        res = send_market_order(symbol, plan['order_type'], plan['lots'], sl_price=plan['sl_price'], tp_price=plan['tp_price'], deviation=20)
                        print(f'[{symbol}] Order send result:', res)
                        log_order_response(symbol, plan, res)
                        confirm_and_log(symbol, plan, res)
                    except Exception as e:
                        print(f'[{symbol}] Order failed:', e)

                except Exception as e:
                    print('Error handling symbol', symbol, e)
                    continue

            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print('Stopping live multi-loop...')
    finally:
        try:
            mt5.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', default='all')
    parser.add_argument('--symbols', type=str, default=None, help="Comma-separated symbols or 'all' to auto-discover crypto-USD symbols in Market Watch")
    parser.add_argument('--timeframe', type=int, default=(mt5.TIMEFRAME_M1 if mt5 is not None else 1))
    parser.add_argument('--sl-pct', type=float, default=0.005)
    parser.add_argument('--tp-rr', type=float, default=3.0)
    parser.add_argument('--risk-per-trade', type=float, default=0.005)
    parser.add_argument('--force-lots', type=float, default=None)
    parser.add_argument('--poll', type=float, default=10.0, help='seconds between checks')
    parser.add_argument('--confirm', action='store_true', help='Actually send orders to MT5')
    # connection options to ensure script uses the correct terminal and account
    parser.add_argument('--terminal-path', type=str, default=None, help='Path to the MT5 terminal executable to initialise')
    parser.add_argument('--login', type=int, default=None, help='Account login number to programmatically log in')
    parser.add_argument('--password', type=str, default=None, help='Account password when using --login')
    parser.add_argument('--server', type=str, default=None, help='Server name when using --login')
    parser.add_argument('--max-open-per-symbol', type=int, default=1, help='Maximum concurrent open positions per symbol')
    args = parser.parse_args()

    # determine symbols list
    # Priority: --symbols if provided. If value == 'all' or --symbols omitted but --symbol == 'all', perform discovery.
    if args.symbols:
        if args.symbols.strip().lower() == 'all':
            # discover using robust connect (allows terminal_path/login)
            if mt5 is None:
                print('MT5 package not available to discover symbols; pass explicit --symbols instead')
                sys.exit(1)
            try:
                connect_mt5(terminal_path=args.terminal_path, login=args.login, password=args.password, server=args.server)
            except Exception as e:
                print('MT5 connect error during discovery:', e)
                sys.exit(1)
            symbols = get_available_crypto_usd_symbols()
            try:
                mt5.shutdown()
            except Exception:
                pass
            if not symbols:
                print('No crypto-USD symbols found in Market Watch; pass explicit --symbols')
                sys.exit(1)
        else:
            symbols = [s.strip() for s in args.symbols.split(',') if s.strip()]
    else:
        # --symbols not provided; check --symbol
        if args.symbol and args.symbol.strip().lower() == 'all':
            if mt5 is None:
                print('MT5 package not available to discover symbols; pass explicit --symbols instead')
                sys.exit(1)
            try:
                connect_mt5(terminal_path=args.terminal_path, login=args.login, password=args.password, server=args.server)
            except Exception as e:
                print('MT5 connect error during discovery:', e)
                sys.exit(1)
            symbols = get_available_crypto_usd_symbols()
            try:
                mt5.shutdown()
            except Exception:
                pass
            if not symbols:
                print('No crypto-USD symbols found in Market Watch; pass explicit --symbols')
                sys.exit(1)
        else:
            symbols = [args.symbol]

    print('Trading symbols:', symbols)

    # run multi-loop
    live_multi_loop(symbols, args.timeframe, args.sl_pct, args.tp_rr, args.risk_per_trade, args.force_lots, args.poll, args.confirm,
                    terminal_path=args.terminal_path, login=args.login, password=args.password, server=args.server, max_bars=500, max_open_per_symbol=args.max_open_per_symbol)
