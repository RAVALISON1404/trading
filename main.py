import argparse
import sys
import pandas as pd

try:
    import MetaTrader5 as mt5
except Exception:
    mt5 = None


COMMON_CRYPTO_TOKENS = ['BTC','ETH','LTC','XRP','DOGE','ADA','SOL','BCH','LINK','DOT','UNI','XLM','AVAX','TRX','ATOM','MATIC','BNB']


def connect_mt5(terminal_path=None, login=None, password=None, server=None):
    if mt5 is None:
        raise RuntimeError('MetaTrader5 package not installed. Install it to run this tool.')
    # initialize
    if terminal_path:
        ok = mt5.initialize(path=terminal_path)
    else:
        ok = mt5.initialize()
    if not ok:
        last = mt5.last_error()
        raise RuntimeError(f'mt5.initialize() failed: {last}')
    # optional programmatic login
    if login is not None:
        try:
            if server is not None:
                logged = mt5.login(login, password, server)
            else:
                logged = mt5.login(login, password)
        except Exception:
            logged = False
        if not logged:
            print('Warning: mt5.login() failed or returned False. Check credentials/server or log in manually in terminal.')
    return True


def disconnect_mt5():
    try:
        mt5.shutdown()
    except Exception:
        pass


def get_available_crypto_usd_symbols(prefixes=None):
    """Retourne la liste des symbols dans MT5 qui ressemblent à des paires crypto/USD."""
    if mt5 is None:
        return []
    try:
        all_syms = mt5.symbols_get()
    except Exception:
        return []
    names = [s.name for s in all_syms]
    tokens = prefixes or COMMON_CRYPTO_TOKENS
    result = []
    for n in names:
        if 'USD' not in n.upper():
            continue
        for t in tokens:
            if t.upper() in n.upper():
                result.append(n)
                break
    # dedupe
    return sorted(list(dict.fromkeys(result)))


def add_symbols_to_market_watch(symbols):
    if mt5 is None:
        raise RuntimeError('MetaTrader5 package not installed')
    added = []
    for s in symbols:
        try:
            ok = mt5.symbol_select(s, True)
            added.append((s, bool(ok)))
        except Exception:
            added.append((s, False))
    return added


def main_cli():
    parser = argparse.ArgumentParser(description='MT5 helper: list/add crypto-USD symbols to Market Watch')
    parser.add_argument('--list', action='store_true', help='List crypto-USD symbols available in the connected MT5 terminal')
    parser.add_argument('--add-watch', action='store_true', help='Add discovered crypto-USD symbols to Market Watch')
    parser.add_argument('--symbols', type=str, default=None, help="Comma-separated symbols to add (overrides discovery).")
    parser.add_argument('--terminal-path', type=str, default=None, help='Path to the MT5 terminal executable to initialise')
    parser.add_argument('--login', type=int, default=None, help='Account login number to programmatically log in')
    parser.add_argument('--password', type=str, default=None, help='Account password when using --login')
    parser.add_argument('--server', type=str, default=None, help='Server name when using --login')
    args = parser.parse_args()

    if mt5 is None:
        print('MetaTrader5 package not installed in this Python environment. Install python package `MetaTrader5` and run on a machine with MT5 terminal.')
        sys.exit(1)

    try:
        connect_mt5(terminal_path=args.terminal_path, login=args.login, password=args.password, server=args.server)
    except Exception as e:
        print('MT5 connect error:', e)
        sys.exit(1)

    try:
        if args.list:
            syms = get_available_crypto_usd_symbols()
            if not syms:
                print('No crypto-USD symbols found in your MT5 instance. Make sure Market Watch contains crypto symbols (Show Symbol).')
            else:
                print('Discovered crypto-USD symbols:')
                for s in syms:
                    print(' -', s)
        if args.add_watch:
            if args.symbols:
                symbols = [s.strip() for s in args.symbols.split(',') if s.strip()]
            else:
                symbols = get_available_crypto_usd_symbols()
            if not symbols:
                print('No symbols to add (either pass --symbols or ensure discovery finds symbols).')
            else:
                added = add_symbols_to_market_watch(symbols)
                for s, ok in added:
                    print(f'{s}: {"ajouté" if ok else "échec de l\'ajout"}')
    finally:
        disconnect_mt5()


if __name__ == '__main__':
    # if script called with arguments, run CLI mode; otherwise keep old CSV summary behaviour
    if len(sys.argv) > 1:
        main_cli()
    else:
        # existing behavior: read trades CSV and print monetary_pnl total
        df = pd.read_csv('exports/mt5_trades.csv')
        col = 'monetary_pnl'
        if col in df.columns:
            total = pd.to_numeric(df[col], errors='coerce').sum()
            print(total)
        else:
            print(f"Colonne `{col}` inexistante dans `exports/mt5_trades.csv`")
