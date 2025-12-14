import pandas as pd

"""
Heuristics-based detection for FVG (Fair Value Gap) and Order Blocks.
These are simplified approximations intended as features for a ML model.

Outputs columns (0/1):
- fvg_bull: bullish FVG (gap below price where buying imbalance exists)
- fvg_bear: bearish FVG (gap above price where selling imbalance exists)
- order_block_bull: bullish order block
- order_block_bear: bearish order block

Note: These heuristics are intentionally simple and should be refined with
real price-action rules for production use.
"""


def detect_fvg(df: pd.DataFrame, lookback: int = 3) -> pd.DataFrame:
    """Detect simple FVGs by checking gaps between bodies over a short lookback.

    For bullish FVG: previous candle body (high of body) < next candle body (low of body) -> gap down
    For bearish FVG: previous candle body (low of body) > next candle body (high of body) -> gap up
    """
    o = df['open'].astype(float)
    c = df['close'].astype(float)

    body_high = pd.concat([o, c], axis=1).max(axis=1)
    body_low = pd.concat([o, c], axis=1).min(axis=1)

    fvg_bull = pd.Series(0, index=df.index)
    fvg_bear = pd.Series(0, index=df.index)

    for i in range(1, len(df)-1):
        # compare candle i-1 and i+1 across i to find a gap
        prev_high = body_high.iloc[i-1]
        prev_low = body_low.iloc[i-1]
        next_high = body_high.iloc[i+1]
        next_low = body_low.iloc[i+1]

        # bullish FVG: gap between prev_high and next_low where prev_high < next_low
        if prev_high < next_low:
            fvg_bull.iloc[i] = 1
        # bearish FVG: gap between prev_low and next_high where prev_low > next_high
        if prev_low > next_high:
            fvg_bear.iloc[i] = 1

    return pd.DataFrame({'fvg_bull': fvg_bull, 'fvg_bear': fvg_bear})


def detect_order_blocks(df: pd.DataFrame, look_forward: int = 3, body_multiplier: float = 1.5) -> pd.DataFrame:
    """Detect simple order blocks:
    - Bullish order block: a bearish candle (body down) followed by at least `look_forward` bullish candles with larger bodies.
    - Bearish order block: a bullish candle (body up) followed by at least `look_forward` bearish candles with larger bodies.
    """
    o = df['open'].astype(float)
    c = df['close'].astype(float)

    body = (c - o).abs()
    direction = (c - o)  # positive => bullish candle

    ob_bull = pd.Series(0, index=df.index)
    ob_bear = pd.Series(0, index=df.index)

    for i in range(len(df) - look_forward):
        base_dir = direction.iloc[i]
        base_body = body.iloc[i]
        # check next look_forward candles
        next_dirs = direction.iloc[i+1:i+1+look_forward]
        next_bodies = body.iloc[i+1:i+1+look_forward]

        # bullish order block heuristic: base is bearish, then strong bullish candles
        if base_dir < 0 and (next_dirs > 0).all() and (next_bodies > base_body * body_multiplier).all():
            ob_bull.iloc[i] = 1

        # bearish order block heuristic: base is bullish, then strong bearish candles
        if base_dir > 0 and (next_dirs < 0).all() and (next_bodies > base_body * body_multiplier).all():
            ob_bear.iloc[i] = 1

    return pd.DataFrame({'order_block_bull': ob_bull, 'order_block_bear': ob_bear})


def extract_advanced_patterns(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    parts.append(detect_fvg(df))
    parts.append(detect_order_blocks(df))
    return pd.concat(parts, axis=1)

