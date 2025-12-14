import pandas as pd

"""
Simple local implementation of candlestick pattern detection.
Returns a DataFrame with binary (0/1) columns for patterns:
- doji
- hammer
- shooting_star

This implementation uses simple heuristics (ratio of body to range,
relative shadow lengths). It's not exhaustive but works as a fallback
when `ta.patterns.candlestick_patterns` is unavailable.
"""


def candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    # Expect columns: open, high, low, close
    o = df['open'].astype(float)
    h = df['high'].astype(float)
    l = df['low'].astype(float)
    c = df['close'].astype(float)

    body = (c - o).abs()
    total_range = (h - l).replace(0, 1e-9)

    upper_shadow = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_shadow = pd.concat([o, c], axis=1).min(axis=1) - l

    # Normalized measures
    body_ratio = body / total_range
    upper_ratio = upper_shadow / total_range
    lower_ratio = lower_shadow / total_range

    # Doji: very small body relative to range
    doji = (body_ratio <= 0.1).astype(int)

    # Hammer: small body, long lower shadow (lower shadow at least 2x body), small upper shadow
    hammer = ((body_ratio <= 0.35) & (lower_ratio >= 0.5) & (upper_ratio <= 0.25)).astype(int)

    # Shooting Star: small body, long upper shadow, small lower shadow
    shooting_star = ((body_ratio <= 0.35) & (upper_ratio >= 0.5) & (lower_ratio <= 0.25)).astype(int)

    patterns = pd.DataFrame({
        'doji': doji,
        'hammer': hammer,
        'shooting_star': shooting_star
    }, index=df.index)

    return patterns

