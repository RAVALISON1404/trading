import pandas as pd
import numpy as np
from rsi import compute_rsi


def detect_trend(df, price_col='OHLC_4', sma_short=50, sma_long=200, slope_window=20):
    """
    Détecte la tendance principale sur un DataFrame resamplé (index datetime expected).
    - calcule SMA short/long sur price_col
    - calcule pente locale (linear regression) sur slope_window dernières valeurs
    - retourne df avec colonnes: sma_short, sma_long, slope, trend ('up', 'down', 'neutral')

    Critères simples:
    - up si sma_short > sma_long and slope > 0
    - down if sma_short < sma_long and slope < 0
    - else neutral
    """
    df = df.copy()
    if price_col not in df.columns:
        raise ValueError(f"price_col {price_col} missing from df")

    df[f'sma_{sma_short}'] = df[price_col].rolling(sma_short, min_periods=1).mean()
    df[f'sma_{sma_long}'] = df[price_col].rolling(sma_long, min_periods=1).mean()

    # slope: per-row slope of last slope_window points (use numpy.polyfit)
    slopes = [np.nan] * len(df)
    vals = df[price_col].values
    for i in range(len(df)):
        start = max(0, i - slope_window + 1)
        y = vals[start:i + 1]
        if len(y) >= 2:
            x = np.arange(len(y))
            # fit line y = a*x + b -> slope = a
            a = np.polyfit(x, y, 1)[0]
            slopes[i] = a
    df['slope'] = slopes

    # trend label
    def _label(row):
        sma_s = row[f'sma_{sma_short}']
        sma_l = row[f'sma_{sma_long}']
        slope = row['slope']
        if pd.isna(slope):
            return 'neutral'
        if sma_s > sma_l and slope > 0:
            return 'up'
        if sma_s < sma_l and slope < 0:
            return 'down'
        return 'neutral'

    df['trend'] = df.apply(_label, axis=1)
    return df


if __name__ == '__main__':
    # exemple d'utilisation basique
    df = pd.read_csv('XAUUSD_1.csv')
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], errors='coerce')
        df = df.dropna(subset=['time']).set_index('time')
    else:
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            pass

    # resample 4h (comme rsi.py)
    timeframe = '4h'
    df_ = df.resample(timeframe).agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
    df_['OHLC_4'] = df_[['open','high','low','close']].mean(axis=1)
    df_trend = detect_trend(df_, price_col='OHLC_4', sma_short=50, sma_long=200, slope_window=20)
    out = 'df_trend.csv'
    df_trend.to_csv(out)
    print(f'Trend labeled and saved to {out}')

