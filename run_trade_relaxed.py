from trade_executor import execute_pipeline

# paramètres plus permissifs pour détecter davantage de signaux
execute_pipeline(csv_path='BTCUSD_16385.csv', timeframe='4h', tp_rr=3, risk_pct=0.005,
                 min_rsi_peak=55, max_rsi_trough=45, min_distance=12)
print('Done')

