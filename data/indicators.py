import pandas as pd
import talib

def add_indicators(df):
    df['RSI'] = talib.RSI(df['close'], timeperiod=14)
    df['EMA_20'] = talib.EMA(df['close'], timeperiod=20)
    df['EMA_50'] = talib.EMA(df['close'], timeperiod=50)
    df['MACD'], df['MACD_signal'], _ = talib.MACD(df['close'])
    df['ATR'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
    df.fillna(0, inplace=True)
    return df
