import pandas as pd
from pybit.unified_trading import HTTP
from .indicators import add_indicators

class DataLoader:
    def __init__(self, symbol, interval, limit):
        self.symbol = symbol
        self.interval = interval
        self.limit = limit
        self.session = HTTP(testnet=False)

    def fetch_klines(self):
        resp = self.session.get_kline(
            category="linear",
            symbol=self.symbol,
            interval=self.interval.replace('m', ''),
            limit=self.limit
        )

        if resp.get('retCode') != 0:
            print(f"Error fetching klines: {resp.get('retMsg')}")
            return pd.DataFrame()

        result = resp.get('result')
        if not result or 'list' not in result:
            print("Invalid response structure from Bybit API")
            return pd.DataFrame()

        data = result['list']
        if not data:
            print("No kline data returned")
            return pd.DataFrame()

        df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover'])

        # ✅ Явно преобразуем timestamp в int перед to_datetime
        df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')

        df.set_index('timestamp', inplace=True)
        df = df.astype(float)
        return df

    def get_features_and_target(self, horizon=5):
        df = self.fetch_klines()
        if df.empty:
            return df
        df = add_indicators(df)
        df['future_close'] = df['close'].shift(-horizon)
        df['target_dir'] = (df['future_close'] > df['close']).astype(int)  # NaN → 0 или 1
        df['target_change'] = df['future_close'] - df['close']
        return df.dropna()  # ✅ Удаляем строки с NaN
