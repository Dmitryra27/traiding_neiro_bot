import json

from pybit.unified_trading import HTTP
from dotenv import load_dotenv
import os
import sys
import time
import pandas as pd

from data.data_loader import DataLoader
from models.model1_classifier import LSTMClassifier
from models.model2_regressor import LSTMRegressor
from trading.order_manager import OrderManager
from trading.strategies import TradingStrategy
from visualization.plot_signals import plot_with_signals, plot_balance_from_log

load_dotenv()

with open('config.json') as f:
    config = json.load(f)

with open('wallet.json') as f:
    wallet = json.load(f)

session = HTTP(
    testnet=False,
    api_key=os.getenv('BYBIT_API_KEY'),
    api_secret=os.getenv('BYBIT_SECRET')
)

# Загрузка моделей
model1 = LSTMClassifier(input_size=10)
model2 = LSTMRegressor(input_size=10)

# Загрузка весов (если есть)
# model1.load_state_dict(torch.load('model1.pth'))

dl = DataLoader(config['symbol'], config['timeframe'], config['lookback_window'])
strategy = TradingStrategy(config, model1, model2)

# Режим: 'signal' или 'trade'
mode = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == '--mode' else 'signal'

action_map = {0: 'hold', 1: 'buy', 2: 'sell'}

if mode == 'signal':
    print("Starting signal mode with virtual trading...")
    strategy = TradingStrategy(config, model1, model2, signal_mode=True)

    buffer = dl.fetch_klines()
    if buffer.empty:
        print("No initial data fetched.")
        exit()

    buffer = dl.get_features_and_target(horizon=config['prediction_horizon'])
    if buffer.empty:
        print("No initial features available.")
        exit()

    while True:
        try:
            df_new = dl.fetch_klines()
            if df_new.empty:
                print("No data fetched.")
                time.sleep(60)
                continue

            df_new = dl.get_features_and_target(horizon=config['prediction_horizon'])
            if df_new.empty:
                print("No features available.")
                time.sleep(60)
                continue

            buffer = pd.concat([buffer, df_new.tail(1)]).tail(config['lookback_window'])

            action = strategy.act(buffer)
            print(f"RL Agent action: {action_map[action]}")

            # ✅ Обновляем график раз в 30 итераций (если 1 итерация = 10 секунд → 5 мин)
            # А если итерация = 5 минут → график можно рисовать каждую итерацию
            signals = []
            signals.append({
                'time': buffer.index[-1],
                'price': buffer['close'].iloc[-1],
                'type': action_map[action],
                'pred_price': buffer['close'].iloc[-1] + 0.1
            })
            plot_with_signals(buffer, signals)

            # ✅ Ждём 5 минут перед следующей итерацией
            time.sleep(300)  # 300 секунд = 5 минут

        except KeyboardInterrupt:
            print("Stopping signal mode...")
            break
        except Exception as e:
            print(f"Error in signal mode: {e}")
            time.sleep(60)



elif mode == 'trade':
    print("Starting trade mode...")
    om = OrderManager(session, config['symbol'], config)

    while True:
        try:
            df = dl.fetch_klines()
            if df.empty:
                print("No data fetched.")
                time.sleep(60)
                continue

            df = dl.get_features_and_target(horizon=config['prediction_horizon'])
            if df.empty:
                print("No features available.")
                time.sleep(60)
                continue

            action = strategy.act(df)
            print(f"RL Agent action: {action_map[action]}")

            if strategy.should_buy(df, action):
                qty = max(config['min_lot_size'], config['lot_down_percent'] / 100 * wallet['balance'])
                om.place_limit_order('Buy', qty, df['close'].iloc[-1])
                print(f"Buy order placed: {qty} @ {df['close'].iloc[-1]}")

            elif strategy.should_sell(df, action):
                qty = min(wallet['assets']['BTC'], config['lot_up_percent'] / 100 * wallet['balance'])
                om.place_limit_order('Sell', qty, df['close'].iloc[-1])
                print(f"Sell order placed: {qty} @ {df['close'].iloc[-1]}")

        except KeyboardInterrupt:
            print("Stopping trade mode...")
            break
        except Exception as e:
            print(f"Error in trade mode: {e}")
            time.sleep(60)

    # После остановки можно отобразить график баланса
    plot_balance_from_log()
