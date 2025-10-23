import numpy as np
import torch
from models.rl_agent import DQNAgent
import json
from datetime import datetime, timedelta

class TradingStrategy:
    def __init__(self, config, model1, model2, log_file='rl_log.json', signal_mode=False):
        self.config = config
        self.model1 = model1
        self.model2 = model2
        self.symbol = config['symbol']
        self.log_file = log_file
        self.signal_mode = signal_mode  # ✅ Новый флаг
        self.price_history = []  # ✅ Храним историю цен
        self.action_history = []  # ✅ Храним действия
        self.last_trade_time = None  # ✅ Когда последний раз торговал
        self.trade_cooldown = 3  # ✅ Ждём 3 свечи между торговлей

        # RL Agent
        self.state_size = 10
        self.action_size = 3  # 0: hold, 1: buy, 2: sell
        self.agent = DQNAgent(state_size=self.state_size, action_size=self.action_size)

        # Загружаем модель, если существует
        self.load_model()

        # Для обучения
        self.last_state = None
        self.last_action = None
        self.last_reward = None
        self.last_price = None

        # Для виртуальной торговли
        if self.signal_mode:
            self.wallet_file = 'signal_wallet.json'
            self.state_file = 'signal_state.json'
        else:
            self.wallet_file = 'wallet.json'
            self.state_file = 'state.json'

        with open(self.wallet_file, 'r', encoding='utf-8') as f:
            self.wallet = json.load(f)

        # Для логирования
        self.log = []
        self.balance = self.wallet['balance']
        self.position = self.wallet['assets'].get(self.symbol.replace('USDT', ''), 0)

    def get_state(self, df):
        features = ['close', 'volume', 'RSI', 'MACD', 'ATR', 'EMA_20', 'EMA_50', 'high', 'low', 'open']
        state = df[features].iloc[-1].values
        return state

    def calculate_reward(self, action, current_price, prev_price):
        change = (current_price - prev_price) / prev_price
        if action == 1:  # buy
            return change
        elif action == 2:  # sell
            return -change
        else:  # hold
            return abs(change) * -0.1

    def log_action(self, timestamp, action, reward, balance):
        action_map = {0: 'hold', 1: 'buy', 2: 'sell'}
        entry = {
            "timestamp": timestamp.isoformat(),
            "action": action_map[action],
            "reward": reward,
            "balance": balance
        }
        self.log.append(entry)
        # Сохраняем в файл
        with open(self.log_file, 'w', encoding='utf-8') as f:
            json.dump(self.log, f, indent=2)

    def save_model(self):
        torch.save(self.agent.q_network.state_dict(), 'rl_agent.pth')
        print("RL agent model saved.")

    def load_model(self):
        try:
            self.agent.q_network.load_state_dict(torch.load('rl_agent.pth', map_location='cpu', weights_only=True))
            print("RL agent model loaded.")
        except FileNotFoundError:
            print("No saved model found. Starting from scratch.")

    def act(self, df):
        current_time = df.index[-1]
        current_price = df['close'].iloc[-1]
        state = self.get_state(df)
        action = self.agent.act(state)

        # Проверяем, можно ли торговать (не в кулдауне)
        can_trade = True
        if self.last_trade_time is not None:
            # Сколько прошло свечей с последней сделки?
            time_diff = len(df.loc[self.last_trade_time:])
            if time_diff < self.trade_cooldown:
                can_trade = False

        if can_trade:
            # Сохраняем текущую цену и действие
            self.price_history.append((current_time, current_price))
            self.action_history.append(action)

            # Проверяем, можно ли посчитать награду за действие, которое было 3 свечи назад
            if len(self.price_history) > 3:
                old_time, old_price = self.price_history.pop(0)
                old_action = self.action_history.pop(0)

                # Считаем награду
                change = (current_price - old_price) / old_price
                if old_action == 1:  # buy
                    reward = change
                elif old_action == 2:  # sell
                    reward = -change
                else:  # hold
                    reward = abs(change) * -0.1

                # Получаем state "тогда" (берём фичи в тот момент)
                old_df = df.loc[:old_time]
                if len(old_df) >= 60:
                    old_state_raw = old_df[['close', 'volume', 'RSI', 'MACD', 'ATR', 'EMA_20', 'EMA_50', 'high', 'low', 'open']].iloc[-60:]
                    old_state = torch.tensor(old_state_raw.values, dtype=torch.float32).unsqueeze(0)
                else:
                    old_state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # fallback

                next_state = torch.tensor(df[['close', 'volume', 'RSI', 'MACD', 'ATR', 'EMA_20', 'EMA_50', 'high', 'low', 'open']].iloc[-60:].values, dtype=torch.float32).unsqueeze(0)

                # ✅ Проверяем размер перед squeeze
                old_state_squeezed = old_state.squeeze(0) if old_state.size(0) == 1 else old_state
                next_state_squeezed = next_state.squeeze(0) if next_state.size(0) == 1 else next_state

                # Запоминаем
                self.agent.remember(old_state_squeezed, old_action, reward, next_state_squeezed, False)

                # Логируем
                self.log_action(timestamp=current_time, action=old_action, reward=reward, balance=self.balance)

                # Обновляем время последней сделки
                self.last_trade_time = current_time

        # Обучаем
        self.agent.replay(batch_size=16)

        # Сохраняем модель
        if len(self.log) % 100 == 0:
            self.save_model()

        return action

    def should_buy(self, df, action):
        rsi = df['RSI'].iloc[-1]
        change = (df['close'].iloc[-1] - df['close'].iloc[-2]) / df['close'].iloc[-2] * 100

        if action == 1:
            window = df[['close', 'volume', 'RSI', 'MACD', 'ATR', 'EMA_20', 'EMA_50', 'high', 'low', 'open']].iloc[-60:]
            pred = self.model1.predict(window)
            if pred[0][1] > 0.6 and rsi < self.config['rsi_down'] and change < self.config['down_percent']:
                return True
        return False

    def should_sell(self, df, action):
        rsi = df['RSI'].iloc[-1]
        change = (df['close'].iloc[-1] - df['close'].iloc[-2]) / df['close'].iloc[-2] * 100

        if action == 2:
            window = df[['close', 'volume', 'RSI', 'MACD', 'ATR', 'EMA_20', 'EMA_50', 'high', 'low', 'open']].iloc[-60:]
            pred = self.model1.predict(window)
            if pred[0][0] > 0.6 and rsi > self.config['rsi_up'] and change > self.config['up_percent']:
                return True
        return False
