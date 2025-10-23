import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import pandas as pd

def plot_with_signals(df, signals):
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Candlestick(x=df.index,
                                 open=df['open'],
                                 high=df['high'],
                                 low=df['low'],
                                 close=df['close'],
                                 name="Price"))

    for s in signals:
        fig.add_annotation(x=s['time'], y=s['price'],
                           text=s['type'].upper(),
                           showarrow=True,
                           arrowhead=1)

    fig.update_layout(title="Signals on Price Chart")
    fig.show()

# ✅ Новый метод: график баланса из лога RL
def plot_balance_from_log(log_file='rl_log.json'):
    with open(log_file, 'r', encoding='utf-8') as f:
        log = json.load(f)

    df_log = pd.DataFrame(log)
    df_log['timestamp'] = pd.to_datetime(df_log['timestamp'])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_log['timestamp'], y=df_log['balance'], mode='lines+markers', name='Balance'))
    fig.update_layout(title="RL Agent Balance Over Time", xaxis_title="Time", yaxis_title="Balance (USDT)")
    fig.show()
