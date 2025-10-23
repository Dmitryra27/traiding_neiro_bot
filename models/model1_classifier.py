import pandas as pd
import torch
import torch.nn as nn
import numpy as np

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=50, num_layers=2, output_size=2):
        super(LSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return torch.softmax(out, dim=1)

    # ✅ Добавляем метод predict
    def predict(self, x):
        self.eval()
        with torch.no_grad():
            if isinstance(x, pd.DataFrame):
                x = torch.tensor(x.values, dtype=torch.float32).unsqueeze(0)
            output = self(x)
            return output.numpy()
