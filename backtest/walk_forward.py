def walk_forward_test(model, df, window_size=100, prediction_horizon=5):
    results = []
    for i in range(window_size, len(df)):
        train = df.iloc[i - window_size:i]
        test = df.iloc[i:i+1]

        # Обучение и предсказание
        # ...
        # results.append({'date': test.index[0], 'actual': ..., 'pred': ...})

    return results
