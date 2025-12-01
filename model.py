import tensorflow as tf

def train_model(X, y, epochs=10, batch_size=32):
    """
    Build and train a simple LSTM model.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
        tf.keras.layers.LSTM(50),
        tf.keras.layers.Dense(1)
    ])

    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)

    return model

def predict_next_day(model, last_sequence, scaler):
    """
    Predict next day's closing price from last_sequence input.
    last_sequence shape: (lookback, 1)
    """
    input_seq = last_sequence.reshape(1, last_sequence.shape[0], 1)
    scaled_pred = model.predict(input_seq)
    pred_price = scaler.inverse_transform(scaled_pred)
    return pred_price[0][0]
