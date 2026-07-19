# model.py
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation

def create_network(network_input, n_vocab):
    """Creates a stacked LSTM model layout."""
    model = Sequential()
    
    # First LSTM layer requires explicit input shape
    model.add(LSTM(
        512,
        input_shape=(network_input.shape[1], network_input.shape[2]),
        return_sequences=True
    ))
    model.add(Dropout(0.3))
    
    # Second LSTM layer
    model.add(LSTM(512, return_sequences=False))
    model.add(Dropout(0.3))
    
    # Dense output layer matching our vocabulary size
    model.add(Dense(n_vocab))
    model.add(Activation('softmax'))
    
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')
    
    return model