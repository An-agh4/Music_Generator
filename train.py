# train.py
import os
import sys

# 1. Force Python to find your local project directory immediately
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 2. Regular libraries
import pickle
from tensorflow.keras.callbacks import ModelCheckpoint

# 3. Local module imports (Will now resolve perfectly)
from dataset import extract_notes, prepare_sequences, PICKLE_FILE
from model import create_network

def train_network():
    """Trains the neural network to generate music."""
    # Load notes
    try:
        with open(PICKLE_FILE, 'rb') as filepath:
            notes = pickle.load(filepath)
    except FileNotFoundError:
        notes = extract_notes()
        
    if not notes:
        print("No notes found or extracted. Add MIDI files to data/input_midi/ first!")
        return

    # Prepare sequences
    network_input, network_output, pitchnames, n_vocab = prepare_sequences(notes)
    
    # Create model layout
    model = create_network(network_input, n_vocab)
    model.summary()
    
    # Checkpoints to save weights automatically
    checkpoint = ModelCheckpoint(
        "weights-improvement.weights.h5",
        monitor='loss',
        verbose=1,
        save_best_only=True,
        mode='min',
        save_weights_only=True
    )
    callbacks_list = [checkpoint]
    
    print("Starting training loops...")
    model.fit(network_input, network_output, epochs=50, batch_size=128, callbacks=callbacks_list)
    print("Training finished! Best weights are saved.")

if __name__ == "__main__":
    train_network()