# generate.py
import os
import pickle
import numpy as np
from music21 import instrument, note, stream, chord
from model import create_network

PICKLE_FILE = "data/notes.pkl"
WEIGHTS_FILE = "weights-improvement.weights.h5"
OUTPUT_DIR = "outputs"

def generate_music():
    """Generates a brand new MIDI file using the trained weights."""
    # 1. Load data mappings
    with open(PICKLE_FILE, 'rb') as filepath:
        notes = pickle.load(filepath)
        
    pitchnames = sorted(list(set(notes)))
    n_vocab = len(pitchnames)
    
    # Reconstruct data structure mappings
    note_to_int = {note: num for num, note in enumerate(pitchnames)}
    int_to_note = {num: note for num, note in enumerate(pitchnames)}
    
    # 2. Re-create dataset sequences to pick a random starting seed
    sequence_length = 100
    if len(notes) <= sequence_length:
        sequence_length = max(5, len(notes) - 2)

    network_input = []
    for i in range(0, len(notes) - sequence_length):
        sequence_in = notes[i:i + sequence_length]
        network_input.append([note_to_int[char] for char in sequence_in])
        
    # 3. Load model structure and weights
    # Mocking array shape for setup
    mock_input = np.reshape(network_input, (len(network_input), sequence_length, 1))
    model = create_network(mock_input, n_vocab)
    model.load_weights(WEIGHTS_FILE)
    print("Weights loaded successfully.")
    
    # 4. Pick a random seed sequence to kick off prediction
    start = np.random.randint(0, len(network_input)-1)
    pattern = network_input[start]
    prediction_output = []
    
    print("Generating 200 new notes...")
    # Generate 200 notes/chords sequentially
    for note_index in range(200):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(n_vocab)
        
        prediction = model.predict(prediction_input, verbose=0)
        
        index = np.argmax(prediction)
        result = int_to_note[index]
        prediction_output.append(result)
        
        pattern.append(index)
        pattern = pattern[1:len(pattern)]
        
    # 5. Convert notes back to a MIDI stream file
    create_midi(prediction_output)

def create_midi(prediction_output):
    """Converts array of text tokens back to physical MIDI format."""
    offset = 0
    output_notes = []
    
    for pattern in prediction_output:
        # Pattern is a Chord
        if ('.' in pattern) or pattern.isdigit():
            notes_in_chord = pattern.split('.')
            notes = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                notes.append(new_note)
            new_chord = chord.Chord(notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        # Pattern is a singular Note
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
            
        # Shift time offset by 0.5 beats per note to keep it moving sequentially
        offset += 0.5
        
    midi_stream = stream.Stream(output_notes)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "generated_song.mid")
    midi_stream.write('midi', fp=out_path)
    print(f"Success! Saved track to: {out_path}")

if __name__ == "__main__":
    generate_music()