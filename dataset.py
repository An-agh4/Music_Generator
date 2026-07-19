# dataset.py
import os
import glob
import pickle
import numpy as np
from music21 import converter, instrument, note, chord

MIDI_DIR = "data/input_midi"
PICKLE_FILE = "data/notes.pkl"

def extract_notes():
    """Reads all MIDI files in the input directory and extracts notes/chords."""
    notes = []
    
    # Target all midi files
    files = glob.glob(os.path.join(MIDI_DIR, "*.mid")) + glob.glob(os.path.join(MIDI_DIR, "*.midi"))
    
    if not files:
        print(f"No MIDI files found in {MIDI_DIR}. Please add some first!")
        return []

    print(f"Parsing {len(files)} MIDI files...")
    
    for file in files:
        try:
            # Parse the midi file
            midi = converter.parse(file)
            print(f"Parsing {os.path.basename(file)}...")
            
            # Isolate the instruments
            notes_to_parse = None
            parts = instrument.partitionByInstrument(midi)
            
            if parts: # File has instrument parts
                notes_to_parse = parts.parts[0].recurse()
            else: # File is a flat structure
                notes_to_parse = midi.flat.notes

            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    # Represent chords by joining notes with a dot (e.g., 'E3.G3.C4')
                    notes.append('.'.join(str(n) for n in element.normalOrder))
        except Exception as e:
            print(f"Skipping corrupt file {file}: {e}")

    # Save data so we don't have to re-parse every time
    os.makedirs(os.path.dirname(PICKLE_FILE), exist_ok=True)
    with open(PICKLE_FILE, 'wb') as filepath:
        pickle.dump(notes, filepath)
        
    return notes

def prepare_sequences(notes, sequence_length=100):
    """Maps notes to integers and creates shifting windows for training."""
    pitchnames = sorted(list(set(notes)))
    n_vocab = len(pitchnames)
    
    # DYNAMIC WINDOW FIX: If total notes are too short, scale down the window
    if len(notes) <= sequence_length:
        sequence_length = max(5, len(notes) - 2)
        print(f"⚠️ Warning: Dataset is short. Automatically reducing sequence_length window to: {sequence_length}")
    
    note_to_int = {note: num for num, note in enumerate(pitchnames)}
    
    network_input = []
    network_output = []
    
    for i in range(0, len(notes) - sequence_length):
        sequence_in = notes[i:i + sequence_length]
        sequence_out = notes[i + sequence_length]
        
        network_input.append([note_to_int[char] for char in sequence_in])
        network_output.append(note_to_int[sequence_out])
        
    n_patterns = len(network_input)
    
    network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
    network_input = network_input / float(n_vocab)
    
    from tensorflow.keras.utils import to_categorical
    network_output = to_categorical(network_output, num_classes=n_vocab)
    
    return network_input, network_output, pitchnames, n_vocab
if __name__ == "__main__":
    notes = extract_notes()
    if notes:
        print(f"Total notes extracted: {len(notes)}")
        print(f"Unique vocabulary size: {len(set(notes))}")