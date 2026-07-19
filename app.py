# app.py
import os
import sys

# Force absolute path tracking for local imports
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# Import your exact working logic from previous steps
from train import train_network
from generate import generate_music

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join('data', 'input_midi')
OUTPUT_FOLDER = 'outputs'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure target directories exist physically
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route('/')
def index():
    # Count existing source files to display on UI
    midi_files = [f for f in os.listdir(UPLOAD_FOLDER) if f.endswith(('.mid', '.midi'))]
    return render_template('index.html', file_count=len(midi_files))

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if file and file.filename.endswith(('.mid', '.midi')):
        filename = secure_filename(file.filename)
        file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
        return jsonify({'success': True, 'filename': filename})
    return jsonify({'error': 'Invalid file type. Only MIDI allowed.'}), 400

@app.route('/train', methods=['POST'])
def run_training():
    try:
        # Executes your exact functional pipeline
        train_network()
        return jsonify({'success': True, 'message': 'Training completed successfully!'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/generate', methods=['POST'])
def run_generation():
    try:
        # Executes your exact generation code layout
        generate_music()
        return jsonify({'success': True, 'file_url': '/download/generated_song.mid'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, port=5000)