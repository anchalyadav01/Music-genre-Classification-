# Music Genre Classification — Lab Project (Starter)

## Important: GTZAN dataset **is NOT** included
The GTZAN dataset is copyrighted and cannot be distributed inside this ZIP.
This project includes a small *synthetic mock dataset* (sine-wave-based audio) so you can run everything end-to-end.
Replace `data/` with the real GTZAN folders (genre subfolders with .wav files) to train on real music.

## What is included
- `app.py` — Flask web app with an upload form (`/upload`) and `/predict` endpoint.
- `src/train.py` — script to train a baseline RandomForest classifier on MFCC features.
- `src/predict.py` — script to load saved model and predict on a file (CLI).
- `src/utils.py` — helpers for MFCC extraction & dataset loading.
- `data/mock_gtzan/` — synthetic dataset (10 genres × 20 short .wav files) to test the pipeline.
- `requirements.txt` — libraries to install.
- `models/` — model output will be placed here after training.
- `examples/` — example curl commands and notes.

## How to use (quick)
1. Create virtualenv and install:
   ```
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Train:
   ```
   python src/train.py --data_dir data/mock_gtzan --model_out models/model.pkl
   ```
3. Run Flask app:
   ```
   python app.py
   ```
   Open http://127.0.0.1:5000/upload to upload a `.wav` and get prediction.
4. To use real GTZAN:
   - Download GTZAN separately and extract so you have `data/<genre>/*.wav`.
   - Run training with `--data_dir data/` pointing to the GTZAN root.

## Notes on algorithms
If your lab forbids certain algorithms (you mentioned that some algorithms are not allowed), let me know which ones *specifically* and I will adjust the training script (e.g., use a simple logistic regression or naive Bayes instead of RandomForest).

