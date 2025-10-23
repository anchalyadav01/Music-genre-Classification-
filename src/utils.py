import os
import numpy as np
import librosa
from tqdm import tqdm

def extract_features(file_path, sr=22050, n_mfcc=13, duration=30):
    # Loads the audio file and extracts mean and std of MFCCs
    audio, _ = librosa.load(file_path, sr=sr, duration=duration)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    features = np.hstack([mfcc_mean, mfcc_std])
    return features

def load_dataset(data_dir, genres=None):
    X = []
    y = []
    if genres is None:
        genres = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
        genres.sort()
    for genre in genres:
        genre_dir = os.path.join(data_dir, genre)
        if not os.path.isdir(genre_dir):
            continue
        for fname in tqdm(os.listdir(genre_dir), desc=f"Loading {genre}"):
            if not fname.lower().endswith(('.wav', '.mp3', '.au')):
                continue
            fpath = os.path.join(genre_dir, fname)
            try:
                feat = extract_features(fpath)
                X.append(feat)
                y.append(genre)
            except Exception as e:
                print(f"Skipping {fpath}: {e}")
    import numpy as np
    X = np.array(X)
    y = np.array(y)
    return X, y
