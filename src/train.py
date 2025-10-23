import argparse, os, joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from src.utils import load_dataset

def main(args):
    X, y = load_dataset(args.data_dir)
    if len(X) == 0:
        raise SystemExit("No data found. Put audio files into subfolders of the data directory.")
    classes = sorted(list(set(y)))
    class_to_idx = {c:i for i,c in enumerate(classes)}
    y_idx = np.array([class_to_idx[c] for c in y])
    X_train, X_test, y_train, y_test = train_test_split(X, y_idx, test_size=0.2, random_state=42, stratify=y_idx)
    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test accuracy: {acc:.4f}")
    print(classification_report(y_test, preds, target_names=classes))
    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    joblib.dump({'model': clf, 'classes': classes}, args.model_out)
    print("Saved model to", args.model_out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data/mock_gtzan', help='Path to dataset')
    parser.add_argument('--model_out', type=str, default='models/model.pkl', help='Path to save model')
    args = parser.parse_args()
    main(args)
