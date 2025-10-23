import argparse, joblib
import numpy as np
from src.utils import extract_features

def main(args):
    model_blob = joblib.load(args.model)
    clf = model_blob['model']
    classes = model_blob['classes']
    feat = extract_features(args.file)
    feat = feat.reshape(1, -1)
    pred_idx = clf.predict(feat)[0]
    pred_prob = clf.predict_proba(feat)[0]
    print("Predicted genre:", classes[pred_idx])
    print("Top probabilities:")
    for i,p in sorted(enumerate(pred_prob), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  {classes[i]}: {p:.3f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--file', required=True)
    args = parser.parse_args()
    main(args)
