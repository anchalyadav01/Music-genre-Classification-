Examples:

Train:
  python src/train.py --data_dir data/mock_gtzan --model_out models/model.pkl

Predict via CLI:
  python src/predict.py --model models/model.pkl --file data/mock_gtzan/blues/blues_01.wav

Run web app:
  python app.py
  Visit http://127.0.0.1:5000/upload
